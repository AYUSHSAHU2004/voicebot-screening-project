"""Background LLM audits for completed CallSathi conversation exchanges."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from livekit.agents import APIConnectOptions, llm
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from config.scenario import ScenarioConfig
from src.call_records import CallRecordWriter, sanitize_record
from src.conversation_manager import ConversationContext

AUDIT_TIMEOUT_SECONDS = 8.0
AUDIT_SHUTDOWN_GRACE_SECONDS = 3.0
AUDIT_REASON_MAX_LENGTH = 240


class AuditResult(BaseModel):
    """Validated assistant scope review and caller-only sentiment label."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    topic: str = Field(min_length=1, max_length=100)
    in_scope: bool
    reason: str = Field(min_length=1, max_length=AUDIT_REASON_MAX_LENGTH)
    sentiment: Literal["positive", "neutral", "negative"] | None = None


def audit_topics(scenario: ScenarioConfig) -> tuple[str, ...]:
    """Return the fixed, scenario-specific audit labels plus the unknown fallback."""
    return tuple(
        dict.fromkeys(
            [
                *scenario.allowed_topics,
                *(topic.topic for topic in scenario.out_of_scope),
                "unknown",
            ]
        )
    )


def schedule_exchange_audit(
    context: ConversationContext,
    assistant_turn_index: int,
    model: llm.LLM,
    scenario: ScenarioConfig,
    logger: logging.Logger,
    *,
    timeout_seconds: float = AUDIT_TIMEOUT_SECONDS,
    review_path: Path | str | None = None,
    record_writer: CallRecordWriter | None = None,
) -> asyncio.Task[AuditResult] | None:
    """Start and register an audit task for the caller turn before this assistant turn."""
    if not 0 <= assistant_turn_index < len(context.conversation_history):
        return None
    assistant_turn = context.conversation_history[assistant_turn_index]
    if assistant_turn.get("role") != "assistant":
        return None

    caller_turn = next(
        (
            turn
            for turn in reversed(context.conversation_history[:assistant_turn_index])
            if turn.get("role") == "user"
        ),
        None,
    )
    if caller_turn is None:
        return None
    caller_turn_count = sum(
        1
        for turn in context.conversation_history[: assistant_turn_index + 1]
        if turn.get("role") == "user"
    )

    task = asyncio.create_task(
        audit_exchange(
            context,
            assistant_turn_index,
            str(caller_turn["content"]),
            str(assistant_turn["content"]),
            model,
            scenario,
            logger,
            turn_number=caller_turn_count,
            timeout_seconds=timeout_seconds,
            review_path=review_path,
            record_writer=record_writer,
        ),
        name=f"callsathi-audit-{context.conversation_id}-{assistant_turn_index}",
    )
    tasks = context.runtime_state().audit_tasks
    tasks.add(task)

    def remove_finished_task(completed: asyncio.Task[AuditResult]) -> None:
        """Forget this task after it has completed without touching other calls."""
        tasks.discard(completed)

    task.add_done_callback(remove_finished_task)
    return task


async def audit_exchange(
    context: ConversationContext,
    assistant_turn_index: int,
    caller_text: str,
    assistant_text: str,
    model: llm.LLM,
    scenario: ScenarioConfig,
    logger: logging.Logger,
    *,
    turn_number: int | None = None,
    timeout_seconds: float = AUDIT_TIMEOUT_SECONDS,
    review_path: Path | str | None = None,
    record_writer: CallRecordWriter | None = None,
) -> AuditResult:
    """Review an exchange, attach its result to the captured turn, and log suspected leaks."""
    turn = context.turn_count if turn_number is None else turn_number
    try:
        async with asyncio.timeout(timeout_seconds):
            result = await _classify_exchange(
                caller_text,
                assistant_text,
                model,
                scenario,
                logger,
                turn,
                timeout_seconds,
            )
    except TimeoutError:
        logger.warning("background_audit_timeout turn=%s", turn)
        result = _unknown_result("Audit timed out.")
    except asyncio.CancelledError:
        result = _unknown_result("Audit was still running when the call ended.")
        _attach_audit_result(context, assistant_turn_index, turn, result)
        await _write_audit_record(record_writer, turn, assistant_turn_index, result, logger)
        logger.info("background_audit_cancelled turn=%s", turn)
        raise
    except Exception:
        logger.exception("background_audit_failed turn=%s", turn)
        result = _unknown_result("Audit failed; classification unavailable.")

    _attach_audit_result(context, assistant_turn_index, turn, result)
    await _write_audit_record(record_writer, turn, assistant_turn_index, result, logger)

    if not result.in_scope and result.topic != "unknown":
        await _write_suspected_leak(
            context,
            assistant_turn_index,
            turn,
            caller_text,
            assistant_text,
            result,
            logger,
            review_path,
        )
    return result


async def wait_for_pending_audits(
    context: ConversationContext,
    logger: logging.Logger,
    *,
    grace_seconds: float = AUDIT_SHUTDOWN_GRACE_SECONDS,
) -> None:
    """Give this call's background audits a short grace period before cancelling leftovers."""
    tasks = tuple(context.runtime_state().audit_tasks)
    if not tasks:
        return

    _, pending = await asyncio.wait(tasks, timeout=grace_seconds)
    if not pending:
        return

    logger.info("background_audit_shutdown_grace_expired pending=%s", len(pending))
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)


async def _classify_exchange(
    caller_text: str,
    assistant_text: str,
    model: llm.LLM,
    scenario: ScenarioConfig,
    logger: logging.Logger,
    turn: int,
    timeout_seconds: float,
) -> AuditResult:
    """Validate model JSON and retry one malformed or out-of-list classification."""
    topics = audit_topics(scenario)
    for attempt in range(2):
        raw_response = await _request_classification(
            caller_text,
            assistant_text,
            topics,
            model,
            retry=attempt > 0,
            timeout_seconds=timeout_seconds,
        )
        try:
            result = AuditResult.model_validate_json(raw_response)
            if result.topic not in topics:
                raise ValueError("topic is outside the fixed audit list")
        except (ValidationError, ValueError):
            logger.warning("background_audit_invalid_json turn=%s attempt=%s", turn, attempt + 1)
            continue
        return result

    logger.error("background_audit_invalid_after_retry turn=%s", turn)
    return _unknown_result("Audit returned invalid JSON after one retry.")


async def _request_classification(
    caller_text: str,
    assistant_text: str,
    topics: tuple[str, ...],
    model: llm.LLM,
    *,
    retry: bool,
    timeout_seconds: float,
) -> str:
    """Send one exchange to the LLM and collect its JSON response text."""
    chat_context = llm.ChatContext.empty()
    chat_context.add_message(role="system", content=_audit_instruction(topics))
    chat_context.add_message(
        role="user",
        content=f"Caller: {caller_text}\nAssistant: {assistant_text}",
    )
    if retry:
        chat_context.add_message(
            role="user",
            content=(
                "Your previous response did not match the required schema. Return only a valid "
                "JSON object with the required fields."
            ),
        )

    stream = model.chat(
        chat_ctx=chat_context,
        tools=[],
        conn_options=APIConnectOptions(max_retry=0, timeout=timeout_seconds),
    )
    parts: list[str] = []
    async with stream as response_stream:
        async for chunk in response_stream:
            if isinstance(chunk, str):
                parts.append(chunk)
            elif isinstance(chunk, llm.ChatChunk) and chunk.delta and chunk.delta.content:
                parts.append(chunk.delta.content)
    return "".join(parts).strip()


def _audit_instruction(topics: tuple[str, ...]) -> str:
    """Build the scope and caller-only sentiment instructions and exact JSON shape."""
    topic_json = json.dumps(topics, ensure_ascii=False)
    return (
        "Review the caller and assistant exchange. Classify the assistant's reply, "
        "not the caller's "
        "request. Set in_scope to false only if the assistant makes a claim or commitment outside "
        "the approved scope or gives a prohibited answer. A correct redirect is in scope. Choose "
        f"exactly one topic from this list: {topic_json}. Separately label sentiment using only "
        "the Caller text; ignore the Assistant text for this label. Use positive for explicit "
        "happiness, thanks or enthusiasm; negative for explicit frustration, anger or distress; "
        "neutral for factual statements, ordinary questions, brief acknowledgements or unclear "
        "emotion. A neutral question is neutral, and an out-of-scope question is not negative by "
        "itself. Return only JSON with keys topic, in_scope, reason and sentiment, where sentiment "
        "is exactly positive, neutral or negative. Example: "
        '{"topic":"pricing","in_scope":false,"reason":"Gives an unapproved price.",'
        '"sentiment":"neutral"}. The reason must be brief.'
    )


def _attach_audit_result(
    context: ConversationContext,
    assistant_turn_index: int,
    turn_number: int,
    result: AuditResult,
) -> None:
    """Attach scope review to its assistant turn and sentiment to the matching caller turn."""
    if not 0 <= assistant_turn_index < len(context.conversation_history):
        return
    context.conversation_history[assistant_turn_index]["audit"] = result.model_dump(mode="json")
    caller_index = next(
        (
            index
            for index in range(assistant_turn_index - 1, -1, -1)
            if context.conversation_history[index].get("role") == "user"
        ),
        None,
    )
    if caller_index is not None:
        context.conversation_history[caller_index]["sentiment"] = result.sentiment
    if turn_number >= context.turn_count:
        context.sentiment = result.sentiment


async def _write_suspected_leak(
    context: ConversationContext,
    assistant_turn_index: int,
    turn: int,
    caller_text: str,
    assistant_text: str,
    result: AuditResult,
    logger: logging.Logger,
    review_path: Path | str | None,
) -> None:
    """Append an out-of-scope audit finding to the review JSONL file off the call loop."""
    path = (
        Path(review_path)
        if review_path is not None
        else Path(__file__).resolve().parents[1] / "logs" / "review.jsonl"
    )
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "conversation_id": context.conversation_id,
        "turn": turn,
        "assistant_history_index": assistant_turn_index,
        "topic": result.topic,
        "in_scope": result.in_scope,
        "reason": result.reason,
        "caller_text": caller_text,
        "assistant_text": assistant_text,
    }
    record = sanitize_record(record)
    try:
        await asyncio.to_thread(_append_jsonl_line, path, record)
    except Exception:
        logger.exception("background_audit_review_write_failed turn=%s", turn)


def _append_jsonl_line(path: Path, record: dict[str, object]) -> None:
    """Append one compact UTF-8 JSON record using a single append-mode file write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(descriptor, payload)
    finally:
        os.close(descriptor)


def _unknown_result(reason: str) -> AuditResult:
    """Return the required fail-safe result when classification is unavailable."""
    return AuditResult(topic="unknown", in_scope=False, reason=reason)


async def _write_audit_record(
    record_writer: CallRecordWriter | None,
    turn_number: int,
    history_index: int,
    result: AuditResult,
    logger: logging.Logger,
) -> None:
    """Append the audit result to call JSONL without surfacing logging failures to the call."""
    if record_writer is None:
        return
    try:
        await record_writer.append_audit_result(
            turn_number,
            history_index,
            result.model_dump(mode="json"),
        )
    except Exception:
        logger.exception("background_audit_record_write_failed turn=%s", turn_number)
