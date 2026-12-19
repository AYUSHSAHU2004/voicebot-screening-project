"""Create a short, source-grounded JSON summary after a call has ended."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Literal

from livekit.agents import APIConnectOptions, llm
from pydantic import BaseModel, ConfigDict, Field, field_validator

from config.scenario import ScenarioConfig
from src.call_records import mask_sensitive_text
from src.conversation_manager import ConversationContext
from src.scope_validator import check_output

SUMMARY_TIMEOUT_SECONDS = 12.0
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_PRICE_MENTION_RE = re.compile(
    r"\b(?:price|pricing|cost|rate|fee|fees|charge|charges|rupees?|rs|inr|dollars?)\b|[₹$€£]",
    re.IGNORECASE,
)
_CALLER_ATTRIBUTION_RE = re.compile(
    r"\bcaller\s+(?:said|stated|mentioned|asked|quoted|reported|shared|raised)\b",
    re.IGNORECASE,
)
_PROMISE_RE = re.compile(
    r"\b(?:will|shall|guarantee(?:d|s)?|promise(?:d)?|ensure|commit(?:ment)?)\b",
    re.IGNORECASE,
)


class CallSummary(BaseModel):
    """The strictly validated, English call summary saved in the final call record."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    summary: str = Field(min_length=1, max_length=700)
    needs: list[str] = Field(max_length=12)
    objections: list[str] = Field(max_length=12)
    next_step: str | None
    interest_level: Literal["low", "medium", "high"]

    @field_validator("summary")
    @classmethod
    def validate_summary(cls, value: str) -> str:
        """Require an English summary of no more than three sentences."""
        if _DEVANAGARI_RE.search(value):
            raise ValueError("summary must be written in English")
        sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(value) if part.strip()]
        if len(sentences) > 3:
            raise ValueError("summary must contain at most three sentences")
        return value

    @field_validator("needs", "objections")
    @classmethod
    def validate_bullet_text(cls, values: list[str]) -> list[str]:
        """Require each extracted need or objection to be a short English phrase."""
        if any(
            not value.strip() or len(value) > 240 or _DEVANAGARI_RE.search(value)
            for value in values
        ):
            raise ValueError("items must be non-empty short English phrases")
        return values

    @field_validator("next_step")
    @classmethod
    def validate_next_step(cls, value: str | None) -> str | None:
        """Require an optional next step to be short and in English."""
        if value is not None and (
            not value.strip() or len(value) > 240 or _DEVANAGARI_RE.search(value)
        ):
            raise ValueError("next_step must be null or a short English phrase")
        return value


async def summarize_call(
    context: ConversationContext,
    model: llm.LLM | object | None,
    scenario: ScenarioConfig,
    logger: logging.Logger,
    *,
    timeout_seconds: float = SUMMARY_TIMEOUT_SECONDS,
) -> dict[str, object] | None:
    """Summarize an ended call with one LLM request, returning null on every failure."""
    if context.turn_count < 2:
        logger.info("call_summary_skipped caller_turns=%d", context.turn_count)
        return None
    if model is None:
        logger.error("call_summary_failed reason=missing_model")
        return None

    try:
        raw = await _request_summary(context, model, timeout_seconds)
        summary = CallSummary.model_validate_json(raw)
        _check_summary_output(summary, context, scenario)
        return summary.model_dump(mode="json")
    except Exception:
        logger.exception("call_summary_failed conversation_id=%s", context.conversation_id)
        return None


async def _request_summary(
    context: ConversationContext,
    model: object,
    timeout_seconds: float,
) -> str:
    """Send the masked conversation turns once and collect a JSON response."""
    chat_context = llm.ChatContext.empty()
    chat_context.add_message(role="system", content=_summary_instruction())
    turns = [
        {
            "role": str(turn.get("role")),
            "content": mask_sensitive_text(str(turn.get("content", ""))),
        }
        for turn in context.conversation_history
        if turn.get("role") in {"user", "assistant"}
    ]
    chat_context.add_message(
        role="user",
        content=json.dumps(turns, ensure_ascii=False, separators=(",", ":")),
    )
    stream = model.chat(  # type: ignore[attr-defined]
        chat_ctx=chat_context,
        tools=[],
        conn_options=APIConnectOptions(max_retry=0, timeout=timeout_seconds),
    )
    parts: list[str] = []
    async with asyncio.timeout(timeout_seconds):
        async with stream as response_stream:
            async for chunk in response_stream:
                if isinstance(chunk, str):
                    parts.append(chunk)
                elif isinstance(chunk, llm.ChatChunk) and chunk.delta and chunk.delta.content:
                    parts.append(chunk.delta.content)
    return "".join(parts).strip()


def _check_summary_output(
    summary: CallSummary,
    context: ConversationContext,
    scenario: ScenarioConfig,
) -> None:
    """Run every generated text field through Gate 2 and reject unattributed money or promises."""
    text_fields = [summary.summary, *summary.needs, *summary.objections]
    if summary.next_step is not None:
        text_fields.append(summary.next_step)

    for value in text_fields:
        for sentence in _SENTENCE_SPLIT_RE.split(value):
            sentence = sentence.strip()
            if not sentence:
                continue
            if _PRICE_MENTION_RE.search(sentence) and not _CALLER_ATTRIBUTION_RE.search(sentence):
                raise ValueError("summary_price_not_attributed_to_caller")
            if _PROMISE_RE.search(sentence) and not _CALLER_ATTRIBUTION_RE.search(sentence):
                raise ValueError("summary_contains_promise")
            result = check_output(sentence, context, scenario)
            if not result.allowed:
                raise ValueError(f"summary_blocked_by_gate2:{result.topic}:{result.reason}")


def _summary_instruction() -> str:
    """Describe the exact source-only English JSON contract for a post-call summary."""
    return (
        "Summarize only information explicitly present in this call. Write every text field in "
        "English, even if the call was in Hindi. Return only a JSON object with exactly these "
        "keys: summary, needs, objections, next_step, interest_level. summary is at most three "
        "short sentences. needs and objections are arrays of short strings and may be empty. "
        "next_step is a short string only when the caller and assistant explicitly agreed on a "
        "next step; otherwise it is null. interest_level is exactly low, medium, or high, based "
        "only on what the caller said. Do not invent details. Do not state a price, amount, "
        "timeline, guarantee, or promise. If a caller discussed pricing, describe only that the "
        "caller asked or mentioned it, without repeating an amount. Never describe a future "
        "action as a commitment by CallSathi or its sales team."
    )
