"""Tests for per-call conversation state and context-local JSON logs."""

import asyncio
import io
import json
import logging
from datetime import datetime

from src.conversation_manager import ConversationContext
from src.logging_setup import (
    JsonFormatter,
    configure_logging,
    reset_conversation_id,
    set_conversation_id,
)


def test_context_export_matches_assignment_shape() -> None:
    """JSON export includes escalation metadata and the required turn shape."""
    context = ConversationContext(conversation_id="call-1", scenario="presale")
    context.add_user_turn("Hello")
    context.add_assistant_turn("नमस्ते")
    context.record_language_switch("hi")
    exported = json.loads(context.export_json())

    assert set(exported) == {
        "conversation_id",
        "current_language",
        "language_history",
        "user_intent",
        "entities_extracted",
        "conversation_history",
        "scenario",
        "conversation_start_time",
        "turn_count",
        "sentiment",
        "escalated",
        "escalation_reason",
        "escalation_turn_number",
    }
    assert exported["current_language"] == "hi"
    assert exported["turn_count"] == 1
    assert exported["escalated"] is False
    context.mark_escalated("caller_upset")
    escalated_export = json.loads(context.export_json())
    assert escalated_export["escalation_reason"] == "caller_upset"
    assert escalated_export["escalation_turn_number"] == 1
    assert datetime.fromisoformat(exported["conversation_start_time"])
    assert [turn["role"] for turn in exported["conversation_history"]] == [
        "user",
        "assistant",
    ]
    for turn in exported["conversation_history"]:
        assert set(turn) == {"role", "content", "language", "timestamp"}
        datetime.fromisoformat(turn["timestamp"])
    assert exported["language_history"][0]["to"] == "hi"


def test_async_calls_keep_histories_and_log_ids_separate() -> None:
    """Concurrent task contexts isolate conversation turns and JSON log identifiers."""
    logger = configure_logging(logging.INFO)
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)

    async def run_call(call_id: str, text: str) -> ConversationContext:
        """Bind one call id, record its own turns, and emit a log entry."""
        context = ConversationContext(conversation_id=call_id)
        token = set_conversation_id(call_id)
        try:
            context.add_user_turn(text)
            await asyncio.sleep(0)
            context.add_assistant_turn(f"reply {text}")
            logger.info("handled %s", text)
        finally:
            reset_conversation_id(token)
        return context

    async def run_together() -> tuple[ConversationContext, ConversationContext]:
        """Run both conversations concurrently and return their isolated states."""
        return await asyncio.gather(run_call("call-a", "alpha"), run_call("call-b", "beta"))

    try:
        first, second = asyncio.run(run_together())
    finally:
        logger.removeHandler(handler)

    assert [turn["content"] for turn in first.conversation_history] == [
        "alpha",
        "reply alpha",
    ]
    assert [turn["content"] for turn in second.conversation_history] == [
        "beta",
        "reply beta",
    ]
    records = [json.loads(line) for line in output.getvalue().splitlines()]
    assert {record["conversation_id"] for record in records} == {"call-a", "call-b"}
    assert {record["message"] for record in records} == {"handled alpha", "handled beta"}
    assert all(
        set(record) == {"timestamp", "level", "message", "conversation_id"} for record in records
    )
