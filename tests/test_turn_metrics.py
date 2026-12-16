"""Tests for per-turn latency metric recording and logging."""

import logging

from livekit.agents.llm.chat_context import ChatMessage

from src.conversation_manager import ConversationContext
from src.livekit_manager import record_conversation_item


def test_metrics_attach_to_their_turn_and_missing_values_stay_null(
    caplog,
) -> None:
    """Turn metrics are converted to milliseconds, matched by turn, and logged once."""
    context = ConversationContext(conversation_id="metrics-call")
    context.add_user_turn("Can you help with my calls?")
    seen_item_ids: set[str] = set()
    logger = logging.getLogger("turn-metrics-test")
    caplog.set_level(logging.INFO, logger="turn-metrics-test")
    user_item = ChatMessage(
        id="user-turn-1",
        role="user",
        content=["Can you help with my calls?"],
        metrics={"transcription_delay": 0.08},
    )
    assistant_item = ChatMessage(
        id="assistant-turn-1",
        role="assistant",
        content=["Yes, I can help with that."],
        metrics={
            "e2e_latency": 0.7,
            "llm_node_ttft": 0.12,
            "tts_node_ttfb": 0.2,
        },
        interrupted=True,
    )

    assert record_conversation_item(context, user_item, seen_item_ids, logger)
    assert record_conversation_item(context, assistant_item, seen_item_ids, logger)
    assert not record_conversation_item(context, assistant_item, seen_item_ids, logger)

    user_turn, assistant_turn = context.conversation_history
    assert user_turn["metrics"] == {
        "e2e_latency_ms": None,
        "transcription_delay_ms": 80.0,
        "llm_node_ttft_ms": None,
        "tts_node_ttfb_ms": None,
    }
    assert user_turn["caller_interrupted"] is False
    assert assistant_turn["content"] == "Yes, I can help with that."
    assert assistant_turn["metrics"] == {
        "e2e_latency_ms": 700.0,
        "transcription_delay_ms": None,
        "llm_node_ttft_ms": 120.0,
        "tts_node_ttfb_ms": 200.0,
    }
    assert assistant_turn["caller_interrupted"] is True
    assert caplog.text.count("turn_metrics role=") == 2
    assert "transcription_delay_ms=80.0" in caplog.text
    assert "e2e_latency_ms=700.0" in caplog.text
    assert "caller_interrupted=True" in caplog.text


def test_all_missing_metrics_are_saved_as_null() -> None:
    """Absent metric fields remain null rather than being written as zero."""
    context = ConversationContext(conversation_id="empty-metrics-call")
    context.add_user_turn("hmm")
    item = ChatMessage(id="hmm-turn", role="user", content=["hmm"])
    logger = logging.getLogger("empty-turn-metrics-test")

    assert record_conversation_item(context, item, set(), logger)

    assert context.conversation_history[0]["metrics"] == {
        "e2e_latency_ms": None,
        "transcription_delay_ms": None,
        "llm_node_ttft_ms": None,
        "tts_node_ttfb_ms": None,
    }
