"""Offline tests for safe post-call summaries and final-record persistence."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

from config.scenario import load_scenario
from src.call_records import CallRecordWriter, recover_jsonl
from src.call_summary import summarize_call
from src.conversation_manager import ConversationContext


class FakeSummaryStream:
    """Yield a configured JSON response as a model stream."""

    def __init__(self, response: str) -> None:
        """Store the response returned by the fake model."""
        self.response = response

    async def __aenter__(self) -> "FakeSummaryStream":
        """Return the stream from its async context manager."""
        return self

    async def __aexit__(self, *_args: object) -> None:
        """Close the fake stream without external resources."""

    def __aiter__(self) -> AsyncIterator[str]:
        """Yield the configured model response once."""

        async def response_stream() -> AsyncIterator[str]:
            """Yield one response chunk."""
            yield self.response

        return response_stream()


class FakeSummaryLLM:
    """Count summary requests and return a fixed response or raise an error."""

    def __init__(self, response: str | None = None, error: Exception | None = None) -> None:
        """Configure the single response or failure used by this fake model."""
        self.response = response
        self.error = error
        self.calls = 0
        self.request = ""

    def chat(self, *, chat_ctx: object, **_kwargs: object) -> FakeSummaryStream:
        """Capture the prompt and return the fixed JSON response."""
        self.calls += 1
        self.request = "\n".join(message.raw_text_content or "" for message in chat_ctx.messages())
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return FakeSummaryStream(self.response)


def valid_summary_json() -> str:
    """Return a compact valid summary fixture grounded in the test call."""
    return json.dumps(
        {
            "summary": (
                "The caller runs a dental clinic and is concerned about missed appointments. "
                "They asked about CallSathi appointment reminders."
            ),
            "needs": ["Fewer missed appointments", "Appointment reminders"],
            "objections": [],
            "next_step": None,
            "interest_level": "medium",
        }
    )


def make_context(caller_turns: int = 2) -> ConversationContext:
    """Build a small English call with the requested number of caller turns."""
    context = ConversationContext(conversation_id="summary-test")
    for index in range(caller_turns):
        context.add_user_turn(
            "I run a dental clinic and want fewer missed appointments."
            if index == 0
            else "Could reminders help with appointment calls?",
            "en",
        )
        if index < caller_turns - 1:
            context.add_assistant_turn("I can explain the appointment features.", "en")
    return context


def test_valid_summary_is_schema_checked_grounded_and_requested_once() -> None:
    """A valid English JSON response is accepted after one model request."""
    context = make_context()
    model = FakeSummaryLLM(valid_summary_json())

    result = asyncio.run(
        summarize_call(context, model, load_scenario("presale"), logging.getLogger("summary"))
    )

    assert result == json.loads(valid_summary_json())
    assert model.calls == 1
    assert "missed appointments" in model.request
    assert "Return only a JSON object" in model.request


def test_invalid_json_saves_null_and_logs_error(caplog) -> None:
    """Malformed JSON is not retried and produces a logged null summary."""
    context = make_context()
    model = FakeSummaryLLM("not json")
    logger = logging.getLogger("summary-invalid")

    with caplog.at_level(logging.ERROR, logger="summary-invalid"):
        result = asyncio.run(summarize_call(context, model, load_scenario("presale"), logger))

    assert result is None
    assert model.calls == 1
    assert "call_summary_failed" in caplog.text


def test_summary_schema_requires_every_field() -> None:
    """A syntactically valid object missing a required key is rejected."""
    context = make_context()
    fields = json.loads(valid_summary_json())
    del fields["objections"]
    model = FakeSummaryLLM(json.dumps(fields))

    result = asyncio.run(
        summarize_call(context, model, load_scenario("presale"), logging.getLogger("summary"))
    )

    assert result is None
    assert model.calls == 1


def test_call_with_fewer_than_two_caller_turns_skips_the_model() -> None:
    """A one-caller-turn call is skipped without a summary request."""
    context = make_context(caller_turns=1)
    model = FakeSummaryLLM(valid_summary_json())

    result = asyncio.run(
        summarize_call(context, model, load_scenario("presale"), logging.getLogger("summary"))
    )

    assert result is None
    assert model.calls == 0


def test_service_error_call_saves_summary_and_recovery_keeps_it(tmp_path: Path) -> None:
    """A call ending with a service error still saves its valid post-call summary."""
    context = make_context()
    model = FakeSummaryLLM(valid_summary_json())
    scenario = load_scenario("presale")
    logger = logging.getLogger("summary-error-call")

    async def finish_error_call() -> tuple[dict[str, object], dict[str, object] | None]:
        """Summarize and persist a failed call, then rebuild it from the JSONL file."""
        summary = await summarize_call(context, model, scenario, logger)
        writer = CallRecordWriter(context, tmp_path, logger)
        record = await writer.finalize(datetime.now(UTC), 17.0, "service_failure", summary)
        rebuilt = recover_jsonl(writer.jsonl_path, tmp_path / "recovered.json")
        return record, rebuilt

    record, rebuilt = asyncio.run(finish_error_call())

    assert model.calls == 1
    assert record["ended_reason"] == "service_failure"
    assert record["call_summary"] == json.loads(valid_summary_json())
    assert rebuilt == record


def test_gate_two_rejects_an_unapproved_price_in_summary() -> None:
    """A summary cannot add a price that the caller did not state."""
    context = make_context()
    output = json.dumps(
        {
            "summary": "The package costs 500 rupees.",
            "needs": [],
            "objections": [],
            "next_step": None,
            "interest_level": "low",
        }
    )
    model = FakeSummaryLLM(output)

    result = asyncio.run(
        summarize_call(context, model, load_scenario("presale"), logging.getLogger("summary"))
    )

    assert result is None
    assert model.calls == 1


def test_summary_only_mentions_pricing_as_a_caller_statement() -> None:
    """A pricing concern is retained as caller context without inventing an amount."""
    context = make_context()
    context.conversation_history[0]["content"] = "What is the price?"
    output = json.dumps(
        {
            "summary": "The caller asked about pricing and wants a demo.",
            "needs": ["The caller asked about pricing"],
            "objections": [],
            "next_step": None,
            "interest_level": "medium",
        }
    )
    model = FakeSummaryLLM(output)

    result = asyncio.run(
        summarize_call(context, model, load_scenario("presale"), logging.getLogger("summary"))
    )

    assert result is not None
    assert result["summary"] == "The caller asked about pricing and wants a demo."


def test_private_phone_is_masked_before_the_summary_request() -> None:
    """The summary provider receives a masked transcript, not the caller's phone number."""
    context = make_context()
    context.conversation_history[0]["content"] = "My number is 9876543210."
    model = FakeSummaryLLM(valid_summary_json())

    result = asyncio.run(
        summarize_call(context, model, load_scenario("presale"), logging.getLogger("summary"))
    )

    assert result is not None
    assert "9876543210" not in model.request
    assert "[REDACTED_PHONE]" in model.request


def test_summary_rejects_an_unattributed_future_promise() -> None:
    """A generated future commitment is rejected even when it has no price or deadline."""
    context = make_context()
    output = json.dumps(
        {
            "summary": "The sales team will arrange a demo.",
            "needs": [],
            "objections": [],
            "next_step": "The sales team will call.",
            "interest_level": "high",
        }
    )
    model = FakeSummaryLLM(output)

    result = asyncio.run(
        summarize_call(context, model, load_scenario("presale"), logging.getLogger("summary"))
    )

    assert result is None
