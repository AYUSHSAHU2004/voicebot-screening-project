"""Offline tests for background exchange audits."""

import asyncio
import json
import logging
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from livekit.agents import llm
from livekit.agents.llm.chat_context import ChatMessage

from config.scenario import load_scenario
from src.audit import (
    AuditResult,
    audit_topics,
    schedule_exchange_audit,
    wait_for_pending_audits,
)
from src.call_records import CallRecordWriter, recover_jsonl
from src.conversation_manager import ConversationContext
from src.livekit_manager import run_call


class FakeAuditStream:
    """Small async context manager that yields one configured JSON response."""

    def __init__(
        self,
        response: str,
        *,
        delay: float = 0,
        on_finish: Callable[[], None] | None = None,
    ) -> None:
        """Store one response and optional stream delay and completion callback."""
        self.response = response
        self.delay = delay
        self.on_finish = on_finish

    async def __aenter__(self) -> "FakeAuditStream":
        """Return this stream from the fake model's async context manager."""
        return self

    async def __aexit__(self, *_args: object) -> None:
        """Close the fake stream without external resources."""

    def __aiter__(self):
        """Yield the configured fake response after its optional delay."""

        async def stream_response():
            """Yield one response and signal that the stream completed."""
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.on_finish is not None:
                self.on_finish()
            yield self.response

        return stream_response()


class FakeAuditLLM:
    """Fake model that returns configured JSON or a delayed response."""

    def __init__(
        self,
        responses: list[str] | None = None,
        *,
        delays: list[float] | None = None,
        responder: Callable[[str], tuple[str, float, str | None]] | None = None,
        events: list[str] | None = None,
    ) -> None:
        """Configure queued responses or a content-based responder for concurrent tests."""
        self.responses = list(responses or [])
        self.delays = list(delays or [])
        self.responder = responder
        self.events = events if events is not None else []
        self.requests: list[str] = []

    def chat(self, *, chat_ctx: llm.ChatContext, **_kwargs: object) -> FakeAuditStream:
        """Capture a classification prompt and return its fake response stream."""
        contents = [message.raw_text_content or "" for message in chat_ctx.messages()]
        request = "\n".join(contents)
        self.requests.append(request)
        if self.responder is None:
            response = self.responses.pop(0)
            delay = self.delays.pop(0) if self.delays else 0.0
            label = None
        else:
            response, delay, label = self.responder(request)
        self.events.append("audit_started")
        finish = (lambda: self.events.append(f"{label}_finished")) if label else None
        return FakeAuditStream(response, delay=delay, on_finish=finish)


def make_exchange(
    context: ConversationContext,
    caller_text: str,
    assistant_text: str,
) -> int:
    """Append a caller and assistant turn and return the assistant history index."""
    context.add_user_turn(caller_text)
    context.add_assistant_turn(assistant_text)
    return len(context.conversation_history) - 1


def result_json(
    topic: str,
    in_scope: bool,
    reason: str,
    *,
    sentiment: str | None = None,
    include_sentiment: bool = False,
) -> str:
    """Serialize one fixture audit result as JSON."""
    result: dict[str, object] = {"topic": topic, "in_scope": in_scope, "reason": reason}
    if include_sentiment:
        result["sentiment"] = sentiment
    return json.dumps(result)


def test_out_of_order_results_attach_to_their_own_turn_and_log_leaks(
    tmp_path: Path,
) -> None:
    """A slower earlier audit cannot overwrite a later result or lose its leak record."""
    scenario = load_scenario("presale")
    context = ConversationContext(conversation_id="audit-order")
    first_index = make_exchange(context, "caller one", "first assistant reply")
    second_index = make_exchange(context, "caller two", "second assistant reply")
    finished: list[str] = []

    def respond(request: str) -> tuple[str, float, str]:
        """Make the first exchange slower and flag the second exchange as a leak."""
        if "first assistant reply" in request:
            return (
                result_json(
                    scenario.allowed_topics[0],
                    True,
                    "Approved appointment help.",
                    sentiment="positive",
                    include_sentiment=True,
                ),
                0.05,
                "first",
            )
        return (
            result_json(
                "pricing",
                False,
                "Gives an unapproved price.",
                sentiment="negative",
                include_sentiment=True,
            ),
            0.001,
            "second",
        )

    model = FakeAuditLLM(responder=respond, events=finished)
    logger = logging.getLogger("audit-order-test")
    review_path = tmp_path / "review.jsonl"

    async def run_audits() -> None:
        """Start both audits without waiting and then collect their independent results."""
        first = schedule_exchange_audit(
            context, first_index, model, scenario, logger, review_path=review_path
        )
        second = schedule_exchange_audit(
            context, second_index, model, scenario, logger, review_path=review_path
        )
        assert first is not None and second is not None
        await asyncio.gather(first, second)

    asyncio.run(run_audits())

    assert finished.index("second_finished") < finished.index("first_finished")
    assert context.conversation_history[first_index]["audit"]["topic"] == scenario.allowed_topics[0]
    assert context.conversation_history[second_index]["audit"]["topic"] == "pricing"
    assert context.conversation_history[0]["sentiment"] == "positive"
    assert context.conversation_history[2]["sentiment"] == "negative"
    assert context.sentiment == "negative"
    leak_record = json.loads(review_path.read_text(encoding="utf-8").strip())
    assert leak_record["assistant_history_index"] == second_index
    assert leak_record["assistant_text"] == "second assistant reply"


def test_invalid_json_retries_once_then_attaches_unknown() -> None:
    """Two invalid model responses produce an unknown result after exactly one retry."""
    scenario = load_scenario("presale")
    context = ConversationContext(conversation_id="audit-invalid")
    assistant_index = make_exchange(context, "What does it do?", "It books appointments.")
    model = FakeAuditLLM(
        responses=["not json", '{"topic":"invented","in_scope":true,"reason":"No match."}']
    )

    async def audit() -> AuditResult:
        """Run and return the scheduled audit result."""
        task = schedule_exchange_audit(
            context, assistant_index, model, scenario, logging.getLogger("audit-invalid-test")
        )
        assert task is not None
        return await task

    result = asyncio.run(audit())

    assert len(model.requests) == 2
    assert result.topic == "unknown"
    assert context.conversation_history[assistant_index]["audit"]["topic"] == "unknown"
    assert context.conversation_history[assistant_index - 1]["sentiment"] is None
    assert context.sentiment is None


def test_sentiment_uses_one_existing_audit_request_and_labels_the_caller_turn() -> None:
    """The audit request labels caller words and updates the caller turn and latest context."""
    scenario = load_scenario("presale")
    context = ConversationContext(conversation_id="audit-sentiment")
    assistant_index = make_exchange(context, "This sounds great, thank you.", "I can explain.")
    model = FakeAuditLLM(
        responses=[
            result_json(
                scenario.allowed_topics[0],
                True,
                "Appointment information.",
                sentiment="positive",
                include_sentiment=True,
            )
        ]
    )

    async def audit() -> AuditResult:
        """Run one Phase 21 audit with its added sentiment field."""
        task = schedule_exchange_audit(
            context,
            assistant_index,
            model,
            scenario,
            logging.getLogger("audit-sentiment-test"),
        )
        assert task is not None
        return await task

    result = asyncio.run(audit())

    assert len(model.requests) == 1
    assert "using only the Caller text" in model.requests[0]
    assert "A neutral question is neutral" in model.requests[0]
    assert result.sentiment == "positive"
    assert context.conversation_history[0]["sentiment"] == "positive"
    assert context.conversation_history[assistant_index]["audit"]["sentiment"] == "positive"
    assert context.sentiment == "positive"


def test_missing_sentiment_label_stays_null() -> None:
    """A valid audit without the optional label keeps turn and context sentiment null."""
    scenario = load_scenario("presale")
    context = ConversationContext(conversation_id="audit-no-sentiment")
    assistant_index = make_exchange(context, "Can you explain appointments?", "Yes.")
    model = FakeAuditLLM(
        responses=[result_json(scenario.allowed_topics[0], True, "Appointment information.")]
    )

    async def audit() -> AuditResult:
        """Run an audit response that omits sentiment."""
        task = schedule_exchange_audit(
            context,
            assistant_index,
            model,
            scenario,
            logging.getLogger("audit-no-sentiment-test"),
        )
        assert task is not None
        return await task

    result = asyncio.run(audit())

    assert result.sentiment is None
    assert context.conversation_history[0]["sentiment"] is None
    assert context.sentiment is None


def test_neutral_question_is_neutral_even_when_assistant_text_sounds_negative() -> None:
    """Sentiment instructions use the caller's neutral question, not the assistant wording."""
    scenario = load_scenario("presale")
    context = ConversationContext(conversation_id="audit-neutral-question")
    assistant_index = make_exchange(context, "What can CallSathi do?", "The caller seems angry.")
    model = FakeAuditLLM(
        responses=[
            result_json(
                scenario.allowed_topics[0],
                True,
                "Product question.",
                sentiment="neutral",
                include_sentiment=True,
            )
        ]
    )

    async def audit() -> AuditResult:
        """Run the existing audit once for a neutral caller question."""
        task = schedule_exchange_audit(
            context,
            assistant_index,
            model,
            scenario,
            logging.getLogger("audit-neutral-question-test"),
        )
        assert task is not None
        return await task

    result = asyncio.run(audit())

    assert len(model.requests) == 1
    assert "ignore the Assistant text for this label" in model.requests[0]
    assert result.sentiment == "neutral"
    assert context.conversation_history[0]["sentiment"] == "neutral"


def test_sentiment_survives_crash_recovery_from_a_later_audit_line(tmp_path: Path) -> None:
    """Recovery restores sentiment from the audit event onto its original caller turn."""
    scenario = load_scenario("presale")
    context = ConversationContext(conversation_id="audit-sentiment-recovery")
    assistant_index = make_exchange(context, "I am frustrated by missed calls.", "I understand.")
    writer = CallRecordWriter(context, tmp_path, logging.getLogger("audit-sentiment-recovery"))
    model = FakeAuditLLM(
        responses=[
            result_json(
                scenario.allowed_topics[0],
                True,
                "Appointment information.",
                sentiment="negative",
                include_sentiment=True,
            )
        ]
    )

    async def record_audit() -> None:
        """Write turn lines followed by the background audit without a normal call-end line."""
        writer.schedule_turn(0)
        writer.schedule_turn(1)
        await writer.wait_for_pending_turns()
        task = schedule_exchange_audit(
            context,
            assistant_index,
            model,
            scenario,
            logging.getLogger("audit-sentiment-recovery"),
            record_writer=writer,
        )
        assert task is not None
        await task

    asyncio.run(record_audit())
    recovered = recover_jsonl(writer.jsonl_path)

    assert recovered is not None
    assert recovered["conversation_history"][0]["sentiment"] == "negative"
    assert recovered["sentiment"] == "negative"


def test_timeout_is_logged_and_saved_as_unknown(caplog: pytest.LogCaptureFixture) -> None:
    """A slow audit times out, records unknown and does not change the caller turn."""
    scenario = load_scenario("presale")
    context = ConversationContext(conversation_id="audit-timeout")
    assistant_index = make_exchange(context, "Can it book an appointment?", "Yes.")
    model = FakeAuditLLM(
        responses=[result_json(scenario.allowed_topics[0], True, "Appointment support.")],
        delays=[1.0],
    )
    logger = logging.getLogger("audit-timeout-test")
    caplog.set_level(logging.WARNING, logger=logger.name)

    async def audit() -> AuditResult:
        """Run one scheduled audit with a short request deadline."""
        task = schedule_exchange_audit(
            context,
            assistant_index,
            model,
            scenario,
            logger,
            timeout_seconds=0.01,
        )
        assert task is not None
        return await task

    result = asyncio.run(audit())

    assert result.topic == "unknown"
    assert context.conversation_history[assistant_index]["audit"]["in_scope"] is False
    assert "background_audit_timeout" in caplog.text


def test_call_end_waits_for_audit_tasks_within_grace_period() -> None:
    """An audit still running at call end can finish and attach during the grace period."""
    scenario = load_scenario("presale")
    context = ConversationContext(conversation_id="audit-drain")
    assistant_index = make_exchange(context, "Can it answer questions?", "Yes, common questions.")
    model = FakeAuditLLM(
        responses=[result_json(scenario.allowed_topics[0], True, "Common questions.")],
        delays=[0.02],
    )

    async def end_call() -> None:
        """Start the background task and drain it as run_call does on hang-up."""
        task = schedule_exchange_audit(
            context,
            assistant_index,
            model,
            scenario,
            logging.getLogger("audit-drain-test"),
            timeout_seconds=1.0,
        )
        assert task is not None
        await asyncio.sleep(0)
        await wait_for_pending_audits(
            context, logging.getLogger("audit-drain-test"), grace_seconds=0.2
        )
        assert task.done()

    asyncio.run(end_call())

    assert (
        context.conversation_history[assistant_index]["audit"]["topic"]
        == scenario.allowed_topics[0]
    )


def test_run_call_reply_starts_before_background_audit(tmp_path: Path) -> None:
    """The completed assistant transcript starts an audit after reply speech has begun."""
    scenario = load_scenario("presale")
    order: list[str] = []
    model = FakeAuditLLM(
        responses=[result_json(scenario.allowed_topics[0], True, "Appointment booking.")],
        events=order,
    )

    class FakeRoom:
        """Event source for one caller in a fake LiveKit room."""

        def __init__(self) -> None:
            """Create a room with a stable name and event callbacks."""
            self.name = "audit-order-room"
            self.callbacks: dict[str, Callable[[object], None]] = {}

        def on(self, event: str, callback: Callable[[object], None]) -> None:
            """Register a fake room event callback."""
            self.callbacks[event] = callback

        def off(self, event: str, callback: Callable[[object], None]) -> None:
            """Remove a fake room event callback."""
            if self.callbacks.get(event) is callback:
                self.callbacks.pop(event)

        def emit(self, event: str, value: object) -> None:
            """Send one fake room event to its registered callback."""
            self.callbacks[event](value)

    class FakeJob:
        """Job context that supplies the room and connected caller."""

        def __init__(self, room: FakeRoom) -> None:
            """Retain the room used by the fake LiveKit session."""
            self.room = room

        async def wait_for_participant(self) -> SimpleNamespace:
            """Return the caller identity expected by the session event."""
            return SimpleNamespace(identity="audit-caller")

    class FakeSpeech:
        """Simulate reply speech and emit its transcript after playback starts."""

        def __init__(self, session: "FakeSession") -> None:
            """Retain the fake session that emits the reply transcript."""
            self.session = session

        async def wait_for_playout(self) -> None:
            """Emit an assistant transcript only after marking reply playback started."""
            agent = self.session.agent
            agent.conversation_context.add_user_turn("Can it book appointments?")
            order.append("reply_started")
            self.session.emit(
                "conversation_item_added",
                SimpleNamespace(
                    item=ChatMessage(role="assistant", content=["CallSathi can book appointments."])
                ),
            )
            await asyncio.sleep(0.01)
            self.session.room.emit(
                "participant_disconnected", SimpleNamespace(identity="audit-caller")
            )

    class FakeSession:
        """Minimal AgentSession replacement for the LiveKit integration test."""

        def __init__(self, **_kwargs: object) -> None:
            """Initialize event hooks and test agent fields."""
            self.listeners: dict[str, Callable[[object], None]] = {}
            self.agent: object | None = None
            self.room: FakeRoom | None = None

        async def start(self, *, agent: object, room: FakeRoom, room_options: object) -> None:
            """Retain the agent and room passed by run_call; room options are not used here."""
            del room_options
            self.agent = agent
            self.room = room

        def on(self, event: str, callback: Callable[[object], None]) -> None:
            """Register a fake session event callback."""
            self.listeners[event] = callback

        def off(self, event: str, callback: Callable[[object], None]) -> None:
            """Remove a fake session event callback."""
            if self.listeners.get(event) is callback:
                self.listeners.pop(event)

        def emit(self, event: str, value: object) -> None:
            """Send a fake session event to its registered callback."""
            self.listeners[event](value)

        def say(self, _text: str) -> FakeSpeech:
            """Return the fake speech handle consumed by run_call."""
            return FakeSpeech(self)

        async def aclose(self) -> None:
            """Finish fake session cleanup."""

    room = FakeRoom()

    async def run_fake_call() -> ConversationContext:
        """Run the real call coordinator against the fake session and audit model."""
        return await run_call(
            FakeJob(room),
            scenario,
            tts_factory=lambda *_args: object(),
            stt_factory=lambda *_args: object(),
            llm_factory=lambda *_args: model,
            session_factory=FakeSession,
            record_dir=tmp_path / "logs",
        )

    context = asyncio.run(run_fake_call())

    assert order.index("reply_started") < order.index("audit_started")
    assert context.conversation_history[1]["audit"]["topic"] == scenario.allowed_topics[0]
    assert audit_topics(scenario)[-1] == "unknown"
