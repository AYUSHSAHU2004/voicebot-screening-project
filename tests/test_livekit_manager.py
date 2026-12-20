"""Offline tests for the initial LiveKit greeting session."""

import asyncio
import json
import logging
import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest
from livekit.agents import StopResponse, stt
from livekit.agents.llm.chat_context import ChatMessage

from config.scenario import load_scenario
from src.conversation_manager import ConversationContext
from src.livekit_manager import create_server, record_spoken_assistant, run_agent_job, run_call
from src.stt_engine import handle_transcript_event


def test_registered_job_entrypoint_is_importable_by_process_executor() -> None:
    """Keep the Linux forkserver able to serialize and resolve the registered callback."""
    assert pickle.loads(pickle.dumps(run_agent_job)) is run_agent_job
    server = create_server()
    assert server._entrypoint_fnc is run_agent_job
    assert server._drain_timeout == 90
    assert server._shutdown_process_timeout == 30


class FakeSpeech:
    """Fake speech handle that records when playback is awaited."""

    def __init__(self, room: object, caller_identity: str, session: object) -> None:
        """Create a speech handle that simulates the caller leaving after playback."""
        self.room = room
        self.caller_identity = caller_identity
        self.session = session
        self.waited = False

    async def wait_for_playout(self) -> None:
        """Mark the greeting playback complete."""
        self.waited = True
        self.session.emit(
            "conversation_item_added",
            SimpleNamespace(item=ChatMessage(role="assistant", content=[self.session.spoken[-1]])),
        )
        self.session.playout_completed.set()
        for text in self.session.scripted_user_turns:
            agent_context = getattr(self.session.agent, "conversation_context", None)
            if agent_context is not None:
                agent_context.add_user_turn(text, "en")
            self.session.emit(
                "conversation_item_added",
                SimpleNamespace(item=ChatMessage(role="user", content=[text])),
            )
        if self.session.close_with_error:
            self.session.emit("close", SimpleNamespace(reason=SimpleNamespace(value="error")))
        elif self.session.disconnect_after_speech:
            self.room.emit(
                "participant_disconnected", SimpleNamespace(identity=self.caller_identity)
            )


class FakeSession:
    """Fake AgentSession that records startup, speech and cleanup calls."""

    def __init__(self, **kwargs: object) -> None:
        """Create a fake session and retain its constructor options."""
        self.kwargs = kwargs
        self.started = False
        self.spoken: list[str] = []
        self.closed = False
        self.room: FakeRoom | None = None
        self.speech: FakeSpeech | None = None
        self.agent: object | None = None
        self.listeners: dict[str, object] = {}
        self.disconnect_after_speech = True
        self.close_with_error = False
        self.scripted_user_turns: list[str] = []
        self.playout_completed = asyncio.Event()

    async def start(self, **kwargs: object) -> None:
        """Record that the session joined its room."""
        self.started = True
        self.room = kwargs["room"]
        self.agent = kwargs["agent"]
        self.speech = FakeSpeech(self.room, "caller-1", self)

    def on(self, event: str, callback: object) -> None:
        """Subscribe to a fake session event."""
        self.listeners[event] = callback

    def off(self, event: str, callback: object) -> None:
        """Unsubscribe from a fake session event."""
        del callback
        self.listeners.pop(event, None)

    def emit(self, event: str, value: object) -> None:
        """Invoke the fake session callback for an event."""
        self.listeners[event](value)

    def say(self, text: str, **kwargs: object) -> FakeSpeech:
        """Record spoken text and return a fake speech handle."""
        del kwargs
        self.spoken.append(text)
        assert self.speech is not None
        return self.speech

    async def aclose(self) -> None:
        """Record session resource cleanup."""
        self.closed = True


class FakeRoom:
    """Fake LiveKit room with participant disconnect event registration."""

    def __init__(self, name: str) -> None:
        """Create a fake room with the given room name."""
        self.name = name
        self.callbacks: dict[str, object] = {}

    def on(self, event: str, callback: object) -> None:
        """Register a room event callback."""
        self.callbacks[event] = callback

    def off(self, event: str, callback: object) -> None:
        """Remove a previously registered room event callback."""
        del callback
        self.callbacks.pop(event, None)

    def emit(self, event: str, value: object) -> None:
        """Invoke a registered callback for a room event."""
        callback = self.callbacks[event]
        callback(value)


@pytest.mark.parametrize("start_language", ["en", "hi"])
def test_session_uses_start_language_for_the_whole_call(
    start_language: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The startup language selects STT, TTS, the greeting and the LLM reply language."""
    monkeypatch.setenv("START_LANGUAGE", start_language)
    scenario = load_scenario("presale")
    participant = SimpleNamespace(identity="caller-1")
    room = FakeRoom("test-room")

    class FakeJobContext:
        """Fake room job that supplies one connected caller."""

        def __init__(self) -> None:
            self.room = room

        async def wait_for_participant(self) -> SimpleNamespace:
            """Return the fake caller participant."""
            return participant

    sessions: list[FakeSession] = []

    def session_factory(**kwargs: object) -> FakeSession:
        """Create and retain a fake LiveKit session."""
        session = FakeSession(**kwargs)
        sessions.append(session)
        return session

    def tts_factory(language: str, selected: object) -> object:
        """Return a sentinel TTS object without contacting Sarvam."""
        return (language, selected)

    def stt_factory(selected: object) -> object:
        """Return a sentinel STT object without contacting Sarvam."""
        return selected

    def llm_factory(selected: object) -> object:
        """Return a sentinel LLM object without contacting Sarvam."""
        return selected

    context = asyncio.run(
        run_call(
            FakeJobContext(),
            scenario,
            tts_factory=tts_factory,
            stt_factory=stt_factory,
            llm_factory=llm_factory,
            session_factory=session_factory,
            record_dir=tmp_path / "logs",
        )
    )

    assert len(sessions) == 1
    assert sessions[0].started
    assert sessions[0].kwargs["vad"] is None
    assert sessions[0].kwargs["stt"] == scenario
    assert sessions[0].kwargs["tts"] == (start_language, scenario)
    assert sessions[0].kwargs["turn_handling"] == scenario.turn_handling.model_dump()
    assert sessions[0].kwargs["turn_handling"]["preemptive_generation"]["enabled"] is False
    assert sessions[0].spoken == [scenario.languages[start_language].greeting]
    assert sessions[0].speech is not None and sessions[0].speech.waited
    assert sessions[0].closed
    assert context.turn_count == 0
    assert context.current_language == start_language
    assert len(context.conversation_history) == 1
    assert context.conversation_history[0]["role"] == "assistant"
    assert context.conversation_history[0]["content"] == scenario.languages[start_language].greeting
    final_record = tmp_path / "logs" / "test-room.json"
    assert final_record.exists()
    assert json.loads(final_record.read_text(encoding="utf-8"))["ended_reason"] == "caller_left"
    assert sessions[0].agent is not None
    assert "Reply only in " not in str(sessions[0].agent.instructions)


def test_transcript_events_save_only_unique_nonempty_finals_in_order(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Interims are logged, empty finals ignored, and repeated finals stored once."""
    context = ConversationContext(conversation_id="transcript-call")
    seen_utterance_ids: set[str] = set()
    logger = logging.getLogger("transcript-test")
    caplog.set_level(logging.DEBUG, logger="transcript-test")
    events = [
        stt.SpeechEvent(
            type=stt.SpeechEventType.INTERIM_TRANSCRIPT,
            request_id="utterance-1",
            alternatives=[stt.SpeechData(language="en-IN", text="CallSathi go")],
        ),
        stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id="shared-stream-id",
            alternatives=[
                stt.SpeechData(
                    language="en-IN", text="CallSathi calls", metadata={"utterance_idx": 1}
                )
            ],
        ),
        stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id="shared-stream-id",
            alternatives=[
                stt.SpeechData(
                    language="en-IN", text="CallSathi calls", metadata={"utterance_idx": 1}
                )
            ],
        ),
        stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id="empty-utterance",
            alternatives=[stt.SpeechData(language="en-IN", text="  ")],
        ),
        stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            request_id="shared-stream-id",
            alternatives=[
                stt.SpeechData(
                    language="en-IN", text="We get ten calls", metadata={"utterance_idx": 2}
                )
            ],
        ),
    ]

    saved = [
        handle_transcript_event(context, event, seen_utterance_ids, logger) for event in events
    ]

    assert saved == [False, True, False, False, True]
    assert [turn["content"] for turn in context.conversation_history] == [
        "CallSathi calls",
        "We get ten calls",
    ]
    assert all(turn["role"] == "user" for turn in context.conversation_history)
    assert context.turn_count == 2
    assert "Partial transcript: CallSathi go" in caplog.text


def test_summary_is_requested_after_a_call_ends_with_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A call ending in a service error still gets its one post-call summary request."""
    import src.livekit_manager as manager

    scenario = load_scenario("presale")
    room = FakeRoom("summary-error-room")
    session = FakeSession()
    session.close_with_error = True
    session.scripted_user_turns = ["I run a dental clinic.", "We miss appointments."]
    calls: list[tuple[int, object]] = []
    expected_summary = {
        "summary": "The caller runs a dental clinic and misses appointments.",
        "needs": ["Fewer missed appointments"],
        "objections": [],
        "next_step": None,
        "interest_level": "medium",
    }

    class FakeJobContext:
        """Supply one caller and a room whose session will error after two turns."""

        def __init__(self) -> None:
            self.room = room

        async def wait_for_participant(self) -> SimpleNamespace:
            """Return the test caller participant."""
            return SimpleNamespace(identity="caller-1")

    async def fake_summarize(
        context: ConversationContext, model: object, selected: object, logger: object
    ) -> dict[str, object] | None:
        """Record the after-call invocation and return the test summary."""
        del selected, logger
        calls.append((context.turn_count, model))
        return expected_summary

    monkeypatch.setattr(manager, "summarize_call", fake_summarize)

    context = asyncio.run(
        run_call(
            FakeJobContext(),
            scenario,
            tts_factory=lambda language, selected: (language, selected),
            stt_factory=lambda selected: selected,
            llm_factory=lambda selected: selected,
            session_factory=lambda **_kwargs: session,
            record_dir=tmp_path / "logs",
        )
    )

    record = json.loads((tmp_path / "logs" / "summary-error-room.json").read_text("utf-8"))
    assert context.turn_count == 2
    assert record["ended_reason"] == "service_failure"
    assert record["call_summary"] == expected_summary
    assert len(calls) == 1
    assert calls[0][0] == 2


def test_spoken_assistant_event_saves_actual_text_once() -> None:
    """Only text in a playout event is saved, including an interrupted assistant item."""
    context = ConversationContext(conversation_id="interrupted-call")
    seen_item_ids: set[str] = set()
    interrupted_message = ChatMessage(
        id="speech-item-1",
        role="assistant",
        content=["The blue folder is in the top drawer"],
        interrupted=True,
    )

    assert record_spoken_assistant(context, interrupted_message, seen_item_ids)
    assert not record_spoken_assistant(context, interrupted_message, seen_item_ids)
    assert [turn["content"] for turn in context.conversation_history] == [
        "The blue folder is in the top drawer"
    ]


def test_abuse_goodbye_ends_the_livekit_call_after_playout(tmp_path: Path) -> None:
    """The third abusive turn ends the call only after the configured goodbye is spoken."""
    scenario = load_scenario("presale")
    room = FakeRoom("abuse-room")
    participant = SimpleNamespace(identity="caller-1")

    class FakeJobContext:
        """Provide a room and caller to the run_call entrypoint."""

        def __init__(self) -> None:
            self.room = room

        async def wait_for_participant(self) -> SimpleNamespace:
            """Return the connected test caller."""
            return participant

    sessions: list[FakeSession] = []

    def session_factory(**kwargs: object) -> FakeSession:
        """Create a fake session that stays connected until the agent ends the call."""
        session = FakeSession(**kwargs)
        session.disconnect_after_speech = False
        sessions.append(session)
        return session

    async def exercise_call() -> tuple[ConversationContext, FakeSession]:
        """Start a call, send three abusive turns, and wait for its goodbye cleanup."""
        call_task = asyncio.create_task(
            run_call(
                FakeJobContext(),
                scenario,
                tts_factory=lambda *_args: object(),
                stt_factory=lambda *_args: object(),
                llm_factory=lambda *_args: object(),
                session_factory=session_factory,
                record_dir=tmp_path / "logs",
            )
        )
        while not sessions or not sessions[0].started:
            await asyncio.sleep(0)
        session = sessions[0]
        assert session.agent is not None
        await session.playout_completed.wait()
        agent = session.agent
        for _ in range(3):
            context = agent.conversation_context
            text = scenario.escalation.triggers.abuse.en[0]
            context.add_user_turn(text, "en")
            try:
                await agent.handle_user_text(text, session=session)
            except StopResponse:
                pass
        context = await asyncio.wait_for(call_task, timeout=3)
        return context, session

    context, session = asyncio.run(exercise_call())

    assert session.spoken == [
        scenario.languages["en"].greeting,
        scenario.escalation.lines.calm.en,
        scenario.escalation.lines.warning.en,
        scenario.escalation.lines.goodbye.en,
    ]
    assert session.closed
    assert context.escalation_reason == "abusive_language"
    assert context.runtime_state().end_call_after_reply
