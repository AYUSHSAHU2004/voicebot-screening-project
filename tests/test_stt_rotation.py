"""Offline tests for Phase 28: handing the call to a new agent before Sarvam's 30-minute limit."""

import asyncio
import inspect
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from livekit.agents import Agent, llm
from livekit.agents.utils import is_given
from livekit.agents.voice import agent_activity

from config.scenario import ScenarioConfig, load_scenario
from config.settings import Settings
from src.conversation_manager import ConversationContext
from src.livekit_manager import run_call
from src.llm_processor import PresaleAgent
from src.stt_rotation import SttRotation
from tests.test_livekit_manager import FakeRoom, FakeSession

SCENARIO = load_scenario("presale")


@pytest.fixture
def app_log() -> Iterator[list[str]]:
    """Collect messages from the app logger, which does not propagate to pytest's caplog."""
    messages: list[str] = []

    class ListHandler(logging.Handler):
        """Keep every message."""

        def emit(self, record: logging.LogRecord) -> None:
            """Store the formatted message."""
            messages.append(record.getMessage())

    handler = ListHandler(level=logging.DEBUG)
    logger = logging.getLogger("callsathi")
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield messages
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


class FakeLLM(llm.LLM):
    """An LLM that is never asked anything in these tests."""

    def chat(self, **kwargs: object) -> llm.LLMStream:
        """Never called."""
        raise NotImplementedError


class StateSession:
    """The parts of AgentSession the rotation reads: states, speech, agent and update_agent."""

    def __init__(self, agent: PresaleAgent) -> None:
        """Start quiet, with the given agent running."""
        self.user_state = "listening"
        self.agent_state = "listening"
        self.current_speech: object | None = None
        self.current_agent: PresaleAgent = agent
        self.handovers: list[PresaleAgent] = []

    def update_agent(self, agent: PresaleAgent) -> None:
        """Swap the running agent, as LiveKit does."""
        self.handovers.append(agent)
        self.current_agent = agent


def _agent(context: ConversationContext | None = None) -> PresaleAgent:
    """A presale agent for a new English call."""
    return PresaleAgent(
        context or ConversationContext(conversation_id="long-call"), SCENARIO, FakeLLM()
    )


def _rotation(
    session: StateSession,
    *,
    rotate: float = 0.02,
    quiet_wait: float = 5.0,
    hold: float = 0.05,
) -> SttRotation:
    """A rotation with short test timings that polls every 5 ms."""
    return SttRotation(
        session.current_agent.conversation_context,
        session,
        rotate_after_seconds=rotate,
        quiet_wait_seconds=quiet_wait,
        quiet_hold_seconds=hold,
        logger=logging.getLogger("callsathi"),
        poll_seconds=0.005,
    )


async def _until(condition: object, seconds: float = 3.0) -> None:
    """Wait until condition() is true, failing the test after seconds."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    while not condition():  # type: ignore[operator]
        assert loop.time() < deadline, "condition not reached in time"
        await asyncio.sleep(0.005)


# --- The source this phase relies on ----------------------------------------------------------


def test_livekit_only_reuses_the_stt_pipeline_with_the_default_stt_node() -> None:
    """In 1.9.3 a handover keeps the old stream only if both agents use the default stt_node.

    PresaleAgent overrides it, so update_agent() starts a new pipeline and a new STT stream.
    This fails if a LiveKit upgrade changes the rule, which would silently break Phase 28.
    """
    source = inspect.getsource(agent_activity.AgentActivity._detach_reusable_resources)

    assert "type(self.agent).stt_node is Agent.stt_node" in source
    assert "type(new_activity.agent).stt_node is Agent.stt_node" in source
    assert PresaleAgent.stt_node is not Agent.stt_node


def test_each_stt_node_run_logs_its_stream_number(
    monkeypatch: pytest.MonkeyPatch, app_log: list[str]
) -> None:
    """stt_node logs stt_stream_opened with the agent's stream number: the proof line."""

    async def no_events(*_args: object) -> object:
        """A default node that opens nothing and yields nothing."""
        if False:
            yield None

    monkeypatch.setattr(Agent.default, "stt_node", no_events)
    first = _agent()
    second = first.successor()

    async def run_both() -> None:
        """Run each agent's stt_node to the end."""
        for agent in (first, second):
            async for _ in agent.stt_node(None, None):  # type: ignore[arg-type]
                pass

    asyncio.run(run_both())

    assert [m for m in app_log if m.startswith("stt_stream_opened")] == [
        "stt_stream_opened stream=1 language=en",
        "stt_stream_opened stream=2 language=en",
    ]


# --- State carried over -----------------------------------------------------------------------


def test_the_successor_carries_the_whole_call_state() -> None:
    """Same context, counters, language, LLM, writer and seen transcripts; history copied."""
    context = ConversationContext(conversation_id="carry", current_language="hi")
    context.add_user_turn("मेरी company का नाम Sharma Clinic है।", "hi")
    context.add_assistant_turn("धन्यवाद, Sharma Clinic के बारे में बताइए।", "hi")
    context.entities_extracted["company"] = "Sharma Clinic"
    runtime = context.runtime_state()
    runtime.abusive_turn_count = 1
    runtime.unclear_turn_streak = 1
    runtime.consecutive_out_of_scope_turns = 2
    runtime.false_interruption_count = 3
    writer = object()
    old = PresaleAgent(
        context,
        SCENARIO,
        FakeLLM(),
        booking_db_path="data/x.sqlite3",
        call_record_writer=writer,  # type: ignore[arg-type]
    )
    old.seen_utterance_ids.add("req-1:0")
    chat_ctx = old.chat_ctx.copy()
    chat_ctx.items.append(
        llm.FunctionCall(call_id="c1", name="save_lead_details", arguments='{"company":"x"}')
    )
    chat_ctx.items.append(
        llm.FunctionCallOutput(
            call_id="c1", name="save_lead_details", output="saved", is_error=False
        )
    )
    old._chat_ctx = chat_ctx  # what LiveKit holds after a tool call

    new = old.successor()

    assert new is not old
    assert new.conversation_context is context
    assert new.conversation_context.current_language == "hi"
    assert new.conversation_context.runtime_state() is runtime
    assert (runtime.abusive_turn_count, runtime.unclear_turn_streak) == (1, 1)
    assert new.llm_model is old.llm_model
    assert new.call_record_writer is writer
    assert new.booking_db_path == old.booking_db_path
    assert new.transcript_logger is old.transcript_logger
    assert new.seen_utterance_ids == {"req-1:0"}
    assert new.stt_stream_number == old.stt_stream_number + 1 == 2
    assert [item.type for item in new.chat_ctx.items] == [item.type for item in chat_ctx.items]
    assert [m.text_content for m in new.chat_ctx.messages()] == [
        m.text_content for m in chat_ctx.messages()
    ]
    assert new.instructions == old.instructions


def test_the_successor_history_is_a_copy() -> None:
    """Changing the new agent's chat history leaves the old agent's alone."""
    context = ConversationContext(conversation_id="copy")
    context.add_user_turn("Hello", "en")
    old = _agent(context)
    new = old.successor()

    new._chat_ctx.add_message(role="user", content="Only in the new agent")

    assert "Only in the new agent" not in [m.text_content for m in old.chat_ctx.messages()]


def test_the_voice_is_the_sessions_so_a_handover_keeps_it() -> None:
    """Neither agent has its own voice; the session's voice (and language) carries on."""
    old = _agent()
    new = old.successor()

    assert not is_given(old.tts) and not is_given(new.tts)


def test_the_successor_does_not_greet() -> None:
    """PresaleAgent has no on_enter, so LiveKit starts the new agent silently."""
    assert PresaleAgent.on_enter is Agent.on_enter


# --- When the handover happens ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "busy_value"),
    [
        ("user_state", "speaking"),
        ("agent_state", "speaking"),
        ("agent_state", "thinking"),  # a reply being generated or a tool running
        ("current_speech", object()),  # a line queued but not started
    ],
)
def test_no_handover_while_someone_is_speaking_or_busy(field: str, busy_value: object) -> None:
    """While busy, nothing happens; once quiet long enough, the handover follows."""

    async def scenario() -> tuple[int, int, str]:
        """Stay busy past the rotate time, then go quiet."""
        session = StateSession(_agent())
        setattr(session, field, busy_value)
        rotation = _rotation(session)
        rotation.start()
        await asyncio.sleep(0.2)
        during_busy = len(session.handovers)
        setattr(session, field, "listening" if field != "current_speech" else None)
        await _until(lambda: session.handovers)
        await rotation.aclose()
        return (
            during_busy,
            len(session.handovers),
            session.current_agent.conversation_context.conversation_id,
        )

    during_busy, after, call_id = asyncio.run(scenario())

    assert during_busy == 0
    assert after == 1
    assert call_id == "long-call"


def test_a_short_pause_is_not_enough() -> None:
    """A pause shorter than the hold time (a caller turn still being committed) does not count."""

    async def scenario() -> int:
        """Flip the caller between speaking and brief pauses."""
        session = StateSession(_agent())
        session.user_state = "speaking"
        rotation = _rotation(session, hold=0.1)
        rotation.start()
        await asyncio.sleep(0.05)
        for _ in range(10):
            session.user_state = "listening"
            await asyncio.sleep(0.03)
            session.user_state = "speaking"
            await asyncio.sleep(0.01)
        count = len(session.handovers)
        await rotation.aclose()
        return count

    assert asyncio.run(scenario()) == 0


def test_a_caller_who_is_away_counts_as_quiet() -> None:
    """The silence handler's away state is a pause, not speech."""

    async def scenario() -> int:
        """Rotate while the caller is away."""
        session = StateSession(_agent())
        session.user_state = "away"
        rotation = _rotation(session)
        rotation.start()
        await _until(lambda: session.handovers)
        await rotation.aclose()
        return len(session.handovers)

    assert asyncio.run(scenario()) == 1


def test_no_quiet_moment_hands_over_when_the_next_bot_reply_ends(app_log: list[str]) -> None:
    """After the quiet wait, the end of the next reply triggers it, even with the caller talking."""

    async def scenario() -> tuple[int, int, int]:
        """Never go quiet; end one reply before the wait is over and one after."""
        session = StateSession(_agent())
        session.user_state = "speaking"
        rotation = _rotation(session, quiet_wait=0.15)
        rotation.start()
        await asyncio.sleep(0.05)
        rotation.on_agent_state_changed(
            SimpleNamespace(old_state="speaking", new_state="listening")
        )
        await asyncio.sleep(0.05)
        before_wait_over = len(session.handovers)
        await _until(lambda: any("stt_rotation_no_quiet_moment" in m for m in app_log))
        rotation.on_agent_state_changed(SimpleNamespace(old_state="thinking", new_state="speaking"))
        await asyncio.sleep(0.03)
        while_speaking = len(session.handovers)
        rotation.on_agent_state_changed(
            SimpleNamespace(old_state="speaking", new_state="listening")
        )
        await _until(lambda: session.handovers)
        await rotation.aclose()
        return before_wait_over, while_speaking, len(session.handovers)

    assert asyncio.run(scenario()) == (0, 0, 1)
    assert any(
        "stt_rotation_handover handover=1 mode=after_reply next_stream=2" in m for m in app_log
    )


def test_two_handovers_restart_the_timer_each_time(app_log: list[str]) -> None:
    """Each handover starts a new period; the third agent is stream 3."""

    async def scenario() -> tuple[list[int], int]:
        """Let two periods pass in a quiet call."""
        session = StateSession(_agent())
        rotation = _rotation(session, rotate=0.1)
        rotation.start()
        loop = asyncio.get_running_loop()
        times: list[float] = []
        started = loop.time()
        await _until(lambda: len(session.handovers) >= 1)
        times.append(loop.time() - started)
        await _until(lambda: len(session.handovers) >= 2)
        times.append(loop.time() - started)
        await rotation.aclose()
        streams = [agent.stt_stream_number for agent in session.handovers]
        assert times[1] - times[0] >= 0.1  # the second waited a whole new period
        return streams, session.current_agent.conversation_context.runtime_state().stt_handovers

    assert asyncio.run(scenario()) == ([2, 3], 2)


def test_a_refused_handover_is_logged_and_tried_again(app_log: list[str]) -> None:
    """If LiveKit refuses update_agent, the call goes on and the next quiet moment retries."""

    async def scenario() -> int:
        """Refuse the first swap only."""
        session = StateSession(_agent())
        original = session.update_agent
        refusals = [RuntimeError("cannot update agent")]

        def flaky(agent: PresaleAgent) -> None:
            """Raise once, then swap."""
            if refusals:
                raise refusals.pop()
            original(agent)

        session.update_agent = flaky  # type: ignore[method-assign]
        rotation = _rotation(session)
        rotation.start()
        await _until(lambda: session.handovers)
        await rotation.aclose()
        return len(session.handovers)

    assert asyncio.run(scenario()) == 1
    assert any(m.startswith("stt_rotation_handover_failed") for m in app_log)


# --- Through run_call -------------------------------------------------------------------------


class RotatingSession(FakeSession):
    """FakeSession with the states, current_agent and update_agent the rotation uses."""

    def __init__(self, **kwargs: object) -> None:
        """Start quiet with no handovers."""
        super().__init__(**kwargs)
        self.user_state = "listening"
        self.agent_state = "listening"
        self.current_speech = None
        self.handovers: list[PresaleAgent] = []

    @property
    def current_agent(self) -> object:
        """The agent running now."""
        return self.agent

    def update_agent(self, agent: PresaleAgent) -> None:
        """Swap the running agent; LiveKit's new agent has no on_enter, so nothing is said."""
        self.handovers.append(agent)
        self.agent = agent


def _fast(scenario: ScenarioConfig) -> ScenarioConfig:
    """A scenario whose quiet hold (endpointing max_delay + 0.5 s) is as short as allowed."""
    endpointing = scenario.turn_handling.endpointing.model_copy(
        update={"min_delay": 0.0, "max_delay": 0.01}
    )
    turn_handling = scenario.turn_handling.model_copy(update={"endpointing": endpointing})
    return scenario.model_copy(update={"turn_handling": turn_handling})


def _call_with_handovers(
    tmp_path: Path, handovers: int
) -> tuple[RotatingSession, dict[str, object]]:
    """Run a call that rotates every 0.12 s and hangs up after the given number of handovers."""
    room = FakeRoom("rotation-room")
    participant = SimpleNamespace(identity="caller-1")
    sessions: list[RotatingSession] = []

    class FakeJob:
        """One room with one caller."""

        def __init__(self) -> None:
            """Use the test's room."""
            self.room = room

        async def wait_for_participant(self) -> SimpleNamespace:
            """Return the caller at once."""
            return participant

    def session_factory(**kwargs: object) -> RotatingSession:
        """Create and keep the session; it stays connected after the greeting."""
        session = RotatingSession(**kwargs)
        session.disconnect_after_speech = False
        sessions.append(session)
        return session

    async def call() -> None:
        """Run the call until the handovers happened, then hang up."""
        task = asyncio.create_task(
            run_call(
                FakeJob(),
                _fast(SCENARIO),
                start_language="en",
                tts_factory=lambda *_args: object(),
                stt_factory=lambda *_args: object(),
                llm_factory=lambda *_args: FakeLLM(),
                noise_filter_factory=lambda *_args: None,
                session_factory=session_factory,
                record_dir=tmp_path / "logs",
                stt_rotate_minutes=0.002,
            )
        )
        await _until(lambda: sessions and len(sessions[0].handovers) >= handovers, seconds=8)
        room.emit("participant_disconnected", participant)
        await task

    asyncio.run(asyncio.wait_for(call(), timeout=15))
    record = json.loads((tmp_path / "logs" / "rotation-room.json").read_text(encoding="utf-8"))
    return sessions[0], record


def test_two_handovers_in_one_call_with_one_greeting(tmp_path: Path) -> None:
    """A whole call crosses two handovers: one greeting, streams 2 and 3, count saved."""
    session, record = _call_with_handovers(tmp_path, handovers=2)

    assert session.spoken == [SCENARIO.languages["en"].greeting]
    assert [agent.stt_stream_number for agent in session.handovers[:2]] == [2, 3]
    first_context = session.handovers[0].conversation_context
    assert all(agent.conversation_context is first_context for agent in session.handovers)
    assert record["stt_handovers"] == len(session.handovers) >= 2


def test_run_call_refuses_a_rotate_time_at_or_past_sarvams_limit(tmp_path: Path) -> None:
    """0 or 30 minutes would never rotate in time, so the call does not start."""

    class NoJob:
        """Never reached: the setting is checked first."""

        room = None

    for minutes in (0, 30):
        with pytest.raises(ValueError, match="STT_ROTATE_MINUTES"):
            asyncio.run(run_call(NoJob(), SCENARIO, stt_rotate_minutes=minutes))  # type: ignore[arg-type]


def test_the_setting_defaults_to_25_minutes_and_stays_below_30(monkeypatch) -> None:
    """STT_ROTATE_MINUTES is optional in .env; 30 or more is refused."""
    for key in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "SARVAM_API_KEY"):
        monkeypatch.setenv(key, "x")
    monkeypatch.delenv("STT_ROTATE_MINUTES", raising=False)

    assert Settings(_env_file=None).stt_rotate_minutes == 25
    monkeypatch.setenv("STT_ROTATE_MINUTES", "2")
    assert Settings(_env_file=None).stt_rotate_minutes == 2
    monkeypatch.setenv("STT_ROTATE_MINUTES", "30")
    with pytest.raises(ValueError):
        Settings(_env_file=None)


@pytest.mark.parametrize("scenario_name", ["presale", "sales", "marketing"])
def test_every_scenario_waits_three_minutes_for_a_quiet_moment(scenario_name: str) -> None:
    """The fallback to 'end of the next reply' starts after 3 minutes."""
    assert load_scenario(scenario_name).reliability.stt_rotation_quiet_wait_seconds == 180
