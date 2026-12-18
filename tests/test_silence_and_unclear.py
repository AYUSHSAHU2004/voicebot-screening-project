"""Silence and unclear-speech handling, on a fake clock. No test waits in real time."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from livekit.agents import StopResponse
from livekit.agents.llm.chat_context import ChatMessage

from config.scenario import load_scenario
from src.conversation_manager import ConversationContext
from src.livekit_manager import run_call
from src.llm_processor import PresaleAgent
from src.silence_handler import SilenceHandler
from src.stt_engine import is_unclear_transcript

SCENARIO = load_scenario("presale")
LINES = SCENARIO.caller_handling
TIMEOUT = SCENARIO.limits.silence_timeout_seconds


class FakeClock:
    """Time that only moves when a test says so."""

    def __init__(self) -> None:
        """Start the clock at zero."""
        self.now = 0.0


class FakeSpeech:
    """A spoken line whose playout finishes instantly in fake time."""

    def __init__(self, session: "FakeAwaySession", text: str) -> None:
        """Remember the session and the line."""
        self.session = session
        self.text = text
        self.waited = False

    async def wait_for_playout(self) -> None:
        """Finish the line: the bot is listening again, as LiveKit reports after playout."""
        self.waited = True
        self.session.emit(
            "conversation_item_added",
            SimpleNamespace(item=ChatMessage(role="assistant", content=[self.text])),
        )
        self.session.set_agent_state("listening")
        self.session.playout_done.set()


class FakeAwaySession:
    """A fake AgentSession whose away timer follows LiveKit 1.9.3 on a fake clock.

    As in AgentSession._set_user_away_timer and _update_*_state: the timer runs only while
    both the caller and the bot are "listening", fires "away" once, and is restarted by
    reset_away_timer(), which moves an away caller back to "listening".
    """

    def __init__(self, clock: FakeClock, **kwargs: object) -> None:
        """Create a session listening on both sides, with the timer armed."""
        self.clock = clock
        self.kwargs = kwargs
        self.timeout = float(kwargs.get("user_away_timeout", TIMEOUT))  # type: ignore[arg-type]
        self.agent_state = "listening"
        self.user_state = "listening"
        self.spoken: list[str] = []
        self.interruptible: list[bool] = []
        self.listeners: dict[str, object] = {}
        self.reset_calls = 0
        self.deadline: float | None = None
        self.playout_done = asyncio.Event()
        self.closed = False
        self._arm()

    def _arm(self) -> None:
        """Run the timer only while both sides are listening, as LiveKit does."""
        both_listening = self.agent_state == "listening" and self.user_state == "listening"
        self.deadline = self.clock.now + self.timeout if both_listening else None

    def advance(self, seconds: float) -> None:
        """Move fake time forward and fire "away" if the timer has run out."""
        self.clock.now += seconds
        if self.deadline is not None and self.clock.now >= self.deadline:
            self.deadline = None
            self.set_user_state("away")

    def set_user_state(self, state: str) -> None:
        """Change the caller's state and emit user_state_changed."""
        old_state, self.user_state = self.user_state, state
        self._arm()
        self.emit("user_state_changed", SimpleNamespace(old_state=old_state, new_state=state))

    def set_agent_state(self, state: str) -> None:
        """Change the bot's state."""
        self.agent_state = state
        self._arm()

    def caller_says(self, text: str) -> None:
        """Simulate the caller speaking one sentence."""
        self.set_user_state("speaking")
        self.emit("user_input_transcribed", SimpleNamespace(transcript=text, is_final=True))
        self.set_user_state("listening")

    def reset_away_timer(self) -> None:
        """Copy AgentSession.reset_away_timer: away -> listening, or restart the timer."""
        self.reset_calls += 1
        if self.user_state == "away":
            self.set_user_state("listening")
        elif self.user_state == "listening" and self.agent_state == "listening":
            self._arm()

    def say(self, text: str, *, allow_interruptions: bool = True) -> FakeSpeech:
        """Record a spoken line; the bot is speaking until playout ends."""
        self.spoken.append(text)
        self.interruptible.append(allow_interruptions)
        self.set_agent_state("speaking")
        return FakeSpeech(self, text)

    def on(self, event: str, callback: object) -> None:
        """Subscribe to an event."""
        self.listeners[event] = callback

    def off(self, event: str, callback: object) -> None:
        """Unsubscribe from an event."""
        del callback
        self.listeners.pop(event, None)

    def emit(self, event: str, value: object) -> None:
        """Call the subscriber for an event, if any."""
        if event in self.listeners:
            self.listeners[event](value)  # type: ignore[operator]

    async def start(self, **kwargs: object) -> None:
        """Accept the agent and room."""
        self.agent = kwargs["agent"]

    async def aclose(self) -> None:
        """Record cleanup."""
        self.closed = True


async def _settle() -> None:
    """Let queued tasks run. This yields to the event loop; it does not wait in real time."""
    for _ in range(20):
        await asyncio.sleep(0)


def _silence_setup(
    language: str = "en",
) -> tuple[ConversationContext, FakeAwaySession, list[str]]:
    """Build a call context, a fake session on a fake clock, and a wired SilenceHandler."""
    context = ConversationContext(conversation_id=f"silence-{language}", current_language=language)
    session = FakeAwaySession(FakeClock(), user_away_timeout=TIMEOUT)
    ended: list[str] = []
    handler = SilenceHandler(context, SCENARIO, session, ended.append)
    session.on("user_state_changed", handler.on_user_state_changed)
    session.on("user_input_transcribed", handler.on_user_input_transcribed)
    return context, session, ended


@pytest.mark.parametrize("language", ["en", "hi"])
def test_full_silence_sequence_two_prompts_then_goodbye(language: str) -> None:
    """Each silent period of the YAML timeout gives the next line; the third ends the call."""
    first, second = (line.model_dump()[language] for line in LINES.silence_prompts)
    goodbye = LINES.silence_goodbye.model_dump()[language]

    async def run() -> None:
        """Advance the fake clock through the whole sequence."""
        _, session, ended = _silence_setup(language)
        session.advance(TIMEOUT - 0.1)
        await _settle()
        assert session.spoken == []

        session.advance(0.1)
        await _settle()
        assert session.spoken == [first]

        session.advance(TIMEOUT)
        await _settle()
        assert session.spoken == [first, second]
        assert ended == []

        session.advance(TIMEOUT)
        await _settle()
        assert session.spoken == [first, second, goodbye]
        assert session.interruptible == [True, True, False]
        assert ended == ["silence"]

        session.advance(TIMEOUT * 3)
        await _settle()
        assert session.spoken == [first, second, goodbye]

    asyncio.run(run())


def test_speech_after_the_first_prompt_resets_the_count() -> None:
    """After the caller speaks, the next silence gets the first prompt again, not the second."""
    first, second = (line.en for line in LINES.silence_prompts)

    async def run() -> None:
        """Prompt once, let the caller speak, then go quiet twice more."""
        context, session, ended = _silence_setup()
        session.advance(TIMEOUT)
        await _settle()
        assert session.spoken == [first]

        session.caller_says("Sorry, I was checking something")
        assert context.runtime_state().silence_prompts_given == 0

        session.advance(TIMEOUT)
        await _settle()
        session.advance(TIMEOUT)
        await _settle()
        assert session.spoken == [first, first, second]
        assert ended == []

    asyncio.run(run())


@pytest.mark.parametrize("bot_state", ["speaking", "thinking"])
def test_no_prompt_while_the_bot_is_speaking_or_thinking(bot_state: str) -> None:
    """An away event that races with the bot starting work gives no prompt; the timer restarts."""

    async def run() -> None:
        """Mark the caller away while the bot is busy."""
        context, session, _ = _silence_setup()
        session.agent_state = bot_state
        session.set_user_state("away")
        await _settle()
        assert session.spoken == []
        assert session.reset_calls == 1
        assert session.user_state == "listening"
        assert context.runtime_state().silence_prompts_given == 0

        session.advance(TIMEOUT * 5)  # the fake timer, like LiveKit's, stays off while busy
        await _settle()
        assert session.spoken == []

    asyncio.run(run())


def test_silence_ends_run_call_and_saves_silence_as_the_ending(tmp_path: Path) -> None:
    """run_call passes the YAML timeout to LiveKit and saves ended_reason "silence"."""
    clock = FakeClock()
    sessions: list[FakeAwaySession] = []
    fake_room = SimpleNamespace(name="silent-room", on=lambda *args: None, off=lambda *args: None)

    class FakeJob:
        """One room with one caller."""

        room = fake_room

        async def wait_for_participant(self) -> SimpleNamespace:
            """Return the caller."""
            return SimpleNamespace(identity="caller-1")

    def session_factory(**kwargs: object) -> FakeAwaySession:
        """Create the fake session on the shared fake clock."""
        session = FakeAwaySession(clock, **kwargs)
        sessions.append(session)
        return session

    async def run() -> ConversationContext:
        """Start the call, let the greeting play, then stay silent for three timeouts."""
        call = asyncio.create_task(
            run_call(
                FakeJob(),
                SCENARIO,
                tts_factory=lambda language, selected: object(),
                stt_factory=lambda selected: object(),
                llm_factory=lambda selected: FakeLLM(),
                session_factory=session_factory,
                record_dir=tmp_path,
                start_language="en",
            )
        )
        while not sessions or not sessions[0].playout_done.is_set():
            if call.done():
                return await call  # run_call failed before the greeting: show its error
            await asyncio.sleep(0)
        for _ in range(3):
            sessions[0].advance(TIMEOUT)
            await _settle()
        return await call

    # wait_for only guards against a hang if something breaks; a passing run takes no real time.
    context = asyncio.run(asyncio.wait_for(run(), timeout=10))

    session = sessions[0]
    assert session.kwargs["user_away_timeout"] == TIMEOUT == 8
    assert session.spoken[0] == SCENARIO.languages["en"].greeting
    assert session.spoken[1:] == [
        LINES.silence_prompts[0].en,
        LINES.silence_prompts[1].en,
        LINES.silence_goodbye.en,
    ]
    assert session.closed
    assert context.conversation_history[-1]["content"] == LINES.silence_goodbye.en
    record = json.loads((tmp_path / "silent-room.json").read_text(encoding="utf-8"))
    assert record["ended_reason"] == "silence"


class FakeLLM:
    """LLM that is never called by these tests."""

    def chat(self, **kwargs: object) -> None:
        """Accept a chat call without a network request."""
        del kwargs


class TurnSession:
    """Fake session for one-turn tests: records fixed lines and turns that reach the LLM."""

    def __init__(self) -> None:
        """Start with nothing spoken."""
        self.spoken: list[str] = []
        self.llm_turns: list[str] = []

    def say(self, text: str, **kwargs: object) -> SimpleNamespace:
        """Record a fixed line; its playout is already finished."""
        del kwargs
        self.spoken.append(text)

        async def done() -> None:
            """Finish at once."""

        return SimpleNamespace(wait_for_playout=done)


class FakeTTS:
    """Record TTS option updates made by a language switch."""

    def __init__(self) -> None:
        """Start with no updates."""
        self.updates: list[dict[str, str]] = []

    def update_options(self, *, target_language_code: str, speaker: str, pace: float) -> None:
        """Record the language and voice, which must change together."""
        self.pace = pace  # apply_language must pass the language's pace too
        self.updates.append({"target_language_code": target_language_code, "speaker": speaker})


def _agent(
    language: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[PresaleAgent, ConversationContext, TurnSession, FakeTTS]:
    """Build an offline agent for one call, with a fake running activity for language switches."""
    context = ConversationContext(conversation_id=f"unclear-{language}", current_language=language)
    agent = PresaleAgent(context, SCENARIO, llm_model=FakeLLM())
    tts = FakeTTS()
    activity = SimpleNamespace(session=SimpleNamespace(tts=tts))
    monkeypatch.setattr(agent, "_get_activity_or_raise", lambda: activity)
    return agent, context, TurnSession(), tts


def _turn(agent: PresaleAgent, session: TurnSession, text: str, stt_language: str) -> bool:
    """Run one caller turn the way the live call does; return True if a fixed line answered it.

    stt_node stores the transcript and runs process_language_turn, then LiveKit calls
    on_user_turn_completed (handle_user_text). A turn that is not intercepted reaches the LLM.
    """
    agent.conversation_context.add_user_turn(text, agent.conversation_context.current_language)
    agent.process_language_turn(text, stt_language, 0.95)
    try:
        asyncio.run(agent.handle_user_text(text, session=session))
    except StopResponse:
        return True
    session.llm_turns.append(text)
    return False


def _history_scope(context: ConversationContext) -> list[object]:
    """Return the scope_result saved on each caller turn."""
    return [t.get("scope_result") for t in context.conversation_history if t["role"] == "user"]


def test_unclear_speech_once_asks_to_repeat(monkeypatch: pytest.MonkeyPatch) -> None:
    """One mumble gets the YAML repeat line, not an LLM reply, and is saved as unclear."""
    agent, context, session, _ = _agent("en", monkeypatch)

    assert _turn(agent, session, "hmm", "en-IN")

    assert session.spoken == [LINES.unclear_repeat.en]
    assert session.llm_turns == []
    assert context.runtime_state().unclear_turn_streak == 1
    assert _history_scope(context) == ["unclear"]


@pytest.mark.parametrize(
    ("language", "mumbles", "yes", "switched_to"),
    [
        ("en", ["hmm", "..."], "yes", "hi"),
        ("en", ["uh", "a"], "haan", "hi"),
        ("hi", ["अं", "हम्म"], "हाँ", "en"),
    ],
)
def test_unclear_speech_twice_offers_the_other_language(
    language: str,
    mumbles: list[str],
    yes: str,
    switched_to: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second unclear turn in a row offers the other language; "yes" switches to it."""
    agent, context, session, tts = _agent(language, monkeypatch)
    stt_language = f"{language}-IN"

    for mumble in mumbles:
        assert _turn(agent, session, mumble, stt_language)

    repeat = LINES.unclear_repeat.model_dump()[language]
    offer = LINES.other_language_offer.model_dump()[language]
    assert session.spoken == [repeat, offer]
    runtime = context.runtime_state()
    assert runtime.awaiting_language_preference
    assert runtime.offered_language == switched_to
    assert runtime.unclear_turn_streak == 0

    assert not _turn(agent, session, yes, stt_language)
    assert context.current_language == switched_to
    expected = SCENARIO.languages[switched_to]
    assert tts.updates == [{"target_language_code": expected.code, "speaker": expected.voice}]
    assert runtime.awaiting_language_preference is False
    assert session.llm_turns == [yes]


@pytest.mark.parametrize("answer", ["no", "nahi", "नहीं", "No thanks, English is fine"])
def test_declining_the_language_offer_keeps_the_language(
    answer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A no to the offer keeps the current language and the call goes on normally."""
    agent, context, session, _ = _agent("en", monkeypatch)
    _turn(agent, session, "hmm", "en-IN")
    _turn(agent, session, "umm", "en-IN")

    assert not _turn(agent, session, answer, "en-IN")

    assert context.current_language == "en"
    assert context.runtime_state().awaiting_language_preference is False


def test_a_clear_turn_between_mumbles_resets_the_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unclear, clear, unclear gives two repeat lines and no language offer."""
    agent, context, session, _ = _agent("en", monkeypatch)

    _turn(agent, session, "hmm", "en-IN")
    assert not _turn(agent, session, "We run a dental clinic", "en-IN")
    _turn(agent, session, "uh", "en-IN")

    assert session.spoken == [LINES.unclear_repeat.en, LINES.unclear_repeat.en]
    assert context.runtime_state().offered_language is None


def test_a_mumble_does_not_use_up_a_pending_language_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While the language question waits for an answer, a filler leaves it waiting."""
    agent, context, _, _ = _agent("en", monkeypatch)
    runtime = context.runtime_state()
    runtime.awaiting_language_preference = True

    decision = agent.process_language_turn("hmm", "en-IN", 0.95)

    assert decision.reason == "unclear_speech"
    assert runtime.awaiting_language_preference is True


@pytest.mark.parametrize(
    "real_answer", ["Ok", "haan", "yes", "no", "nahi", "हाँ", "नहीं", "जी", "5", "Hello?"]
)
def test_short_real_answers_are_not_unclear(real_answer: str) -> None:
    """Short answers are real speech, not mumbles."""
    assert not is_unclear_transcript(real_answer, LINES.filler_words)


@pytest.mark.parametrize(
    "unclear", ["", "   ", "...", "?", "a", "म", "hmm", "Hmmmm...", "um, uh", "अं", "उम्म हम्म"]
)
def test_empty_one_letter_and_filler_only_turns_are_unclear(unclear: str) -> None:
    """Empty, punctuation-only, one-letter and filler-only turns are unclear."""
    assert is_unclear_transcript(unclear, LINES.filler_words)


@pytest.mark.parametrize("scenario_name", ["presale", "sales", "marketing"])
def test_every_scenario_has_the_lines_in_both_languages(scenario_name: str) -> None:
    """All silence and unclear-speech lines exist in English and Hindi in every scenario."""
    lines = load_scenario(scenario_name).caller_handling
    for line in [*lines.silence_prompts, lines.silence_goodbye, lines.unclear_repeat,
                 lines.other_language_offer]:  # fmt: skip
        assert line.en.strip() and line.hi.strip()
    assert len(lines.silence_prompts) == 2


def test_errors_doc_quotes_the_yaml_lines() -> None:
    """docs/ERRORS.md quotes every presale silence and unclear line exactly as the YAML has it."""
    doc = (Path(__file__).resolve().parents[1] / "docs" / "ERRORS.md").read_text(encoding="utf-8")
    for line in [*LINES.silence_prompts, LINES.silence_goodbye, LINES.unclear_repeat,
                 LINES.other_language_offer]:  # fmt: skip
        assert line.en in doc
        assert line.hi in doc
