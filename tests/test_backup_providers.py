"""Offline tests for Phase 27: backup providers, timeouts, the hold phrase and the apology.

The fakes subclass LiveKit's own LLM and TTS classes, so LiveKit's real FallbackAdapter decides
when to retry and when to move to the backup. Calls run through run_call with the fake session
from test_livekit_manager, and nothing reaches a real service.
"""

import asyncio
import json
import logging
import wave
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    ModelSettings,
    llm,
    tts,
)
from livekit.agents.llm.chat_context import ChatMessage
from livekit.agents.stt import STTError
from livekit.agents.tts import TTSError
from livekit.agents.utils.aio.websocket import WebSocketCloseError
from livekit.agents.voice.events import ErrorEvent
from livekit.plugins import openai, sarvam

from config.scenario import ScenarioConfig, load_scenario
from src import llm_processor
from src.conversation_manager import ConversationContext
from src.fallback import (
    PROJECT_ROOT,
    FallbackLLM,
    FallbackVoice,
    ServiceFailureHandler,
    build_backup_llm,
    build_fallback_llm,
    build_fallback_stt,
    build_fallback_tts,
    build_session_connect_options,
    is_key_credit_or_rate_error,
    load_apology_frames,
)
from src.livekit_manager import run_call
from tests.test_livekit_manager import FakeRoom, FakeSession

SCENARIO = load_scenario("presale")
APOLOGY = SCENARIO.reliability.apology


def _with_reliability(scenario: ScenarioConfig, **changes: object) -> ScenarioConfig:
    """Return a copy of the scenario with some reliability values changed."""
    reliability = scenario.reliability.model_copy(update=changes)
    return scenario.model_copy(update={"reliability": reliability})


def _with_llm_timeout(scenario: ScenarioConfig, seconds: float) -> ScenarioConfig:
    """Return a copy of the scenario whose LLM timeout is seconds."""
    timeouts = scenario.reliability.timeouts.model_copy(update={"llm": seconds})
    return _with_reliability(scenario, timeouts=timeouts)


@pytest.fixture
def app_log() -> Iterator[list[logging.LogRecord]]:
    """Collect records from the app logger, which does not propagate to pytest's caplog."""
    records: list[logging.LogRecord] = []

    class ListHandler(logging.Handler):
        """Keep every record."""

        def emit(self, record: logging.LogRecord) -> None:
            """Store the record."""
            records.append(record)

    handler = ListHandler(level=logging.DEBUG)
    logger = logging.getLogger("callsathi")
    logger.addHandler(handler)
    try:
        yield records
    finally:
        logger.removeHandler(handler)


# --- Fakes built on LiveKit's own classes -----------------------------------------------------


class ScriptedLLMStream(llm.LLMStream):
    """LLM stream that waits, then fails or sends the model's reply in one chunk."""

    async def _run(self) -> None:
        """Play the owning ScriptedLLM's current script."""
        model: ScriptedLLM = self._llm  # type: ignore[assignment]
        model.calls += 1
        if model.on_request is not None:
            model.on_request(model.name)
        if model.delay:
            await asyncio.sleep(model.delay)
        if model.failing:
            raise APIConnectionError(f"{model.name} is down")
        self._event_ch.send_nowait(
            llm.ChatChunk(
                id=f"{model.name}-{model.calls}",
                delta=llm.ChoiceDelta(role="assistant", content=model.reply),
            )
        )


class ScriptedLLM(llm.LLM):
    """A fake model that can be switched between working, failing and slow mid-call."""

    def __init__(self, name: str, reply: str, *, failing: bool = False, delay: float = 0) -> None:
        """Create the model with its reply and starting behaviour."""
        super().__init__()
        self.name = name
        self.reply = reply
        self.failing = failing
        self.delay = delay
        self.calls = 0
        self.on_request: Callable[[str], None] | None = None

    @property
    def model(self) -> str:
        """A model name unique to this fake."""
        return f"fake-{self.name}"

    @property
    def provider(self) -> str:
        """The fake's provider name."""
        return self.name

    def chat(
        self,
        *,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        **kwargs: object,
    ) -> ScriptedLLMStream:
        """Start one scripted response."""
        del kwargs
        return ScriptedLLMStream(
            self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options
        )


class FailingChunkedStream(tts.ChunkedStream):
    """Synthesis that always fails, as a voice service that is down."""

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        """Fail before any audio."""
        del output_emitter
        raise APIConnectionError("voice service is down")


class FailingVoice(tts.TTS):
    """A voice whose every request fails."""

    def __init__(self) -> None:
        """Create a mono 24 kHz non-streaming voice."""
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False), sample_rate=24000, num_channels=1
        )

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FailingChunkedStream:
        """Return a synthesis that fails."""
        return FailingChunkedStream(tts=self, input_text=text, conn_options=conn_options)


class RecordingVoice(tts.TTS):
    """A voice that only records its language and speaker changes."""

    def __init__(self, language_code: str, speaker: str) -> None:
        """Start with the given language and speaker."""
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False), sample_rate=24000, num_channels=1
        )
        self.target_language_code = language_code
        self.speaker = speaker

    def update_options(self, *, target_language_code: str, speaker: str, pace: float) -> None:
        """Record the new language code and speaker together."""
        self.pace = pace  # apply_language must pass the language's pace too
        self.target_language_code = target_language_code
        self.speaker = speaker

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ):
        """Never called in these tests."""
        raise NotImplementedError


async def _reply_text(model: llm.LLM) -> str:
    """Ask the model for one reply and join its text."""
    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="Hello")
    parts: list[str] = []
    async with model.chat(chat_ctx=chat_ctx, conn_options=APIConnectOptions(max_retry=0)) as stream:
        async for chunk in stream:
            if chunk.delta and chunk.delta.content:
                parts.append(chunk.delta.content)
    return "".join(parts)


def _llm_pair(
    *,
    sarvam_failing: bool = False,
    gemini_failing: bool = False,
    scenario: ScenarioConfig = SCENARIO,
) -> tuple[FallbackLLM, ScriptedLLM, ScriptedLLM]:
    """Build the real wrapper around a fake Sarvam and a fake Gemini."""
    primary = ScriptedLLM("sarvam", "Sarvam reply.", failing=sarvam_failing)
    backup = ScriptedLLM("gemini", "Gemini reply.", failing=gemini_failing)
    return build_fallback_llm(scenario, primary=primary, backup=backup), primary, backup


# --- A call through run_call with the fake session --------------------------------------------


class SpeakingSession(FakeSession):
    """FakeSession that also keeps the options of each say() call."""

    def __init__(self, **kwargs: object) -> None:
        """Create the fake session with no say() options yet."""
        super().__init__(**kwargs)
        self.say_options: list[dict[str, object]] = []

    def say(self, text: str, **kwargs: object) -> object:
        """Record the options, then speak as the base fake does."""
        self.say_options.append(kwargs)
        return super().say(text)


def _run(
    tmp_path: Path,
    during_call: Callable[[SpeakingSession], Awaitable[None]],
    scenario: ScenarioConfig = SCENARIO,
    **factories: object,
) -> tuple[ConversationContext, SpeakingSession, dict[str, object]]:
    """Run one call: greeting, then the test's step, which must end the call. Return the record."""
    room = FakeRoom("backup-room")
    participant = SimpleNamespace(identity="caller-1")
    sessions: list[SpeakingSession] = []

    class FakeJob:
        """One room with one caller."""

        def __init__(self) -> None:
            """Use the test's room."""
            self.room = room

        async def wait_for_participant(self) -> SimpleNamespace:
            """Return the caller at once."""
            return participant

    def session_factory(**kwargs: object) -> SpeakingSession:
        """Create and keep the fake session; it stays connected after speaking."""
        session = SpeakingSession(**kwargs)
        session.disconnect_after_speech = False
        sessions.append(session)
        return session

    services: dict[str, object] = {
        "tts_factory": lambda *_args: object(),
        "stt_factory": lambda *_args: object(),
        "llm_factory": lambda *_args: object(),
    }
    services.update(factories)

    async def call() -> ConversationContext:
        """Start the call, run the step after the greeting, then wait for the call to end."""
        task = asyncio.create_task(
            run_call(
                FakeJob(),
                scenario,
                session_factory=session_factory,
                record_dir=tmp_path / "logs",
                noise_filter_factory=lambda *_args: None,
                **services,  # type: ignore[arg-type]
            )
        )
        while not sessions or not sessions[0].playout_completed.is_set():
            if task.done():
                return await task
            await asyncio.sleep(0)
        await during_call(sessions[0])
        return await task

    context = asyncio.run(asyncio.wait_for(call(), timeout=10))
    record = json.loads((tmp_path / "logs" / "backup-room.json").read_text(encoding="utf-8"))
    return context, sessions[0], record


def _agent(session: SpeakingSession) -> llm_processor.PresaleAgent:
    """Return the agent run_call started."""
    agent = session.agent
    assert isinstance(agent, llm_processor.PresaleAgent)
    return agent


def _exchange(session: SpeakingSession, caller: str, reply: str, *, llm_ttft: float | None) -> None:
    """Add one caller turn and one bot reply, as the STT node and LiveKit would."""
    context = _agent(session).conversation_context
    context.add_user_turn(caller, context.current_language)
    session.emit(
        "conversation_item_added",
        SimpleNamespace(item=ChatMessage(role="user", content=[caller])),
    )
    metrics = {"llm_node_ttft": llm_ttft} if llm_ttft is not None else {}
    session.emit(
        "conversation_item_added",
        SimpleNamespace(item=ChatMessage(role="assistant", content=[reply], metrics=metrics)),
    )


def _error_event(kind: str, cause: Exception, label: str = "fake") -> ErrorEvent:
    """Build the session's error event for an unrecoverable LLM, STT or TTS failure."""
    error_class = {"llm": llm.LLMError, "stt": STTError, "tts": TTSError}[kind]
    error = error_class(timestamp=0.0, label=label, error=cause, recoverable=False)
    return ErrorEvent(error=error, source=object())


async def _wait_for_apology(session: SpeakingSession) -> None:
    """Let the failure handler's task play the apology and end the call."""
    for _ in range(100):
        if any(text in APOLOGY.model_dump().values() for text in session.spoken):
            break
        await asyncio.sleep(0)
    await asyncio.sleep(0)


def _assert_apologised_and_ended(
    session: SpeakingSession,
    record: dict[str, object],
    reason: str,
    language: str = "en",
) -> None:
    """The recorded apology played once, in the call's language, and the record was saved."""
    apology_text = APOLOGY.model_dump()[language]
    assert session.spoken.count(apology_text) == 1
    options = session.say_options[session.spoken.index(apology_text)]
    assert "audio" in options, "the recorded file plays, not the voice service"
    assert options["allow_interruptions"] is False
    assert record["ended_reason"] == reason
    assert record["conversation_history"][-1]["content"] == apology_text
    assert record["conversation_history"][-1]["providers"] == {"llm": None, "tts": "apology_audio"}


# --- Timeouts and wrappers --------------------------------------------------------------------


def test_session_connect_options_use_the_yaml_timeouts_and_never_rerun_the_wrappers() -> None:
    """5 s for speech in and out, 8 s for the LLM, 3 errors; the session itself does not retry."""
    options = build_session_connect_options(SCENARIO)

    assert (options.stt_conn_options.timeout, options.tts_conn_options.timeout) == (5, 5)
    assert options.llm_conn_options.timeout == 8
    assert options.max_unrecoverable_errors == 3
    assert {
        options.stt_conn_options.max_retry,
        options.llm_conn_options.max_retry,
        options.tts_conn_options.max_retry,
    } == {0}


def test_run_call_passes_the_connect_options_to_the_session(tmp_path: Path) -> None:
    """The AgentSession is built with the YAML connect options."""

    async def hang_up(session: SpeakingSession) -> None:
        """Leave at once."""
        session.room.emit("participant_disconnected", SimpleNamespace(identity="caller-1"))

    _, session, record = _run(tmp_path, hang_up)

    options = session.kwargs["conn_options"]
    assert options == build_session_connect_options(SCENARIO)
    assert record["ended_reason"] == "caller_left"


def test_the_llm_wrapper_uses_the_yaml_llm_timeout_not_its_own_default() -> None:
    """A Sarvam reply that hangs past the YAML timeout goes to Gemini; the default would be 5 s."""

    async def scenario() -> tuple[str, str, float]:
        """Hang Sarvam for 30 s with a 0.2 s timeout and time the reply."""
        wrapper, primary, _ = _llm_pair(scenario=_with_llm_timeout(SCENARIO, 0.2))
        primary.delay = 30
        loop = asyncio.get_running_loop()
        started = loop.time()
        text = await _reply_text(wrapper)
        return text, wrapper.served_provider(), loop.time() - started

    text, provider, seconds = asyncio.run(scenario())

    assert (text, provider) == ("Gemini reply.", "gemini")
    assert seconds < 2  # two 0.2 s Sarvam attempts and a short pause between them


def test_the_stt_wrapper_uses_the_yaml_stt_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """LiveKit's STT wrapper defaults to 10 s; the YAML 5 s is given to it."""
    monkeypatch.setenv("SARVAM_API_KEY", "test-key-not-real")
    wrapper = build_fallback_stt(SCENARIO)

    assert wrapper._attempt_timeout == SCENARIO.reliability.timeouts.stt == 5
    assert [type(engine) for engine in wrapper.engines] == [sarvam.STTRealtime]


def test_the_voice_wrapper_holds_the_sarvam_voice_for_the_call_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No backup voice was chosen: the wrapper holds the Sarvam voice alone."""
    monkeypatch.setenv("SARVAM_API_KEY", "test-key-not-real")
    wrapper = build_fallback_tts("hi", SCENARIO)

    assert [type(voice) for voice in wrapper.voices] == [sarvam.TTS]
    assert wrapper.served_provider() == "sarvam"


def test_the_backup_llm_is_gemini_flash_lite_through_its_openai_endpoint() -> None:
    """Gemini is reached with the OpenAI plugin, the YAML model and the call's limits."""
    backup = build_backup_llm(SCENARIO, "test-key-not-real")

    assert isinstance(backup, openai.LLM)
    assert backup.model == SCENARIO.reliability.backup_llm_model == "gemini-flash-lite-latest"
    assert backup.provider == "generativelanguage.googleapis.com"


def test_without_a_backup_key_sarvam_is_wrapped_alone_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, app_log: list[logging.LogRecord]
) -> None:
    """No BACKUP_LLM_API_KEY: the call still starts, with Sarvam as the only LLM."""
    monkeypatch.delenv("BACKUP_LLM_API_KEY", raising=False)
    primary = ScriptedLLM("sarvam", "Sarvam reply.")

    wrapper = build_fallback_llm(SCENARIO, primary=primary)

    assert wrapper.models == [primary]
    assert any("backup_llm_unavailable" in record.getMessage() for record in app_log)


# --- The LLM failing --------------------------------------------------------------------------


def test_llm_failing_at_the_start_retries_once_then_gemini_answers() -> None:
    """Sarvam down from the first turn: it is tried twice, then Gemini gives the reply.

    LiveKit also starts a background probe of Sarvam after it fails, to notice when it is back;
    that probe can add Sarvam calls after Gemini's, so only the order up to Gemini is checked.
    """
    order: list[str] = []

    async def scenario() -> tuple[str, str]:
        """Ask once with Sarvam down, logging every request in order."""
        wrapper, primary, backup = _llm_pair(sarvam_failing=True)
        for model in (primary, backup):
            model.on_request = order.append
        text = await _reply_text(wrapper)
        return text, wrapper.served_provider()

    text, provider = asyncio.run(scenario())

    assert (text, provider) == ("Gemini reply.", "gemini")
    assert order[: order.index("gemini")] == ["sarvam", "sarvam"]


def test_llm_failing_mid_call_moves_to_gemini_for_the_next_reply() -> None:
    """Sarvam answers turn 1, fails on turn 2, and Gemini answers turn 2."""

    async def scenario() -> list[tuple[str, str]]:
        """Ask twice, breaking Sarvam in between."""
        wrapper, primary, _ = _llm_pair()
        replies = [(await _reply_text(wrapper), wrapper.served_provider())]
        primary.failing = True
        replies.append((await _reply_text(wrapper), wrapper.served_provider()))
        return replies

    assert asyncio.run(scenario()) == [("Sarvam reply.", "sarvam"), ("Gemini reply.", "gemini")]


def test_both_llms_failing_raise_and_report_one_unrecoverable_error() -> None:
    """With Sarvam and Gemini down, the wrapper reports an error the session cannot recover."""

    async def scenario() -> list[llm.LLMError]:
        """Ask once with both down and keep the wrapper's error events."""
        wrapper, _, _ = _llm_pair(sarvam_failing=True, gemini_failing=True)
        errors: list[llm.LLMError] = []
        wrapper.on("error", errors.append)
        with pytest.raises(APIConnectionError, match="all LLMs failed"):
            await _reply_text(wrapper)
        return errors

    errors = asyncio.run(scenario())

    assert [error.recoverable for error in errors] == [False]


@pytest.mark.parametrize("moment", ["start", "mid_call"])
def test_both_llms_failing_play_the_apology_and_end_the_call(tmp_path: Path, moment: str) -> None:
    """The session's unrecoverable LLM error, at the start or mid-call, ends the call politely."""

    async def step(session: SpeakingSession) -> None:
        """Optionally talk first, then fail the LLM."""
        if moment == "mid_call":
            _exchange(session, "What does CallSathi do?", "It answers calls.", llm_ttft=0.2)
        session.emit("error", _error_event("llm", APIConnectionError("all LLMs failed")))
        await _wait_for_apology(session)

    _, session, record = _run(tmp_path, step)

    _assert_apologised_and_ended(session, record, "llm_unavailable")


# --- The voice failing ------------------------------------------------------------------------


def test_the_real_voice_wrapper_reports_an_unrecoverable_error_when_its_voice_fails() -> None:
    """With no backup voice, one failed synthesis is an error the session cannot recover."""

    async def scenario() -> list[TTSError]:
        """Synthesize once through the wrapper and keep its error events."""
        wrapper = FallbackVoice([("sarvam", FailingVoice())], max_retry_per_tts=1)
        errors: list[TTSError] = []
        wrapper.on("error", errors.append)
        with pytest.raises(APIConnectionError):
            async with wrapper.synthesize(
                "Hello", conn_options=APIConnectOptions(max_retry=0)
            ) as s:
                await s.collect()
        return errors

    errors = asyncio.run(scenario())

    assert errors and errors[-1].recoverable is False


@pytest.mark.parametrize("moment", ["start", "mid_call"])
@pytest.mark.parametrize("language", ["en", "hi"])
def test_voice_failing_plays_the_recorded_apology_and_ends_the_call(
    tmp_path: Path, moment: str, language: str
) -> None:
    """The voice is down, so the recorded file plays in the call's language, then the call ends."""

    async def step(session: SpeakingSession) -> None:
        """Optionally talk first, switch language if asked, then fail the voice."""
        if moment == "mid_call":
            _exchange(session, "Tell me more.", "Happy to.", llm_ttft=0.2)
        _agent(session).conversation_context.current_language = language
        session.emit("error", _error_event("tts", APIConnectionError("all TTSs failed")))
        await _wait_for_apology(session)

    _, session, record = _run(tmp_path, step)

    _assert_apologised_and_ended(session, record, "tts_unavailable", language)


# --- Speech to text failing -------------------------------------------------------------------


@pytest.mark.parametrize("moment", ["start", "mid_call"])
def test_stt_failing_plays_the_apology_and_ends_the_call(tmp_path: Path, moment: str) -> None:
    """With no backup recognizer, a failed transcriber ends the call with the apology."""

    async def step(session: SpeakingSession) -> None:
        """Optionally talk first, then fail speech to text."""
        if moment == "mid_call":
            _exchange(session, "How much does it cost?", "Let me explain.", llm_ttft=0.2)
        session.emit("error", _error_event("stt", APIConnectionError("all STTs failed")))
        await _wait_for_apology(session)

    _, session, record = _run(tmp_path, step)

    _assert_apologised_and_ended(session, record, "stt_unavailable")


def test_a_recoverable_error_changes_nothing(tmp_path: Path) -> None:
    """A retry inside a wrapper (recoverable) is not a failure: no apology, the call goes on."""

    async def step(session: SpeakingSession) -> None:
        """Report a recoverable error, then hang up."""
        error = TTSError(
            timestamp=0.0, label="sarvam", error=APIConnectionError(), recoverable=True
        )
        session.emit("error", ErrorEvent(error=error, source=object()))
        await asyncio.sleep(0)
        session.room.emit("participant_disconnected", SimpleNamespace(identity="caller-1"))

    _, session, record = _run(tmp_path, step)

    assert APOLOGY.en not in session.spoken
    assert record["ended_reason"] == "caller_left"


# --- Everything failing together --------------------------------------------------------------


def test_everything_failing_together_apologises_once_and_ends_once(
    tmp_path: Path, app_log: list[logging.LogRecord]
) -> None:
    """LLM, voice and STT fail in the same moment: one apology, one end, the first reason kept."""

    async def step(session: SpeakingSession) -> None:
        """Fail all three services back to back."""
        _exchange(session, "Hello?", "Hi there.", llm_ttft=0.2)
        session.emit("error", _error_event("llm", APIConnectionError("all LLMs failed")))
        session.emit("error", _error_event("tts", APIConnectionError("all TTSs failed")))
        session.emit("error", _error_event("stt", APIConnectionError("all STTs failed")))
        await _wait_for_apology(session)

    _, session, record = _run(tmp_path, step)

    _assert_apologised_and_ended(session, record, "llm_unavailable")
    failures = [r for r in app_log if r.getMessage().startswith("service_failed")]
    assert len(failures) == 3


def test_the_session_closing_itself_still_saves_the_record(tmp_path: Path) -> None:
    """If LiveKit closes the session after too many errors, the call ends and is saved."""

    async def step(session: SpeakingSession) -> None:
        """Close the session with reason error."""
        session.emit("close", SimpleNamespace(reason=SimpleNamespace(value="error")))
        await asyncio.sleep(0)

    _, _, record = _run(tmp_path, step)

    assert record["ended_reason"] == "service_failure"


# --- Sarvam close code 1003 -------------------------------------------------------------------


def _real_sarvam_services(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Factories for the real wrappers around real (unconnected) Sarvam STT and voice."""
    monkeypatch.setenv("SARVAM_API_KEY", "test-key-not-real")
    built: dict[str, object] = {}

    def stt_factory(scenario: ScenarioConfig) -> object:
        """Build and keep the real STT wrapper."""
        built["stt"] = build_fallback_stt(scenario)
        return built["stt"]

    def tts_factory(language: str, scenario: ScenarioConfig) -> object:
        """Build and keep the real voice wrapper."""
        built["tts"] = build_fallback_tts(language, scenario)
        return built["tts"]

    return {"stt_factory": stt_factory, "tts_factory": tts_factory, "_built": built}


@pytest.mark.parametrize(
    ("service", "cause"),
    [
        ("stt", WebSocketCloseError(1003, "quota exceeded")),
        ("tts", APIStatusError("closed", status_code=1003, body=None)),
    ],
)
def test_close_code_1003_inside_a_wrapper_is_critical_and_ends_the_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    app_log: list[logging.LogRecord],
    service: str,
    cause: Exception,
) -> None:
    """1003 from the Sarvam service inside a wrapper: critical log, apology, record, end.

    The wrapper does not pass the inner error on (the session would only see "all failed"
    later), so the handler listens on the Sarvam service itself.
    """
    factories = _real_sarvam_services(monkeypatch)
    built = factories.pop("_built")
    wrapper_errors: list[object] = []

    async def step(session: SpeakingSession) -> None:
        """Make the Sarvam service inside the wrapper report 1003 while it retries."""
        wrapper = built[service]
        wrapper.on("error", wrapper_errors.append)
        inner = (wrapper.engines if service == "stt" else wrapper.voices)[0]
        error_class = STTError if service == "stt" else TTSError
        inner.emit(
            "error", error_class(timestamp=0.0, label="sarvam", error=cause, recoverable=True)
        )
        await _wait_for_apology(session)

    _, session, record = _run(tmp_path, step, **factories)

    assert wrapper_errors == [], "LiveKit's wrapper does not forward the inner error"
    _assert_apologised_and_ended(session, record, "sarvam_key_credit_or_rate_limit")
    critical = [r for r in app_log if r.levelno == logging.CRITICAL]
    assert len(critical) == 1
    assert "close_code=1003" in critical[0].getMessage()


def test_close_code_1003_in_the_session_error_is_also_critical(
    tmp_path: Path, app_log: list[logging.LogRecord]
) -> None:
    """A 1003 that does reach the session error event is treated the same way."""

    async def step(session: SpeakingSession) -> None:
        """Report a 1003 voice failure through the session."""
        cause = APIStatusError("closed", status_code=1003, body=None)
        session.emit("error", _error_event("tts", cause))
        await _wait_for_apology(session)

    _, session, record = _run(tmp_path, step)

    _assert_apologised_and_ended(session, record, "sarvam_key_credit_or_rate_limit")
    assert [r.levelno for r in app_log].count(logging.CRITICAL) == 1


def test_other_inner_errors_are_left_to_the_wrapper(tmp_path: Path, monkeypatch) -> None:
    """A retryable inner error that is not 1003 does not end the call; the wrapper retries."""
    factories = _real_sarvam_services(monkeypatch)
    built = factories.pop("_built")

    async def step(session: SpeakingSession) -> None:
        """Report a plain connection error from the Sarvam voice, then hang up."""
        voice = built["tts"].voices[0]
        voice.emit(
            "error",
            TTSError(timestamp=0.0, label="sarvam", error=APIConnectionError(), recoverable=True),
        )
        await asyncio.sleep(0)
        session.room.emit("participant_disconnected", SimpleNamespace(identity="caller-1"))

    _, session, record = _run(tmp_path, step, **factories)

    assert APOLOGY.en not in session.spoken
    assert record["ended_reason"] == "caller_left"


def test_1003_is_recognised_in_both_sarvam_shapes_and_nothing_else() -> None:
    """STT closes with close_code 1003; the voice raises status_code 1003; 401 is not 1003."""
    assert is_key_credit_or_rate_error(WebSocketCloseError(1003, None))
    assert is_key_credit_or_rate_error(APIStatusError("x", status_code=1003, body=None))
    assert not is_key_credit_or_rate_error(WebSocketCloseError(1008, None))
    assert not is_key_credit_or_rate_error(APIStatusError("x", status_code=401, body=None))
    assert not is_key_credit_or_rate_error(None)


# --- Language switch reaches every voice ------------------------------------------------------


def test_the_wrapper_itself_cannot_change_language() -> None:
    """The trap: LiveKit's voice wrapper has no update_options at all in 1.9.3."""
    wrapper = FallbackVoice([("sarvam", RecordingVoice("en-IN", "simran_en_customer"))])

    assert not hasattr(tts.FallbackAdapter, "update_options")
    assert not hasattr(wrapper, "update_options")


@pytest.mark.parametrize("target", ["hi", "en"])
def test_apply_language_updates_every_voice_inside_the_wrapper(target: str) -> None:
    """After a switch, the primary voice and any later voice both use the new language."""
    start = "en" if target == "hi" else "hi"
    start_config = SCENARIO.languages[start]
    voices = [
        RecordingVoice(start_config.code, start_config.voice),
        RecordingVoice(start_config.code, start_config.voice),
    ]
    wrapper = FallbackVoice([("sarvam", voices[0]), ("spare", voices[1])])
    context = ConversationContext(conversation_id="switch", current_language=start)
    agent = llm_processor.PresaleAgent(context, SCENARIO, ScriptedLLM("sarvam", "ok"))
    activity = SimpleNamespace(session=SimpleNamespace(tts=wrapper))
    agent._get_activity_or_raise = lambda: activity  # type: ignore[method-assign]

    agent.apply_language(target)

    target_config = SCENARIO.languages[target]
    assert [(v.target_language_code, v.speaker) for v in voices] == [
        (target_config.code, target_config.voice)
    ] * 2
    assert context.current_language == target


# --- The hold phrase --------------------------------------------------------------------------


def _hold_agent(
    language: str, reply_delay: float, hold_after: float = 0.05
) -> tuple[llm_processor.PresaleAgent, ConversationContext]:
    """An agent with a slow fake LLM and a short hold time, ready for llm_node."""
    scenario = _with_reliability(SCENARIO, hold_after_seconds=hold_after)
    context = ConversationContext(conversation_id="hold", current_language=language)
    context.add_user_turn("Tell me about pricing.", language)
    model = ScriptedLLM("sarvam", "CallSathi answers your calls.", delay=reply_delay)
    agent = llm_processor.PresaleAgent(context, scenario, model)
    activity = SimpleNamespace(
        session=SimpleNamespace(
            conn_options=SimpleNamespace(llm_conn_options=APIConnectOptions(max_retry=0))
        )
    )
    agent._get_activity_or_raise = lambda: activity  # type: ignore[method-assign]
    return agent, context


async def _llm_node_text(agent: llm_processor.PresaleAgent) -> list[str]:
    """Run llm_node once and keep the text pieces that would go to the voice."""
    chat_ctx = agent.chat_ctx.copy()
    texts: list[str] = []
    async for item in agent.llm_node(chat_ctx, [], ModelSettings()):
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, llm.ChatChunk) and item.delta and item.delta.content:
            texts.append(item.delta.content)
    return texts


@pytest.mark.parametrize("language", ["en", "hi"])
def test_a_slow_reply_gets_the_hold_phrase_first_in_the_call_language(language: str) -> None:
    """No reply text after the hold time: the YAML hold phrase is said, then the reply."""
    agent, _ = _hold_agent(language, reply_delay=0.3)

    texts = asyncio.run(_llm_node_text(agent))

    hold = SCENARIO.reliability.hold_phrase.model_dump()[language]
    assert texts[0] == hold
    assert texts.count(hold) == 1
    assert "CallSathi answers your calls." in texts


def test_the_hold_phrase_is_said_once_per_caller_turn() -> None:
    """A second slow LLM step in the same turn stays quiet; the next caller turn may hold again."""
    agent, context = _hold_agent("en", reply_delay=0.3)
    hold = SCENARIO.reliability.hold_phrase.en

    async def turn_steps() -> list[list[str]]:
        """Two slow steps in turn 1, then one in turn 2."""
        first = await _llm_node_text(agent)
        second = await _llm_node_text(agent)
        context.add_user_turn("And the setup?", "en")
        third = await _llm_node_text(agent)
        return [first, second, third]

    first, second, third = asyncio.run(turn_steps())

    assert first[0] == hold
    assert hold not in second
    assert third[0] == hold


def test_a_fast_reply_gets_no_hold_phrase() -> None:
    """A reply that starts before the hold time is not delayed or prefixed."""
    agent, context = _hold_agent("en", reply_delay=0, hold_after=3)

    texts = asyncio.run(_llm_node_text(agent))

    assert texts == ["CallSathi answers your calls."]
    assert context.runtime_state().hold_phrase_turn is None


def test_the_presale_hold_time_is_three_seconds() -> None:
    """The phase asks for the hold phrase after 3 s."""
    assert SCENARIO.reliability.hold_after_seconds == 3


# --- Provider per turn ------------------------------------------------------------------------


def test_each_turn_saves_which_provider_served_it(tmp_path: Path) -> None:
    """Sarvam answers turn 1, Gemini turn 2; the greeting names no LLM. All saved per turn."""
    wrapper, primary, _ = _llm_pair()

    async def step(session: SpeakingSession) -> None:
        """Two exchanges, with Sarvam failing between them, then hang up."""
        await _reply_text(wrapper)
        _exchange(session, "What is CallSathi?", "Sarvam reply.", llm_ttft=0.2)
        primary.failing = True
        await _reply_text(wrapper)
        _exchange(session, "Does it speak Hindi?", "Gemini reply.", llm_ttft=0.3)
        await asyncio.sleep(0)
        session.room.emit("participant_disconnected", SimpleNamespace(identity="caller-1"))

    _, _, record = _run(tmp_path, step, llm_factory=lambda *_args: wrapper)

    providers = [
        (turn["role"], turn["content"], turn.get("providers"))
        for turn in record["conversation_history"]
    ]
    assert providers == [
        ("assistant", SCENARIO.languages["en"].greeting, {"llm": None, "tts": None}),
        ("user", "What is CallSathi?", {"stt": None}),
        ("assistant", "Sarvam reply.", {"llm": "sarvam", "tts": None}),
        ("user", "Does it speak Hindi?", {"stt": None}),
        ("assistant", "Gemini reply.", {"llm": "gemini", "tts": None}),
    ]
    lines = [
        json.loads(line)
        for line in (tmp_path / "logs" / "backup-room.jsonl").read_text("utf-8").splitlines()
    ]
    turn_lines = {line["history_index"]: line for line in lines if line["record_type"] == "turn"}
    assert turn_lines[4]["providers"] == {"llm": "gemini", "tts": None}


def test_the_real_wrappers_name_sarvam_for_speech(tmp_path: Path, monkeypatch) -> None:
    """With the real STT and voice wrappers, caller turns name Sarvam STT and replies its voice."""
    factories = _real_sarvam_services(monkeypatch)
    factories.pop("_built")

    async def step(session: SpeakingSession) -> None:
        """One exchange, then hang up."""
        _exchange(session, "Hello", "Hi.", llm_ttft=None)
        await asyncio.sleep(0)
        session.room.emit("participant_disconnected", SimpleNamespace(identity="caller-1"))

    _, _, record = _run(tmp_path, step, **factories)

    history = record["conversation_history"]
    assert history[1]["providers"] == {"stt": "sarvam"}
    assert history[2]["providers"] == {"llm": None, "tts": "sarvam"}


# --- The apology files ------------------------------------------------------------------------


@pytest.mark.parametrize("language", ["en", "hi"])
def test_the_apology_files_exist_and_load_as_audio(language: str) -> None:
    """Both files are 16-bit WAV that load into 20 ms frames of a few seconds of speech."""
    path = PROJECT_ROOT / SCENARIO.reliability.apology_audio.model_dump()[language]
    with wave.open(str(path), "rb") as wav:
        assert wav.getsampwidth() == 2
        assert wav.getnchannels() == 1

    frames = load_apology_frames(path)

    seconds = sum(frame.duration for frame in frames)
    assert 3 < seconds < 20
    assert all(frame.duration <= 0.02 + 1e-9 for frame in frames)


@pytest.mark.parametrize("scenario_name", ["presale", "sales", "marketing"])
def test_every_scenario_has_the_reliability_lines_and_files(scenario_name: str) -> None:
    """Hold phrase and apology in both languages, and apology files that exist."""
    reliability = load_scenario(scenario_name).reliability
    for language in ("en", "hi"):
        assert reliability.hold_phrase.model_dump()[language].strip()
        assert reliability.apology.model_dump()[language].strip()
        assert (PROJECT_ROOT / reliability.apology_audio.model_dump()[language]).is_file()


def test_a_missing_apology_file_falls_back_to_the_voice_service(
    tmp_path: Path, app_log: list[logging.LogRecord]
) -> None:
    """Without the files, the apology text goes through the voice; the error is logged."""

    async def scenario() -> tuple[list[str], list[dict[str, object]], list[str]]:
        """Fail the LLM with no apology files on disk."""
        session = SpeakingSession()
        session.speech = SimpleNamespace(wait_for_playout=_done)
        ended: list[str] = []
        context = ConversationContext(conversation_id="no-files")
        handler = ServiceFailureHandler(
            context, SCENARIO, session, ended.append, logging.getLogger("callsathi"), tmp_path
        )
        handler.on_session_error(_error_event("llm", APIConnectionError()))
        await context.runtime_state().service_failure_task
        return session.spoken, session.say_options, ended

    spoken, options, ended = asyncio.run(scenario())

    assert spoken == [APOLOGY.en]
    assert "audio" not in options[0]
    assert ended == ["llm_unavailable"]
    assert any("apology_audio_unavailable" in r.getMessage() for r in app_log)


async def _done() -> None:
    """A playout that finishes at once."""


# --- Booking tool failure ---------------------------------------------------------------------


def _booking_agent(tmp_path: Path) -> llm_processor.PresaleAgent:
    """An agent whose booking database is a temporary path."""
    context = ConversationContext(conversation_id="booking")
    return llm_processor.PresaleAgent(
        context, SCENARIO, ScriptedLLM("sarvam", "ok"), booking_db_path=tmp_path / "b.sqlite3"
    )


def _expected_booking_apology() -> str:
    """The YAML database_error line with the configured sales contact."""
    booking = SCENARIO.booking
    assert booking is not None
    return booking.prompts.database_error.en.format(sales_contact=booking.sales_contact.name)


def test_an_unexpected_check_slots_failure_apologises_with_the_sales_contact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any error from the calendar lookup gives the YAML apology and the sales contact."""

    def broken(*_args: object, **_kwargs: object) -> object:
        """Fail in a way the booking code does not expect."""
        raise RuntimeError("calendar is broken")

    monkeypatch.setattr(llm_processor, "get_available_slots", broken)
    agent = _booking_agent(tmp_path)

    assert asyncio.run(agent.check_slots("2026-12-21")) == _expected_booking_apology()


def test_an_unexpected_book_meeting_failure_apologises_with_the_sales_contact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any error while saving the booking gives the same apology and forgets the slot choice."""

    def broken(*_args: object, **_kwargs: object) -> object:
        """Fail in a way the booking code does not expect."""
        raise RuntimeError("database driver crashed")

    monkeypatch.setattr(llm_processor, "create_booking", broken)
    agent = _booking_agent(tmp_path)
    runtime = agent.conversation_context.runtime_state()
    runtime.confirmed_booking_slot_id = 7
    runtime.offered_booking_slots = [{"slot_id": 7}]

    assert asyncio.run(agent.book_meeting(7)) == _expected_booking_apology()
    assert runtime.confirmed_booking_slot_id is None
