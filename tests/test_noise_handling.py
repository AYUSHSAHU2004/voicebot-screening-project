"""Offline tests for Phase 26: the noise filter, speech-start settings and false interruptions."""

import asyncio
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import livekit.plugins
import pytest
from livekit import rtc
from livekit.agents import room_io
from livekit.plugins import sarvam
from livekit.plugins.sarvam.stt_streaming import _build_realtime_ws_url

from config.scenario import ScenarioConfig, load_scenario
from src.call_records import build_turn_record, recover_jsonl
from src.conversation_manager import ConversationContext
from src.livekit_manager import run_call
from src.stt_engine import build_noise_filter, build_stt
from tests.test_livekit_manager import FakeRoom, FakeSession

SCENARIO = load_scenario("presale")


def _with_noise(scenario: ScenarioConfig, **changes: object) -> ScenarioConfig:
    """Return a copy of the scenario with some noise_handling values changed."""
    noise = scenario.noise_handling.model_copy(update=changes)
    return scenario.model_copy(update={"noise_handling": noise})


class StartRecordingSession(FakeSession):
    """FakeSession that also keeps the options passed to session.start."""

    def __init__(self, **kwargs: object) -> None:
        """Create the fake session with no start options yet."""
        super().__init__(**kwargs)
        self.start_kwargs: dict[str, object] = {}

    async def start(self, **kwargs: object) -> None:
        """Record every start option, then start as the base fake does."""
        self.start_kwargs = kwargs
        await super().start(**kwargs)


def _run(
    tmp_path: Path,
    scenario: ScenarioConfig = SCENARIO,
    *,
    stay_connected: bool = False,
    during_call: object = None,
    **factories: object,
) -> tuple[ConversationContext, StartRecordingSession, FakeRoom]:
    """Run one offline call; optionally act on the session after the greeting, then hang up."""
    room = FakeRoom("noise-room")
    participant = SimpleNamespace(identity="caller-1")
    sessions: list[StartRecordingSession] = []

    class FakeJob:
        """One room with one caller."""

        def __init__(self) -> None:
            """Use the test's room."""
            self.room = room

        async def wait_for_participant(self) -> SimpleNamespace:
            """Return the caller at once."""
            return participant

    def session_factory(**kwargs: object) -> StartRecordingSession:
        """Create and keep the fake session."""
        session = StartRecordingSession(**kwargs)
        session.disconnect_after_speech = not stay_connected
        sessions.append(session)
        return session

    async def call() -> ConversationContext:
        """Start the call, run the in-call step, then disconnect the caller if still there."""
        task = asyncio.create_task(
            run_call(
                FakeJob(),
                scenario,
                tts_factory=lambda *_args: object(),
                stt_factory=lambda *_args: object(),
                llm_factory=lambda *_args: object(),
                session_factory=session_factory,
                record_dir=tmp_path / "logs",
                **factories,  # type: ignore[arg-type]
            )
        )
        while not sessions or not sessions[0].playout_completed.is_set():
            if task.done():
                return await task  # run_call failed before the greeting: show its error
            await asyncio.sleep(0)
        if stay_connected:
            if callable(during_call):
                during_call(sessions[0])
            room.emit("participant_disconnected", participant)
        return await task

    # wait_for only guards against a hang if something breaks; a passing run takes no real time.
    context = asyncio.run(asyncio.wait_for(call(), timeout=10))
    return context, sessions[0], room


def _noise_cancellation(session: StartRecordingSession) -> object:
    """Return what run_call passed as the room's audio-input noise_cancellation."""
    options = session.start_kwargs["room_options"]
    assert isinstance(options, room_io.RoomOptions)
    assert isinstance(options.audio_input, room_io.AudioInputOptions)
    return options.audio_input.noise_cancellation


# --- The noise filter --------------------------------------------------------------------------


def test_the_filter_is_passed_as_noise_cancellation_in_the_room_audio_input(
    tmp_path: Path,
) -> None:
    """run_call hands the filter to session.start as RoomOptions.audio_input.noise_cancellation."""
    built: list[tuple[ScenarioConfig, logging.Logger]] = []
    sentinel = object()

    def noise_filter_factory(scenario: ScenarioConfig, logger: logging.Logger) -> object:
        """Record the call and return a stand-in filter."""
        built.append((scenario, logger))
        return sentinel

    _, session, _ = _run(tmp_path, noise_filter_factory=noise_filter_factory)

    assert _noise_cancellation(session) is sentinel
    assert [scenario for scenario, _ in built] == [SCENARIO]
    assert session.start_kwargs["room"] is not None


def test_the_real_filter_is_krisp_voice_isolation_at_the_yaml_level() -> None:
    """With the setting on, the filter is Krisp's FrameProcessor at the configured level."""
    noise_filter = build_noise_filter(_with_noise(SCENARIO, noise_suppression_level=60))
    try:
        assert isinstance(noise_filter, rtc.FrameProcessor)
        assert type(noise_filter).__name__ == "KrispVivaFilterFrameProcessor"
        assert noise_filter._inner.noise_suppression_level == 60  # type: ignore[attr-defined]
    finally:
        assert noise_filter is not None
        noise_filter.close()  # type: ignore[attr-defined]


def test_the_setting_turns_the_filter_off_without_loading_krisp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """noise_filter: false gives no filter, and Krisp is never touched."""
    from livekit.plugins import krisp

    def must_not_run(**kwargs: object) -> object:
        """Fail the test if Krisp is built."""
        raise AssertionError("Krisp must not load when the filter is off")

    monkeypatch.setattr(krisp, "voice_isolation", must_not_run)
    scenario = _with_noise(SCENARIO, noise_filter=False)

    assert build_noise_filter(scenario) is None
    context, session, _ = _run(tmp_path, scenario)
    assert _noise_cancellation(session) is None
    assert session.spoken == [scenario.languages["en"].greeting]
    assert context.conversation_history[0]["role"] == "assistant"


def _break_krisp_import(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make `from livekit.plugins import krisp` raise ImportError, as a missing package would."""
    monkeypatch.delattr(livekit.plugins, "krisp", raising=False)
    monkeypatch.setitem(sys.modules, "livekit.plugins.krisp", None)


def _break_krisp_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make Krisp fail while building, as a broken bundled backend does."""
    from livekit.plugins import krisp

    def broken(**kwargs: object) -> object:
        """Raise the error Krisp gives when its backend wheel is missing."""
        raise RuntimeError("krisp_audio_livekit_internal is missing")

    monkeypatch.setattr(krisp, "voice_isolation", broken)


@pytest.mark.parametrize("break_krisp", [_break_krisp_import, _break_krisp_backend])
def test_a_filter_that_cannot_load_logs_a_warning_and_returns_none(
    break_krisp: object, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A missing or broken Krisp gives no filter and one warning, never an exception."""
    break_krisp(monkeypatch)  # type: ignore[operator]
    logger = logging.getLogger("test.noise")

    with caplog.at_level(logging.WARNING, logger="test.noise"):
        assert build_noise_filter(SCENARIO, logger) is None

    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "noise_filter_unavailable" in warnings[0].getMessage()
    assert "continuing without noise filtering" in warnings[0].getMessage()


@pytest.mark.parametrize("break_krisp", [_break_krisp_import, _break_krisp_backend])
def test_a_filter_that_cannot_load_does_not_stop_the_call(
    break_krisp: object, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With Krisp broken, run_call (using the real build_noise_filter) still greets and saves."""
    break_krisp(monkeypatch)  # type: ignore[operator]

    context, session, _ = _run(tmp_path)

    assert _noise_cancellation(session) is None
    assert session.started
    assert session.spoken == [SCENARIO.languages["en"].greeting]
    assert session.closed
    record = json.loads((tmp_path / "logs" / "noise-room.json").read_text(encoding="utf-8"))
    assert record["ended_reason"] == "caller_left"
    assert context.conversation_history[0]["content"] == SCENARIO.languages["en"].greeting


# --- Speech-start settings for the transcriber ------------------------------------------------


@pytest.mark.parametrize("scenario_name", ["presale", "sales", "marketing"])
def test_the_yaml_speech_settings_reach_the_transcriber(
    scenario_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """build_stt passes the YAML VAD settings on to Sarvam's connection URL."""
    monkeypatch.setenv("SARVAM_API_KEY", "test-key-not-real")
    scenario = load_scenario(scenario_name)
    noise = scenario.noise_handling

    transcriber = build_stt(scenario)

    assert isinstance(transcriber, sarvam.STTRealtime)
    assert transcriber._opts.endpointing == "vad"  # the settings only apply with vad endpointing
    assert transcriber._opts.vad_sot_threshold == noise.vad_sot_threshold
    assert transcriber._opts.vad_min_speech_ms == noise.vad_min_speech_ms
    assert transcriber._opts.vad_min_silence_ms == noise.vad_min_silence_ms
    url = _build_realtime_ws_url(transcriber._opts.base_url, transcriber._opts)
    assert f"threshold={noise.vad_sot_threshold}" in url
    assert f"min_speech_duration_ms={noise.vad_min_speech_ms}" in url
    if noise.vad_min_silence_ms is None:
        assert "silence_duration_ms=" not in url
    else:
        assert f"silence_duration_ms={noise.vad_min_silence_ms}" in url


def test_changed_yaml_values_reach_the_transcriber(monkeypatch: pytest.MonkeyPatch) -> None:
    """Other values in the config give other values on the wire, so nothing is hard-coded."""
    monkeypatch.setenv("SARVAM_API_KEY", "test-key-not-real")

    transcriber = build_stt(
        _with_noise(
            SCENARIO,
            vad_sot_threshold=0.8,
            vad_min_speech_ms=400,
            vad_min_silence_ms=400,
        )
    )

    url = _build_realtime_ws_url(transcriber._opts.base_url, transcriber._opts)
    assert "threshold=0.8" in url
    assert "min_speech_duration_ms=400" in url
    assert "silence_duration_ms=400" in url


def test_null_speech_settings_leave_sarvams_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """A null value in the YAML sends nothing, so Sarvam uses its own defaults."""
    monkeypatch.setenv("SARVAM_API_KEY", "test-key-not-real")

    transcriber = build_stt(
        _with_noise(
            SCENARIO,
            vad_sot_threshold=None,
            vad_min_speech_ms=None,
            vad_min_silence_ms=None,
        )
    )

    url = _build_realtime_ws_url(transcriber._opts.base_url, transcriber._opts)
    assert "threshold=" not in url
    assert "min_speech_duration_ms=" not in url
    assert "silence_duration_ms=" not in url


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("vad_sot_threshold", 1.5),
        ("vad_sot_threshold", -0.1),
        ("vad_min_speech_ms", -1),
        ("vad_min_silence_ms", 399),
        ("noise_suppression_level", 101),
    ],
)
def test_out_of_range_noise_settings_are_rejected(field: str, value: object) -> None:
    """The config refuses values Sarvam or Krisp would reject, before any call starts."""
    data = SCENARIO.model_dump()
    data["noise_handling"][field] = value

    with pytest.raises(ValueError, match=field):
        ScenarioConfig.model_validate(data)


# --- False interruptions -----------------------------------------------------------------------


def test_false_interruptions_are_counted_and_saved(tmp_path: Path) -> None:
    """Each agent_false_interruption event adds one, and the final record keeps the total."""

    def two_false_interruptions(session: StartRecordingSession) -> None:
        """Fire the event twice, once resumed and once not."""
        session.emit("agent_false_interruption", SimpleNamespace(resumed=True))
        session.emit("agent_false_interruption", SimpleNamespace(resumed=False))

    context, session, _ = _run(tmp_path, stay_connected=True, during_call=two_false_interruptions)

    assert context.runtime_state().false_interruption_count == 2
    assert "agent_false_interruption" not in session.listeners  # unsubscribed at hang-up
    record = json.loads((tmp_path / "logs" / "noise-room.json").read_text(encoding="utf-8"))
    assert record["false_interruptions"] == 2
    assert "_runtime" not in record


def test_a_call_with_no_false_interruptions_saves_zero(tmp_path: Path) -> None:
    """A clean call saves 0, not a missing field."""
    _run(tmp_path)

    record = json.loads((tmp_path / "logs" / "noise-room.json").read_text(encoding="utf-8"))
    assert record["false_interruptions"] == 0


def test_the_count_survives_a_crash(tmp_path: Path) -> None:
    """Each turn line carries the count, so a call rebuilt after a crash keeps it."""
    context = ConversationContext(conversation_id="crashed-call")
    context.add_assistant_turn("Hello!", "en")
    context.runtime_state().false_interruption_count = 3
    jsonl = tmp_path / "crashed-call.jsonl"
    jsonl.write_text(json.dumps(build_turn_record(context, 0)) + "\n", encoding="utf-8")

    payload = recover_jsonl(jsonl)

    assert payload is not None
    assert payload["ended_reason"] == "recovered_after_crash"
    assert payload["false_interruptions"] == 3
