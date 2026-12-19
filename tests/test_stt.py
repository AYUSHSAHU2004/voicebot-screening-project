"""Offline speech normalization tests and on-demand Sarvam STT accuracy evaluation."""

import asyncio
import json
import logging
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import livekit.plugins
import numpy as np
import pytest
from livekit import rtc
from livekit.agents import StopResponse, room_io
from livekit.agents.llm.chat_context import ChatMessage
from livekit.plugins import sarvam
from livekit.plugins.sarvam.stt_streaming import _build_realtime_ws_url

from config.scenario import ScenarioConfig, load_scenario
from config.settings import SettingsError, load_settings
from scripts.prepare_public_stt_clips import fan_noise_variant
from src import stt_engine
from src.call_records import build_turn_record, recover_jsonl
from src.conversation_manager import ConversationContext
from src.livekit_manager import run_call
from src.llm_processor import PresaleAgent
from src.silence_handler import SilenceHandler
from src.stt_accuracy import (
    DEFAULT_THRESHOLDS,
    ClipResult,
    ClipSpec,
    build_accuracy_report,
    estimate_live_cost,
    load_clip_specs,
    load_saved_results,
    missing_or_invalid_recordings,
    normalize_transcript,
    transcribe_recordings,
    write_accuracy_report,
)
from src.stt_engine import build_noise_filter, build_stt, is_unclear_transcript
from tests.test_livekit_manager import FakeRoom, FakeSession


# Consolidated from tests/test_stt.py
def test_build_stt_uses_auto_language_and_sarvam_realtime_settings(monkeypatch) -> None:
    """Builds the fast recognizer with automatic language ID and the product keyterm."""
    captured: dict[str, object] = {}

    def fake_stt_realtime(**kwargs: object) -> object:
        """Capture Sarvam STT constructor options without creating a live client."""
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(stt_engine.sarvam, "STTRealtime", fake_stt_realtime)
    scenario = load_scenario("presale")

    stt_engine.build_stt(scenario, api_key="test-key")

    assert captured == {
        "model": "saaras:v4",
        "stream_type": "fast",
        "mode": "transcribe",
        "language": "auto",
        "keyterms": [scenario.product],
        "vad_sot_threshold": scenario.noise_handling.vad_sot_threshold,
        "vad_min_speech_ms": scenario.noise_handling.vad_min_speech_ms,
        "vad_min_silence_ms": scenario.noise_handling.vad_min_silence_ms,
        "api_key": "test-key",
    }


def test_normalizer_equates_punctuation_numbers_and_dates() -> None:
    """Case, punctuation, number words, and day-month order do not inflate WER."""
    reference = "CallSathi has 500 appointments on April 12."
    hypothesis = "कॉलसाथी has five hundred appointments on १२ अप्रैल!"

    assert normalize_transcript(reference) == normalize_transcript(hypothesis)


def test_normalizer_maps_english_words_written_in_devanagari() -> None:
    """Common CallSathi business terms transcribed in Devanagari map to English spellings."""
    assert normalize_transcript("गूगल कैलेंडर में ५ डेमो calls") == ("google calendar में 5 demo calls")


def test_synthetic_fan_noise_is_mixed_at_ten_db_snr() -> None:
    """The deterministic fan-noise variant has the requested signal-to-noise ratio."""
    time = np.arange(16_000, dtype=np.float64) / 16_000
    clean = np.rint(10_000 * np.sin(2 * math.pi * 220 * time)).astype("<i2")
    noisy = np.frombuffer(fan_noise_variant(clean.tobytes(), "snr-test"), dtype="<i2")
    noise = noisy.astype(np.float64) - clean.astype(np.float64)
    snr_db = 20 * math.log10(
        np.sqrt(np.mean(clean.astype(np.float64) ** 2)) / np.sqrt(np.mean(noise**2))
    )

    assert snr_db == pytest.approx(10.0, abs=0.1)


def test_clip_script_has_the_requested_fleurs_and_noise_balance() -> None:
    """The index contains 50 clean clips per language and 25 linked noise variants."""
    specs = load_clip_specs()

    assert len(specs) == 125
    assert {
        language: sum(spec.language == language for spec in specs) for language in ("en", "hi")
    } == {"en": 63, "hi": 62}
    assert {
        language: sum(
            spec.language == language and spec.noise_condition == "clean" for spec in specs
        )
        for language in ("en", "hi")
    } == {"en": 50, "hi": 50}
    assert sum(spec.noise_condition == "synthetic_fan_10db" for spec in specs) == 25
    assert {spec.dataset_license for spec in specs} == {"CC BY 4.0"}
    assert {spec.dataset for spec in specs} == {"google/fleurs"}
    assert {spec.speaker_id for spec in specs} == {"not_disclosed_by_dataset"}
    clean_specs = [spec for spec in specs if spec.noise_condition == "clean"]
    assert len({spec.source_id for spec in clean_specs}) == 100
    assert len({spec.source_audio_sha256 for spec in clean_specs}) == 100
    assert {
        language: {spec.speaker_gender for spec in clean_specs if spec.language == language}
        for language in ("en", "hi")
    } == {"en": {"female", "male"}, "hi": {"female", "male"}}


def test_wer_report_separates_clean_and_noisy_clips() -> None:
    """The published report exposes the requested per-language noise groups."""
    results = [
        ClipResult(
            ClipSpec("E001_clean", "en", "en", "unknown", "clean", "I have five calls."),
            "E001_clean.wav",
            2.0,
            4,
            "I have 5 calls.",
            "en-IN",
            0.99,
            "complete",
        ),
        ClipResult(
            ClipSpec(
                "E001_fan10db", "en", "en", "unknown", "synthetic_fan_10db", "I have five calls."
            ),
            "E001_fan10db.wav",
            2.0,
            4,
            "I have five calls.",
            "en-IN",
            0.96,
            "complete",
        ),
    ]

    report = build_accuracy_report(results)

    groups = report["summary"]["word_error_rate"]["by_language_and_condition"]
    assert groups["en_clean"]["word_accuracy_1_minus_wer"] == 1.0
    assert groups["en_synthetic_fan_10db"]["word_accuracy_1_minus_wer"] == 1.0
    assert groups["hi_clean"]["word_accuracy_1_minus_wer"] is None


def test_confidence_sweep_counts_wrong_and_missed_switches() -> None:
    """Threshold candidates expose a false switch and the missed low-confidence Hindi switch."""
    hindi_spec = ClipSpec("H001", "hi", "en", "S1", "quiet", "हमारे क्लिनिक में रोज़ काम होता है।")
    english_spec = ClipSpec("E001", "en", "en", "S1", "quiet", "We use the clinic calendar.")
    results = [
        ClipResult(
            hindi_spec,
            "H001.wav",
            2.0,
            4,
            "हमारे क्लिनिक में रोज़ काम होता है।",
            "hi-IN",
            0.72,
            "complete",
        ),
        ClipResult(
            english_spec,
            "E001.wav",
            2.0,
            4,
            "We use the clinic calendar.",
            "hi-IN",
            0.96,
            "complete",
        ),
    ]

    report = build_accuracy_report(results, thresholds=(0.5, 0.8, 0.9))

    assert report["summary"]["confidence_threshold_sweep"] == [
        {
            "threshold": 0.5,
            "evaluated_clips": 2,
            "wrong_switches": 1,
            "missed_switches": 0,
            "clarification_asks": 0,
        },
        {
            "threshold": 0.8,
            "evaluated_clips": 2,
            "wrong_switches": 1,
            "missed_switches": 1,
            "clarification_asks": 1,
        },
        {
            "threshold": 0.9,
            "evaluated_clips": 2,
            "wrong_switches": 1,
            "missed_switches": 1,
            "clarification_asks": 1,
        },
    ]
    assert DEFAULT_THRESHOLDS == (0.5, 0.6, 0.7, 0.8, 0.9)


def test_saved_report_restores_clip_status_and_attempt_count(tmp_path) -> None:
    """Resume metadata preserves prior results and does not reset failed attempts."""
    specs = load_clip_specs()[:2]
    saved = [
        ClipResult(
            spec=specs[0],
            wav_path="tests/data/stt_clips/EN001_clean.wav",
            duration_seconds=1.0,
            billed_seconds=3,
            transcript="a saved transcript",
            detected_language="en-IN",
            language_confidence=0.95,
            status="complete",
            attempt_count=2,
        ),
        ClipResult(
            spec=specs[1],
            wav_path="tests/data/stt_clips/EN001_fan10db.wav",
            duration_seconds=1.0,
            billed_seconds=3,
            transcript=None,
            detected_language=None,
            language_confidence=None,
            status="error",
            error_type="RuntimeError",
            attempt_count=1,
        ),
    ]
    report = build_accuracy_report(saved)
    report_path = tmp_path / "accuracy.json"
    write_accuracy_report(report, report_path)

    restored = load_saved_results(specs, report_path)

    assert [result.status for result in restored] == ["complete", "error"]
    assert [result.attempt_count for result in restored] == [2, 1]


@pytest.mark.live
def test_live_sarvam_realtime_accuracy() -> None:
    """Resume the public clip set in short streams and persist each batch's results."""
    specs = load_clip_specs()
    invalid = missing_or_invalid_recordings(specs)
    if invalid:
        print(
            f"Live STT estimate unavailable: {len(invalid)} of 125 dataset clips are missing "
            "or invalid."
        )
        pytest.skip("Run scripts.record_clips to prepare the default public dataset route.")

    results_by_id = {result.spec.clip_id: result for result in load_saved_results(specs)}
    retry_errors = [
        spec
        for spec in specs
        if results_by_id[spec.clip_id].status == "error"
        and results_by_id[spec.clip_id].attempt_count < 2
    ]
    pending_specs = [
        spec for spec in specs if results_by_id[spec.clip_id].status in {"not_run", "missing"}
    ]
    queue = retry_errors + pending_specs
    estimate = estimate_live_cost(specs=queue)
    print("Estimated Sarvam STT cost before remaining API requests:")
    print(json.dumps(estimate, indent=2))
    if (
        estimate["total_inr_estimate"] >= 15
        and os.environ.get("CALLSATHI_STT_COST_APPROVED") != "1"
    ):
        pytest.skip("Estimated cost is Rs 15 or more; get approval before the live run.")
    try:
        api_key = load_settings().sarvam_api_key.get_secret_value()
    except SettingsError as exc:
        pytest.skip(f"Sarvam settings unavailable: {exc}")
    while queue:
        batch = queue[:10]
        queue = queue[10:]
        batch_results = asyncio.run(transcribe_recordings(batch, api_key=api_key))
        retry_unstarted: list[ClipSpec] = []
        for result in batch_results:
            previous = results_by_id[result.spec.clip_id]
            if result.attempt_count:
                result = ClipResult(
                    spec=result.spec,
                    wav_path=result.wav_path,
                    duration_seconds=result.duration_seconds,
                    billed_seconds=result.billed_seconds,
                    transcript=result.transcript,
                    detected_language=result.detected_language,
                    language_confidence=result.language_confidence,
                    status=result.status,
                    error_type=result.error_type,
                    attempt_count=previous.attempt_count + result.attempt_count,
                )
            results_by_id[result.spec.clip_id] = result
            if result.status == "not_run":
                retry_unstarted.append(result.spec)
        queue.extend(retry_unstarted)
        report = build_accuracy_report([results_by_id[spec.clip_id] for spec in specs])
        write_accuracy_report(report)
        print(
            f"Saved batch; attempted={report['summary']['attempted_clip_count']}/125, "
            f"transcribed={report['summary']['transcribed_clip_count']}/125."
        )
    report = build_accuracy_report([results_by_id[spec.clip_id] for spec in specs])
    write_accuracy_report(report)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))

    assert len(report["clips"]) == 125
    assert report["summary"]["not_run_clip_count"] == 0


# Consolidated from tests/test_noise_handling.py
NOISE_HANDLING_SCENARIO = load_scenario("presale")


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
    scenario: ScenarioConfig = NOISE_HANDLING_SCENARIO,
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
    assert [scenario for scenario, _ in built] == [NOISE_HANDLING_SCENARIO]
    assert session.start_kwargs["room"] is not None


def test_the_real_filter_is_krisp_voice_isolation_at_the_yaml_level() -> None:
    """With the setting on, the filter is Krisp's FrameProcessor at the configured level."""
    noise_filter = build_noise_filter(
        _with_noise(NOISE_HANDLING_SCENARIO, noise_suppression_level=60)
    )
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
    scenario = _with_noise(NOISE_HANDLING_SCENARIO, noise_filter=False)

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
        assert build_noise_filter(NOISE_HANDLING_SCENARIO, logger) is None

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
    assert session.spoken == [NOISE_HANDLING_SCENARIO.languages["en"].greeting]
    assert session.closed
    record = json.loads((tmp_path / "logs" / "noise-room.json").read_text(encoding="utf-8"))
    assert record["ended_reason"] == "caller_left"
    assert (
        context.conversation_history[0]["content"]
        == NOISE_HANDLING_SCENARIO.languages["en"].greeting
    )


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
            NOISE_HANDLING_SCENARIO,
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
            NOISE_HANDLING_SCENARIO,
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
    data = NOISE_HANDLING_SCENARIO.model_dump()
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


# Consolidated from tests/test_silence_and_unclear.py
SILENCE_AND_UNCLEAR_SCENARIO = load_scenario("presale")
LINES = SILENCE_AND_UNCLEAR_SCENARIO.caller_handling
TIMEOUT = SILENCE_AND_UNCLEAR_SCENARIO.limits.silence_timeout_seconds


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
    handler = SilenceHandler(context, SILENCE_AND_UNCLEAR_SCENARIO, session, ended.append)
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
                SILENCE_AND_UNCLEAR_SCENARIO,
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
    assert session.spoken[0] == SILENCE_AND_UNCLEAR_SCENARIO.languages["en"].greeting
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
    agent = PresaleAgent(context, SILENCE_AND_UNCLEAR_SCENARIO, llm_model=FakeLLM())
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
    expected = SILENCE_AND_UNCLEAR_SCENARIO.languages[switched_to]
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
