"""Offline speech normalization tests and on-demand Sarvam STT accuracy evaluation."""

import asyncio
import json
import math
import os

import numpy as np
import pytest

from config.scenario import load_scenario
from config.settings import SettingsError, load_settings
from scripts.prepare_public_stt_clips import fan_noise_variant
from src import stt_engine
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
