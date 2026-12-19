"""Offline tests for Phase 35 timed callers, load summaries and memory analysis."""

import csv
from pathlib import Path

from scripts import fake_caller, load_test, long_call


def test_phase33_clean_dataset_loads_one_hundred_mono_clips() -> None:
    """The repeated-call source contains all fifty clean clips in each language."""
    clips = fake_caller.load_phase33_clips()

    assert len(clips) == 100
    assert sum(clip.language == "en" for clip in clips) == 50
    assert sum(clip.language == "hi" for clip in clips) == 50
    assert all(clip.path.is_file() for clip in clips)
    assert all(clip.sample_rate == 16_000 for clip in clips)


def test_estimates_include_each_agent_and_caller_minute() -> None:
    """A five-caller three-minute trial forecasts thirty LiveKit participant minutes."""
    estimate = fake_caller.estimate_phase35_cost(3, callers=5)

    assert estimate.livekit_agent_session_minutes == 15
    assert estimate.livekit_caller_participant_minutes == 15
    assert estimate.livekit_total_participant_minutes == 30
    assert estimate.sarvam_total_inr > estimate.stt_inr + estimate.tts_inr


def test_fake_caller_does_not_connect_before_live_approval(capsys) -> None:
    """Without --approve-live-run the fake caller prints its estimate and exits offline."""
    assert fake_caller.main(["--duration-minutes", "3"]) == 0

    output = capsys.readouterr().out
    assert "Estimated Sarvam cost" in output
    assert "LiveKit usage" in output
    assert "Not run: wait for approval" in output


def test_long_call_estimate_mode_never_starts_an_agent(capsys) -> None:
    """A duration estimate can be reviewed without starting LiveKit or Sarvam services."""
    assert long_call.main(["--duration-minutes", "3", "--estimate-only"]) == 0

    output = capsys.readouterr().out
    assert "Estimated Sarvam cost" in output
    assert "Memory samples expected" in output


def test_load_test_estimate_mode_reports_five_callers(capsys) -> None:
    """The load estimate reports the five-room stagger without connecting to LiveKit."""
    assert load_test.main(["--duration-minutes", "3", "--estimate-only"]) == 0

    output = capsys.readouterr().out
    assert "five simultaneous rooms" in output
    assert "15.0 agent session minutes" in output
    assert "15.0 caller participant minutes" in output


def test_memory_stability_compares_the_last_ten_minutes_to_minute_ten() -> None:
    """All samples within ten percent pass; a larger rise fails the stability check."""
    samples = [
        {
            "elapsed_seconds": second,
            "worker_rss_bytes": 100 * 1024 * 1024,
        }
        for second in range(0, 2101, 30)
    ]

    assert long_call.assess_memory_stability(samples, 2100)["passed"] is True
    for sample in samples:
        if sample["elapsed_seconds"] >= 1500:
            sample["worker_rss_bytes"] = 111 * 1024 * 1024
    result = long_call.assess_memory_stability(samples, 2100)

    assert result["passed"] is False
    assert result["max_deviation_percent"] == 11.0


def test_memory_plot_is_saved_as_svg(tmp_path: Path) -> None:
    """The memory graph can be built without an optional plotting package."""
    destination = tmp_path / "memory.svg"
    samples = [
        {
            "elapsed_seconds": second,
            "worker_rss_bytes": (100 + second // 60) * 1024 * 1024,
            "process_tree_rss_bytes": (120 + second // 60) * 1024 * 1024,
        }
        for second in (0, 30, 60)
    ]

    long_call.render_memory_svg(samples, destination)

    assert destination.is_file()
    assert "<svg" in destination.read_text(encoding="utf-8")
    assert "Process tree RSS" in destination.read_text(encoding="utf-8")


def test_summary_counts_latency_and_normal_call_end(tmp_path: Path) -> None:
    """Turn metrics remain per call and a caller hang-up is a successful close."""
    records = [
        {"record_type": "turn", "role": "assistant", "turn_number": 0},
        {"record_type": "turn", "role": "user", "turn_number": 1},
        {
            "record_type": "turn",
            "role": "assistant",
            "turn_number": 1,
            "e2e_latency_ms": 850.0,
        },
        {"record_type": "call_end", "ended_reason": "caller_left"},
    ]

    result = fake_caller.summarize_phase35_call(
        records,
        "phase35-test-call",
        sent_turns=1,
        timed_out_turns=[],
        run_errors=[],
        connected_at=0.0,
        connected_at_iso="2026-12-19T10:00:00+00:00",
        final_path=tmp_path / "missing.json",
    )

    assert result["recorded_caller_turns"] == 1
    assert result["recorded_assistant_replies"] == 1
    assert result["latency_median_ms"] == 850.0
    assert result["ended_normally"] is True


def test_load_latency_csv_has_a_row_for_each_caller(tmp_path: Path) -> None:
    """Per-call CSV keeps language, latency and errors side by side."""
    path = tmp_path / "load.csv"
    calls = [
        {
            "caller_number": 1,
            "primary_language": "en",
            "latency_median_ms": 800,
            "latency_p95_ms": 950,
            "errors": [],
        },
        {
            "caller_number": 2,
            "primary_language": "hi",
            "latency_median_ms": None,
            "latency_p95_ms": None,
            "errors": [{"error": "assistant_reply_audio_timeout"}],
        },
    ]

    load_test.write_latency_csv(path, calls)

    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 2
    assert rows[0]["latency_median_ms"] == "800"
    assert rows[1]["primary_language"] == "hi"
    assert "assistant_reply_audio_timeout" in rows[1]["errors"]
