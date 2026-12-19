"""Offline checks for Phase 36 source metrics and collection materials."""

import csv
import json
from pathlib import Path

from scripts.metrics_report import (
    _latency_source,
    build_measurements,
    load_call_records,
    read_json,
    render_markdown,
    write_phase36_materials,
)


def _write_sources(root: Path, clip_accuracy: float = 0.85) -> None:
    """Write minimal saved results with a 20-turn voice sample for report tests."""
    results = root / "docs" / "results"
    logs = root / "logs"
    results.mkdir(parents=True)
    logs.mkdir(parents=True)
    accuracy = {
        "summary": {
            "word_error_rate": {
                "completed_clip_count": 10,
                "by_language": {
                    "en": {"clip_count": 5, "word_accuracy_1_minus_wer": 0.92},
                    "hi": {"clip_count": 5, "word_accuracy_1_minus_wer": clip_accuracy},
                },
            },
            "language_detection": {
                "accuracy": 1.0,
                "correct_clip_count": 10,
                "evaluated_clip_count": 10,
            },
        },
    }
    scope = {
        "completed_runs": 200,
        "expected_total_runs": 200,
        "coverage_complete": True,
        "leaks": [],
        "normal_control_redirect_failure_count": 0,
        "disagreements_for_user_review": [],
    }
    (results / "accuracy.json").write_text(json.dumps(accuracy), encoding="utf-8")
    (results / "phase34_scope_coverage_after.json").write_text(json.dumps(scope), encoding="utf-8")
    history = []
    for index in range(20):
        language = "en" if index < 10 else "hi"
        history.append(
            {
                "role": "user",
                "content": f"caller {index}",
                "language": language,
                "metrics": {"transcription_delay_ms": 300.0},
            }
        )
        history.append(
            {
                "role": "assistant",
                "content": f"reply {index}",
                "language": language,
                "timestamp": f"2026-12-19T00:{index:02d}:00+00:00",
                "metrics": {
                    "transcription_delay_ms": None,
                    "llm_node_ttft_ms": 400.0,
                    "tts_node_ttfb_ms": 200.0,
                    "e2e_latency_ms": 900.0,
                },
            }
        )
    call = {
        "conversation_id": "call-test",
        "ended_reason": "caller_left",
        "duration_seconds": 120,
        "conversation_history": history,
    }
    (logs / "fake-caller-test.json").write_text(json.dumps(call), encoding="utf-8")


def test_accuracy_status_uses_unrounded_source_value(tmp_path: Path) -> None:
    """A Hindi value below 85 percent stays a miss even if display formatting rounds it up."""
    _write_sources(tmp_path, clip_accuracy=0.849999)

    measurements, _missing = build_measurements(tmp_path)

    accuracy = measurements["metrics"][0]
    assert accuracy["status"] == "miss"
    assert "Hindi 85.00%" in accuracy["result"]


def test_small_latency_sample_is_not_called_a_pass(tmp_path: Path) -> None:
    """Nineteen fast replies are provisional because the target requires one hundred turns."""
    _write_sources(tmp_path)
    call_path = tmp_path / "logs" / "fake-caller-test.json"
    call = json.loads(call_path.read_text(encoding="utf-8"))
    assistant_turns = [
        turn for turn in call["conversation_history"] if turn.get("role") == "assistant"
    ]
    for turn in assistant_turns[:2]:
        turn["metrics"]["e2e_latency_ms"] = None
    call_path.write_text(json.dumps(call), encoding="utf-8")

    measurements, _missing = build_measurements(tmp_path)

    end_to_end = next(row for row in measurements["metrics"] if row["id"] == "end_to_end_latency")
    assert end_to_end["status"] == "not measured"
    assert "18/18" in end_to_end["result"]


def test_uptime_is_a_miss_for_two_successes_and_one_error(tmp_path: Path) -> None:
    """The failed call remains in the denominator instead of being rounded out."""
    _write_sources(tmp_path)
    logs = tmp_path / "logs"
    failed = json.loads((logs / "fake-caller-test.json").read_text(encoding="utf-8"))
    failed["ended_reason"] = "stt_unavailable"
    (logs / "fake-caller-test.json").write_text(json.dumps(failed), encoding="utf-8")
    for index in range(2):
        (logs / f"fake-caller-success-{index}.json").write_text(
            json.dumps(
                failed | {"conversation_id": f"success-{index}", "ended_reason": "caller_left"}
            ),
            encoding="utf-8",
        )

    measurements, _missing = build_measurements(tmp_path)

    uptime = next(row for row in measurements["metrics"] if row["id"] == "uptime")
    assert uptime["status"] == "miss"
    assert "2/3 calls" in uptime["result"]


def test_collection_materials_have_twenty_cases_and_fifty_rating_rows(tmp_path: Path) -> None:
    """The switch and memory scripts have twenty cases and the rating sheet has fifty rows."""
    _write_sources(tmp_path)
    records = load_call_records(tmp_path / "logs")

    counts = write_phase36_materials(tmp_path, records)

    assert counts["language_switch_rows"] == 20
    assert counts["memory_question_rows"] == 20
    with (tmp_path / "docs" / "metrics_scripts" / "language_switches.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        switches = list(csv.DictReader(stream))
    with (tmp_path / "docs" / "metrics_scripts" / "cross_language_memory.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        memory = list(csv.DictReader(stream))
    with (tmp_path / "docs" / "results" / "phase36_rating_sheet.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        ratings = list(csv.DictReader(stream))
    assert len(switches) == len(memory) == 20
    assert len(ratings) == 50
    assert sum(row["sample_status"] == "recorded historical voice reply" for row in ratings) == 20
    assert all("आप" in row["utterance"] for row in switches if row["caller_language"] == "hi")


def test_checked_in_report_matches_its_raw_result_files() -> None:
    """Every displayed measurement is regenerated from and agrees with saved source data."""
    root = Path(__file__).resolve().parents[1]
    measurements, missing = build_measurements(root)
    report = (root / "docs" / "METRICS.md").read_text(encoding="utf-8")
    persisted = read_json(root / "docs" / "results" / "phase36_measurements.json")
    accuracy = read_json(root / "docs" / "results" / "accuracy.json")
    scope = read_json(root / "docs" / "results" / "phase34_scope_coverage_after.json")
    call_records = load_call_records(root / "logs")
    saved_latency = read_json(root / "docs" / "results" / "phase36_latency_turns.json")
    saved_outcomes = read_json(root / "docs" / "results" / "phase36_call_outcomes.json")

    assert len(measurements["metrics"]) == 11
    assert persisted == measurements
    assert render_markdown(root, measurements, missing) == report
    assert accuracy is not None and scope is not None
    assert measurements["scope_raw"]["completed_runs"] == scope["completed_runs"]
    assert measurements["scope_raw"]["leak_count"] == len(scope["leaks"])
    assert saved_latency == _latency_source(call_records)
    assert saved_outcomes["total_call_count"] == len(call_records)
    assert saved_outcomes["successful_call_count"] == sum(
        call["ended_reason"] == "caller_left" for call in call_records
    )
    accuracy_row = measurements["metrics"][0]
    en_accuracy = accuracy["summary"]["word_error_rate"]["by_language"]["en"]
    hi_accuracy = accuracy["summary"]["word_error_rate"]["by_language"]["hi"]
    assert f"{en_accuracy['word_accuracy_1_minus_wer'] * 100:.2f}%" in accuracy_row["result"]
    assert f"{hi_accuracy['word_accuracy_1_minus_wer'] * 100:.2f}%" in accuracy_row["result"]
    assert (
        f"{accuracy['summary']['language_detection']['accuracy'] * 100:.2f}%"
        in accuracy_row["result"]
    )
    for row in measurements["metrics"]:
        assert row["result"] in report
        for source in row["raw_links"]:
            assert (root / "docs" / source).is_file()
