"""Tests for the recent-turn latency report."""

import json
from pathlib import Path

from scripts.latency_report import main


def _event(role: str, turn: int, timestamp: str, **metrics: float) -> dict[str, object]:
    """Build a small call-record turn event for the report test."""
    return {
        "record_type": "turn",
        "role": role,
        "turn_number": turn,
        "timestamp": timestamp,
        **metrics,
    }


def test_report_uses_last_turns_and_identifies_the_largest_stage(tmp_path: Path, capsys) -> None:
    """Report percentiles and the largest component from the selected latest replies."""
    path = tmp_path / "call-1.jsonl"
    events = [
        _event("user", 1, "2026-12-18T10:00:00+00:00", transcription_delay_ms=100.0),
        _event("user", 2, "2026-12-18T10:01:00+00:00", transcription_delay_ms=500.0),
        _event("user", 3, "2026-12-18T10:02:00+00:00", transcription_delay_ms=200.0),
        _event(
            "assistant",
            1,
            "2026-12-18T10:00:01+00:00",
            e2e_latency_ms=1000.0,
            llm_node_ttft_ms=200.0,
            tts_node_ttfb_ms=150.0,
        ),
        _event(
            "assistant",
            2,
            "2026-12-18T10:01:02+00:00",
            e2e_latency_ms=2000.0,
            llm_node_ttft_ms=600.0,
            tts_node_ttfb_ms=300.0,
        ),
        _event(
            "assistant",
            3,
            "2026-12-18T10:02:03+00:00",
            e2e_latency_ms=3000.0,
            llm_node_ttft_ms=800.0,
            tts_node_ttfb_ms=400.0,
        ),
    ]
    path.write_text("\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8")

    assert main(["--last", "2", "--logs-dir", str(tmp_path)]) == 0
    output = capsys.readouterr().out

    assert "Turns included: 2" in output
    assert "Speech to text: n=2, median=350.0 ms, p95=485.0 ms" in output
    assert "End to end: n=2, median=2500.0 ms, p95=2950.0 ms" in output
    assert "End-to-end within 2.5 s: 1/2 turns (50.0%)" in output
    assert "call-1 turn 3" in output
    assert "largest stage=LLM first token" in output
    assert "call-1 turn 1" not in output


def test_report_handles_no_call_records(tmp_path: Path, capsys) -> None:
    """An empty log folder reports missing data without failing."""
    assert main(["--logs-dir", str(tmp_path)]) == 0
    assert "No assistant turn records found" in capsys.readouterr().out
