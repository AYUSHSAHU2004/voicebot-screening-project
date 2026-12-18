"""Report recent per-turn latency measurements from CallSathi's JSONL call records."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
STAGES = (
    ("transcription_delay_ms", "Speech to text"),
    ("llm_node_ttft_ms", "LLM first token"),
    ("tts_node_ttfb_ms", "TTS first audio"),
    ("e2e_latency_ms", "End to end"),
)
BOT_STAGES = (
    ("transcription_delay_ms", "Speech to text"),
    ("llm_node_ttft_ms", "LLM first token"),
    ("tts_node_ttfb_ms", "TTS first audio"),
)
TARGET_MS = 2500.0


@dataclass(frozen=True)
class Turn:
    """One assistant reply and the matching caller turn's measured latencies."""

    source: str
    turn_number: int | None
    timestamp: str
    transcription_delay_ms: float | None
    llm_node_ttft_ms: float | None
    tts_node_ttfb_ms: float | None
    e2e_latency_ms: float | None


def _number(value: object) -> float | None:
    """Return a finite numeric latency, preserving missing or invalid values as None."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    result = float(value)
    return result if math.isfinite(result) and result >= 0 else None


def _timestamp(value: object) -> datetime:
    """Parse an ISO timestamp for chronological ordering; invalid values sort first."""
    if not isinstance(value, str):
        return datetime.min.replace(tzinfo=UTC)
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return datetime.min.replace(tzinfo=UTC)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def load_turns(log_dir: Path | str) -> tuple[list[Turn], list[str]]:
    """Read assistant replies from call JSONL files and pair each with its caller metrics."""
    directory = Path(log_dir)
    callers: dict[tuple[str, int], Mapping[str, object]] = {}
    reply_events: list[tuple[str, Mapping[str, object], int]] = []
    warnings: list[str] = []
    sequence = 0
    if not directory.is_dir():
        return [], warnings

    for path in sorted(directory.glob("*.jsonl")):
        try:
            stream = path.open(encoding="utf-8")
        except OSError as exc:
            warnings.append(f"{path.name}: {exc}")
            continue
        with stream:
            for line_number, line in enumerate(stream, start=1):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    warnings.append(f"{path.name}:{line_number}: invalid JSON ({exc.msg})")
                    continue
                if not isinstance(event, dict) or event.get("record_type") != "turn":
                    continue
                role = event.get("role")
                turn_number = event.get("turn_number")
                if not isinstance(turn_number, int) or isinstance(turn_number, bool):
                    continue
                key = (path.name, turn_number)
                if role == "user":
                    callers[key] = event
                elif role == "assistant":
                    reply_events.append((path.name, event, sequence))
                    sequence += 1

    replies: list[tuple[datetime, int, Turn]] = []
    for source_name, event, sequence in reply_events:
        turn_number = event["turn_number"]
        assert isinstance(turn_number, int) and not isinstance(turn_number, bool)
        caller = callers.get((source_name, turn_number), {})
        caller_stt = _number(caller.get("transcription_delay_ms"))
        reply_stt = _number(event.get("transcription_delay_ms"))
        timestamp = event.get("timestamp")
        timestamp_text = timestamp if isinstance(timestamp, str) else ""
        turn = Turn(
            source=Path(source_name).stem,
            turn_number=turn_number,
            timestamp=timestamp_text,
            transcription_delay_ms=reply_stt if reply_stt is not None else caller_stt,
            llm_node_ttft_ms=_number(event.get("llm_node_ttft_ms")),
            tts_node_ttfb_ms=_number(event.get("tts_node_ttfb_ms")),
            e2e_latency_ms=_number(event.get("e2e_latency_ms")),
        )
        replies.append((_timestamp(timestamp), sequence, turn))

    replies.sort(key=lambda row: (row[0], row[1]))
    return [turn for _time, _sequence, turn in replies], warnings


def percentile(values: list[float], fraction: float) -> float:
    """Return an inclusive percentile using linear interpolation between adjacent values."""
    if not values:
        raise ValueError("percentile requires at least one value")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _bottleneck(turn: Turn) -> str:
    """Name the largest available component measurement for one reply."""
    values = [
        (label, getattr(turn, field))
        for field, label in BOT_STAGES
        if getattr(turn, field) is not None
    ]
    return max(values, key=lambda entry: entry[1])[0] if values else "unknown (no stage data)"


def format_report(turns: list[Turn]) -> str:
    """Format stage percentiles, target attainment and the five slowest replies."""
    lines = [
        "CallSathi latency report",
        "========================",
        f"Turns included: {len(turns)}",
    ]
    for field, label in STAGES:
        values = [value for turn in turns if (value := getattr(turn, field)) is not None]
        if not values:
            lines.append(f"{label}: no data (0 turns)")
            continue
        lines.append(
            f"{label}: n={len(values)}, median={percentile(values, 0.5):.1f} ms, "
            f"p95={percentile(values, 0.95):.1f} ms"
        )

    e2e_values = [turn.e2e_latency_ms for turn in turns if turn.e2e_latency_ms is not None]
    if e2e_values:
        within_target = sum(value <= TARGET_MS for value in e2e_values)
        lines.append(
            f"End-to-end within 2.5 s: {within_target}/{len(e2e_values)} turns "
            f"({within_target / len(e2e_values) * 100:.1f}%)"
        )
    else:
        lines.append("End-to-end within 2.5 s: no data")

    lines.extend(["", "Slowest five replies (largest measured component):"])
    slowest = sorted(
        (turn for turn in turns if turn.e2e_latency_ms is not None),
        key=lambda turn: turn.e2e_latency_ms or 0.0,
        reverse=True,
    )[:5]
    if not slowest:
        lines.append("  No end-to-end measurements available.")
    for turn in slowest:
        lines.append(
            f"  {turn.source} turn {turn.turn_number} at {turn.timestamp}: "
            f"e2e={turn.e2e_latency_ms:.1f} ms; largest stage={_bottleneck(turn)}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Read and report the most recent N assistant turns from the JSONL call records."""
    parser = argparse.ArgumentParser(description="Report recent CallSathi turn latency.")
    parser.add_argument(
        "--last", type=int, default=50, help="number of recent replies (default: 50)"
    )
    parser.add_argument(
        "--logs-dir", type=Path, default=DEFAULT_LOG_DIR, help="folder containing call JSONL files"
    )
    args = parser.parse_args(argv)
    if args.last < 1:
        parser.error("--last must be a positive integer")

    turns, warnings = load_turns(args.logs_dir)
    for warning in warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    recent_turns = turns[-args.last :]
    if not recent_turns:
        print(f"No assistant turn records found in {args.logs_dir}.")
        return 0
    print(format_report(recent_turns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
