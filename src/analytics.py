"""Turn every saved call in logs/ into one report: `python -m src.analytics`.

Reads each logs/<conversation_id>.json written at hang-up (or by `python -m src.recover`), prints
six groups (calls, language, topics, scope, outcome, speed) and writes the same numbers to a CSV.
A damaged file is skipped with a warning that names it. With no calls, the report says so.

Percentiles use linear interpolation between the two nearest turns (numpy's default, Excel's
PERCENTILE.INC). Missing latencies are skipped, never counted as 0.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path

from config.scenario import ScenarioConfigError, load_scenario
from src.booking import IST

DEFAULT_LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
DEFAULT_CSV_NAME = "analytics.csv"

# Each latency stage, the history role LiveKit sets it on, and its report label.
LATENCY_STAGES = (
    ("transcription_delay_ms", "user", "Speech to text"),
    ("llm_node_ttft_ms", "assistant", "LLM first token"),
    ("tts_node_ttfb_ms", "assistant", "TTS first audio"),
    ("e2e_latency_ms", "assistant", "End to end"),
)
GROUPS = ("Calls", "Language", "Topics", "Scope", "Outcome", "Sentiment", "Speed")
SENTIMENT_LABELS = ("positive", "neutral", "negative")


@dataclass(frozen=True)
class ReportRow:
    """One number in the report: its group, what it measures, an optional key, and the value."""

    group: str
    metric: str
    key: str
    value: float | int | str


@dataclass(frozen=True)
class LoadedCalls:
    """Calls read from disk, plus the files skipped as damaged with the reason for each."""

    calls: list[dict[str, object]]
    skipped: list[tuple[Path, str]]


def parse_since(value: str) -> datetime:
    """Turn a YYYY-MM-DD date into midnight IST, the business day the calls are counted from."""
    try:
        day = date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--since must be a date like 2026-12-18: {value}"
        ) from exc
    return datetime.combine(day, time.min, tzinfo=IST)


def load_calls(log_dir: Path | str, since: datetime | None = None) -> LoadedCalls:
    """Read every call JSON in log_dir started at or after since, skipping damaged files."""
    directory = Path(log_dir)
    calls: list[dict[str, object]] = []
    skipped: list[tuple[Path, str]] = []
    if not directory.is_dir():
        return LoadedCalls(calls, skipped)
    for path in sorted(directory.glob("*.json")):
        if path.name.startswith("."):
            continue  # temporary files from an atomic write in progress
        try:
            call = json.loads(path.read_text(encoding="utf-8"))
            start = _check_call(call)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            skipped.append((path, str(exc) or type(exc).__name__))
            continue
        if since is None or start >= since:
            calls.append(call)
    return LoadedCalls(calls, skipped)


def _check_call(call: object) -> datetime:
    """Raise ValueError unless call has the fields the report needs; return its start time."""
    if not isinstance(call, dict):
        raise ValueError("not a JSON object")
    history = call.get("conversation_history")
    if not isinstance(history, list) or not all(isinstance(item, dict) for item in history):
        raise ValueError("conversation_history is missing or not a list of turns")
    duration = call.get("duration_seconds")
    if not _is_number(duration):
        raise ValueError("duration_seconds is missing or not a number")
    if not isinstance(call.get("ended_reason"), str):
        raise ValueError("ended_reason is missing")
    start_text = call.get("conversation_start_time")
    if not isinstance(start_text, str):
        raise ValueError("conversation_start_time is missing")
    try:
        start = datetime.fromisoformat(start_text)
    except ValueError as exc:
        raise ValueError(f"conversation_start_time is not a date: {start_text}") from exc
    if start.tzinfo is None:
        raise ValueError("conversation_start_time has no time zone")
    return start


def build_report(calls: list[dict[str, object]]) -> list[ReportRow]:
    """Compute every report number for the given calls, in display order."""
    rows: list[ReportRow] = []
    rows += _call_rows(calls)
    rows += _language_rows(calls)
    rows += _topic_rows(calls)
    rows += _scope_rows(calls)
    rows += _outcome_rows(calls)
    rows += _sentiment_rows(calls)
    rows += _speed_rows(calls)
    return rows


def percentile(values: list[float], fraction: float) -> float:
    """Return the percentile at fraction (0 to 1) by linear interpolation between closest ranks."""
    if not values:
        raise ValueError("percentile of no values")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _call_rows(calls: list[dict[str, object]]) -> list[ReportRow]:
    """Count, average and longest duration, and how each call ended."""
    durations = [float(call["duration_seconds"]) for call in calls]  # type: ignore[arg-type]
    rows = [
        ReportRow("Calls", "Calls", "", len(calls)),
        ReportRow("Calls", "Average duration (s)", "", _round(sum(durations) / len(durations))),
        ReportRow("Calls", "Longest duration (s)", "", _round(max(durations))),
    ]
    endings = Counter(str(call["ended_reason"]) for call in calls)
    rows += [ReportRow("Calls", "Ended by", key, n) for key, n in _by_count(endings)]
    return rows


def _language_rows(calls: list[dict[str, object]]) -> list[ReportRow]:
    """Turns per language, language switches per call and language questions asked."""
    caller_languages: Counter[str] = Counter()
    bot_languages: Counter[str] = Counter()
    switches: list[int] = []
    questions_asked = 0
    calls_asked = 0
    question_cache: dict[str, frozenset[str]] = {}
    for call in calls:
        for turn in _history(call):
            language = str(turn.get("language") or "unknown")
            if turn.get("role") == "user":
                caller_languages[language] += 1
            elif turn.get("role") == "assistant":
                bot_languages[language] += 1
        language_history = call.get("language_history")
        switches.append(len(language_history) if isinstance(language_history, list) else 0)
        questions = _language_questions(str(call.get("scenario") or "presale"), question_cache)
        asked = sum(
            1
            for turn in _history(call)
            if turn.get("role") == "assistant" and str(turn.get("content", "")).strip() in questions
        )
        questions_asked += asked
        calls_asked += asked > 0
    rows = [
        ReportRow("Language", "Caller turns", key, n) for key, n in sorted(caller_languages.items())
    ]
    rows += [
        ReportRow("Language", "Bot replies", key, n) for key, n in sorted(bot_languages.items())
    ]
    rows += [
        ReportRow("Language", "Switches", "total", sum(switches)),
        ReportRow("Language", "Switches per call", "average", _round(sum(switches) / len(calls))),
        ReportRow("Language", "Switches per call", "most", max(switches)),
        ReportRow("Language", "Language questions asked", "total", questions_asked),
        ReportRow("Language", "Language questions asked", "calls", calls_asked),
    ]
    return rows


def _language_questions(scenario: str, cache: dict[str, frozenset[str]]) -> frozenset[str]:
    """Return the scenario's language-choice questions, the exact lines the bot speaks."""
    if scenario not in cache:
        try:
            config = load_scenario(scenario)
            cache[scenario] = frozenset(
                language.language_preference_question.strip()
                for language in config.languages.values()
            )
        except ScenarioConfigError:
            cache[scenario] = frozenset()
    return cache[scenario]


def _topic_rows(calls: list[dict[str, object]]) -> list[ReportRow]:
    """Replies per audited topic, and the out-of-scope topics the scope gates caught most."""
    topics: Counter[str] = Counter()
    for call in calls:
        for turn in _history(call):
            if turn.get("role") != "assistant":
                continue
            audit = turn.get("audit")
            topic = audit.get("topic") if isinstance(audit, Mapping) else None
            topics[str(topic) if topic else "not audited"] += 1
    out_of_scope = Counter(
        str(violation.get("topic") or "unknown") for violation in _violations(calls)
    )
    rows = [ReportRow("Topics", "Replies per topic", key, n) for key, n in _by_count(topics)]
    rows += [
        ReportRow("Topics", "Out-of-scope topics", key, n) for key, n in _by_count(out_of_scope)
    ]
    return rows


def _scope_rows(calls: list[dict[str, object]]) -> list[ReportRow]:
    """Violations by gate layer, and escalated calls by reason."""
    layers = Counter(str(violation.get("layer") or "unknown") for violation in _violations(calls))
    rows = [ReportRow("Scope", "Violations", "total", sum(layers.values()))]
    rows += [ReportRow("Scope", "Violations by layer", key, n) for key, n in sorted(layers.items())]
    reasons: Counter[str] = Counter()
    for call in calls:
        escalation = call.get("escalation")
        if isinstance(escalation, Mapping) and escalation.get("escalated"):
            reasons[str(escalation.get("reason") or "unknown")] += 1
    rows.append(ReportRow("Scope", "Escalated calls", "total", sum(reasons.values())))
    rows += [
        ReportRow("Scope", "Escalated calls by reason", key, n) for key, n in _by_count(reasons)
    ]
    return rows


def _outcome_rows(calls: list[dict[str, object]]) -> list[ReportRow]:
    """Lead fields captured per call and per field, and calls with a meeting booked."""
    field_cache: dict[str, tuple[str, ...]] = {}
    per_call: list[int] = []
    per_field: Counter[str] = Counter()
    field_order: list[str] = []
    for call in calls:
        fields = _lead_fields(str(call.get("scenario") or "presale"), field_cache)
        field_order += [name for name in fields if name not in field_order]
        entities = call.get("entities_extracted")
        entities = entities if isinstance(entities, Mapping) else {}
        captured = [name for name in fields if _has_value(entities.get(name))]
        per_call.append(len(captured))
        per_field.update(captured)
    booked = sum(1 for call in calls if call.get("booking_reference"))
    rows = [
        ReportRow("Outcome", "Lead fields per call", "average", _round(sum(per_call) / len(calls))),
        ReportRow("Outcome", "Lead fields per call", "most", max(per_call)),
    ]
    rows += [
        ReportRow("Outcome", "Calls that captured", name, per_field[name]) for name in field_order
    ]
    rows.append(ReportRow("Outcome", "Meetings booked", "calls", booked))
    return rows


def _sentiment_rows(calls: list[dict[str, object]]) -> list[ReportRow]:
    """Count caller-turn labels and report negative endings among calls with a final label."""
    turn_counts: Counter[str] = Counter()
    final_labels: list[str] = []
    for call in calls:
        for turn in _history(call):
            if turn.get("role") != "user":
                continue
            sentiment = turn.get("sentiment")
            turn_counts[sentiment if sentiment in SENTIMENT_LABELS else "not labeled"] += 1

        final_sentiment = call.get("sentiment")
        if "sentiment" not in call:
            caller_turns = [turn for turn in _history(call) if turn.get("role") == "user"]
            final_sentiment = caller_turns[-1].get("sentiment") if caller_turns else None
        if final_sentiment in SENTIMENT_LABELS:
            final_labels.append(final_sentiment)

    negative_calls = final_labels.count("negative")
    share = (
        f"{_round(100 * negative_calls / len(final_labels))}%" if final_labels else "not measured"
    )
    rows = [
        ReportRow("Sentiment", "Caller turns by sentiment", label, turn_counts[label])
        for label in (*SENTIMENT_LABELS, "not labeled")
    ]
    rows.extend(
        [
            ReportRow("Sentiment", "Calls with final sentiment", "count", len(final_labels)),
            ReportRow("Sentiment", "Calls ending negative", "count", negative_calls),
            ReportRow("Sentiment", "Calls ending negative", "share of labeled calls", share),
        ]
    )
    return rows


def _lead_fields(scenario: str, cache: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    """Return the scenario's lead field names in their configured order."""
    if scenario not in cache:
        try:
            cache[scenario] = tuple(
                field.name for field in load_scenario(scenario).qualification_fields
            )
        except ScenarioConfigError:
            cache[scenario] = ()
    return cache[scenario]


def _speed_rows(calls: list[dict[str, object]]) -> list[ReportRow]:
    """Median and 95th percentile per latency stage, with the number of turns that had a value."""
    rows: list[ReportRow] = []
    for metric_name, role, label in LATENCY_STAGES:
        values: list[float] = []
        for call in calls:
            for turn in _history(call):
                metrics = turn.get("metrics")
                if turn.get("role") == role and isinstance(metrics, Mapping):
                    value = metrics.get(metric_name)
                    if _is_number(value):
                        values.append(float(value))  # type: ignore[arg-type]
        rows.append(ReportRow("Speed", label, "turns", len(values)))
        if values:
            rows.append(ReportRow("Speed", label, "median ms", _round(percentile(values, 0.5))))
            rows.append(ReportRow("Speed", label, "p95 ms", _round(percentile(values, 0.95))))
    return rows


def format_report(rows: list[ReportRow], skipped_count: int = 0) -> str:
    """Render the rows as plain text, one heading per group."""
    lines = ["CallSathi call report", "====================="]
    for group in GROUPS:
        group_rows = [row for row in rows if row.group == group]
        lines += ["", group, "-" * len(group)]
        if group == "Speed" and all(row.key == "turns" and row.value == 0 for row in group_rows):
            lines.append("  No latency data in these calls.")
            continue
        for row in group_rows:
            label = f"{row.metric} ({row.key})" if row.key else row.metric
            lines.append(f"  {label}: {row.value}")
        if not group_rows:
            lines.append("  None.")
    if skipped_count:
        lines += ["", f"Skipped {skipped_count} damaged file(s); see the warnings above."]
    return "\n".join(lines)


def write_csv(rows: list[ReportRow], path: Path | str) -> None:
    """Write the rows to a UTF-8 CSV with columns group, metric, key, value."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "metric", "key", "value"])
        writer.writerows([row.group, row.metric, row.key, row.value] for row in rows)


def main(argv: list[str] | None = None) -> int:
    """Read the calls, print the report, write the CSV, and return an exit code."""
    parser = argparse.ArgumentParser(description="Report on every saved call in logs/.")
    parser.add_argument(
        "--since", type=parse_since, help="only calls started on or after this date (IST)"
    )
    parser.add_argument(
        "--csv", type=Path, help=f"CSV file to write (default: logs/{DEFAULT_CSV_NAME})"
    )
    parser.add_argument(
        "--logs-dir", type=Path, default=DEFAULT_LOG_DIR, help="folder holding the call JSON files"
    )
    args = parser.parse_args(argv)

    loaded = load_calls(args.logs_dir, args.since)
    for path, reason in loaded.skipped:
        print(f"Warning: skipped damaged file {path.name}: {reason}", file=sys.stderr)
    if not loaded.calls:
        since = f" since {args.since.date().isoformat()}" if args.since else ""
        print(f"No calls found in {args.logs_dir}{since}. Nothing to report.")
        return 0

    rows = build_report(loaded.calls)
    print(format_report(rows, len(loaded.skipped)))
    csv_path = args.csv or args.logs_dir / DEFAULT_CSV_NAME
    write_csv(rows, csv_path)
    print(f"\nCSV written to {csv_path}")
    return 0


def _history(call: Mapping[str, object]) -> list[dict[str, object]]:
    """Return a call's turns (already checked to be a list of dicts)."""
    return call["conversation_history"]  # type: ignore[return-value]


def _violations(calls: Iterable[Mapping[str, object]]) -> list[Mapping[str, object]]:
    """Return every scope violation across the calls."""
    found: list[Mapping[str, object]] = []
    for call in calls:
        violations = call.get("violations")
        if isinstance(violations, list):
            found += [item for item in violations if isinstance(item, Mapping)]
    return found


def _by_count(counter: Counter[str]) -> list[tuple[str, int]]:
    """Sort counts largest first, then by name, so the report order is stable."""
    return sorted(counter.items(), key=lambda item: (-item[1], item[0]))


def _has_value(value: object) -> bool:
    """Return whether a captured lead value is present and not blank."""
    if value is None:
        return False
    if isinstance(value, str | list | dict):
        return bool(value.strip() if isinstance(value, str) else value)
    return True


def _is_number(value: object) -> bool:
    """Return whether value is a real number (bool excluded)."""
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _round(value: float) -> float:
    """Round a reported number to one decimal place."""
    return round(value, 1)


if __name__ == "__main__":
    sys.exit(main())
