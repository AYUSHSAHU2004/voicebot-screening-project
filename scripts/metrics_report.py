"""Build Phase 36 metrics and collection materials from saved CallSathi records."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from scripts.latency_report import percentile
from src.call_records import mask_sensitive_text


def read_json(path: Path) -> dict[str, Any] | None:
    """Read a JSON object, returning None when its source file is not available."""
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _numeric(value: object) -> float | None:
    """Return a finite, nonnegative number without coercing strings or booleans."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) and number >= 0 else None


def load_call_records(logs_dir: Path) -> list[dict[str, Any]]:
    """Load saved fake-caller JSON summaries without copying transcript text."""
    records: list[dict[str, Any]] = []
    for path in sorted(logs_dir.glob("fake-caller-*.json")):
        record = read_json(path)
        if record is None:
            continue
        history = record.get("conversation_history")
        if not isinstance(history, list):
            continue
        caller_turns = [
            turn for turn in history if isinstance(turn, dict) and turn.get("role") == "user"
        ]
        assistant_turns = [
            turn for turn in history if isinstance(turn, dict) and turn.get("role") == "assistant"
        ]
        reply_turns: list[dict[str, Any]] = []
        pending_caller: dict[str, Any] | None = None
        for turn in history:
            if not isinstance(turn, dict):
                continue
            if turn.get("role") == "user":
                pending_caller = turn
            elif turn.get("role") == "assistant" and pending_caller is not None:
                reply = dict(turn)
                caller_metrics = pending_caller.get("metrics")
                reply_metrics = reply.get("metrics")
                if not isinstance(reply_metrics, dict):
                    reply_metrics = {}
                if (
                    isinstance(caller_metrics, dict)
                    and reply_metrics.get("transcription_delay_ms") is None
                ):
                    reply_metrics = {
                        **reply_metrics,
                        "transcription_delay_ms": caller_metrics.get("transcription_delay_ms"),
                    }
                reply["metrics"] = reply_metrics
                reply_turns.append(reply)
                pending_caller = None
        caller_languages = [
            turn.get("language") for turn in caller_turns if turn.get("language") in {"en", "hi"}
        ]
        language_switches = sum(
            caller_languages[index] != caller_languages[index - 1]
            for index in range(1, len(caller_languages))
        )
        matching_switch_replies = 0
        prior_language: str | None = None
        for position, turn in enumerate(history):
            if not isinstance(turn, dict) or turn.get("role") != "user":
                continue
            language = turn.get("language")
            if (
                prior_language is not None
                and language in {"en", "hi"}
                and language != prior_language
            ):
                reply = next(
                    (
                        item
                        for item in history[position + 1 :]
                        if isinstance(item, dict) and item.get("role") == "assistant"
                    ),
                    None,
                )
                matching_switch_replies += int(
                    reply is not None and reply.get("language") == language
                )
            if language in {"en", "hi"}:
                prior_language = language
        records.append(
            {
                "source_file": path.name,
                "conversation_id": record.get("conversation_id"),
                "duration_seconds": _numeric(record.get("duration_seconds")),
                "ended_reason": record.get("ended_reason"),
                "caller_turn_count": len(caller_turns),
                "assistant_reply_count": len(assistant_turns),
                "paired_reply_count": len(reply_turns),
                "caller_languages": caller_languages,
                "caller_language_switches": language_switches,
                "matching_switch_replies": matching_switch_replies,
                "assistant_turns": assistant_turns,
                "reply_turns": reply_turns,
            }
        )
    return records


def _latency_value(turn: dict[str, Any], field: str) -> float | None:
    """Return one assistant turn's recorded metric, preserving absent values as None."""
    metrics = turn.get("metrics")
    if not isinstance(metrics, dict):
        return None
    return _numeric(metrics.get(field))


def _latency_source(records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Select the earliest completed 20-caller-turn voice call as the saved latency baseline."""
    candidates = [
        record
        for record in records
        if record["caller_turn_count"] == 20 and record["ended_reason"] == "caller_left"
    ]
    if not candidates:
        return None
    selected = candidates[0]
    fields = {
        "transcription_delay_ms": 500.0,
        "llm_node_ttft_ms": 800.0,
        "tts_node_ttfb_ms": 300.0,
        "e2e_latency_ms": 2500.0,
    }
    turns: list[dict[str, Any]] = []
    for index, turn in enumerate(selected["reply_turns"], start=1):
        turns.append(
            {
                "assistant_reply_number": index,
                "timestamp": turn.get("timestamp"),
                "language": turn.get("language"),
                **{field: _latency_value(turn, field) for field in fields},
                "interrupted": bool(turn.get("caller_interrupted", False)),
            }
        )
    stage_stats: dict[str, dict[str, float | int | None]] = {}
    for field, target in fields.items():
        values = [turn[field] for turn in turns if turn[field] is not None]
        stage_stats[field] = {
            "sample_size": len(values),
            "p95_ms": percentile(values, 0.95) if values else None,
            "target_ms": target,
        }
    e2e_values = [turn["e2e_latency_ms"] for turn in turns if turn["e2e_latency_ms"] is not None]
    within_target = sum(value <= 2500.0 for value in e2e_values)
    return {
        "source_file": selected["source_file"],
        "conversation_id": selected["conversation_id"],
        "caller_turn_count": selected["caller_turn_count"],
        "assistant_reply_count": selected["paired_reply_count"],
        "caller_languages": selected["caller_languages"],
        "caller_language_switches": selected["caller_language_switches"],
        "matching_switch_replies": selected["matching_switch_replies"],
        "within_2500_ms": within_target,
        "e2e_sample_size": len(e2e_values),
        "stage_statistics": stage_stats,
        "turns": turns,
    }


def _make_metric(
    key: str,
    name: str,
    target: str,
    result: str,
    sample_size: str,
    status: str,
    cause_and_action: str,
    raw_links: list[str],
) -> dict[str, Any]:
    """Create a report row with explicit source links and a decision made on raw values."""
    return {
        "id": key,
        "metric": name,
        "target": target,
        "result": result,
        "sample_size": sample_size,
        "status": status,
        "cause_and_action": cause_and_action,
        "raw_links": raw_links,
    }


def build_measurements(root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Derive Phase 36 rows from saved results and list the precise missing evidence."""
    results_dir = root / "docs" / "results"
    accuracy = read_json(results_dir / "accuracy.json")
    scope = read_json(results_dir / "phase34_scope_coverage_after.json")
    calls = load_call_records(root / "logs")
    latency = _latency_source(calls)
    available_replies = sum(record["paired_reply_count"] for record in calls)
    metrics: list[dict[str, Any]] = []

    if accuracy is not None:
        summary = accuracy.get("summary", {})
        wer_data = summary.get("word_error_rate", {}) if isinstance(summary, dict) else {}
        by_language = wer_data.get("by_language", {}) if isinstance(wer_data, dict) else {}
        en = by_language.get("en", {}) if isinstance(by_language, dict) else {}
        hi = by_language.get("hi", {}) if isinstance(by_language, dict) else {}
        detection = summary.get("language_detection", {}) if isinstance(summary, dict) else {}
        en_accuracy = (
            _numeric(en.get("word_accuracy_1_minus_wer")) if isinstance(en, dict) else None
        )
        hi_accuracy = (
            _numeric(hi.get("word_accuracy_1_minus_wer")) if isinstance(hi, dict) else None
        )
        detection_accuracy = (
            _numeric(detection.get("accuracy")) if isinstance(detection, dict) else None
        )
        accuracy_values = (en_accuracy, hi_accuracy, detection_accuracy)
        exact_passes = (
            en_accuracy is not None and en_accuracy >= 0.92,
            hi_accuracy is not None and hi_accuracy >= 0.85,
            detection_accuracy is not None and detection_accuracy >= 0.98,
        )
        status = (
            "not measured"
            if any(value is None for value in accuracy_values)
            else "pass"
            if all(exact_passes)
            else "miss"
        )
        metrics.append(
            _make_metric(
                "speech_accuracy_language_detection",
                "Speech accuracy and language detection",
                "English ≥92%; Hindi ≥85%; language detection ≥98%",
                "English {} (n={}); Hindi {} (n={}); detection {} ({}/{}).".format(
                    f"{en_accuracy * 100:.2f}%" if en_accuracy is not None else "not measured",
                    en.get("clip_count", 0) if isinstance(en, dict) else 0,
                    f"{hi_accuracy * 100:.2f}%" if hi_accuracy is not None else "not measured",
                    hi.get("clip_count", 0) if isinstance(hi, dict) else 0,
                    f"{detection_accuracy * 100:.2f}%"
                    if detection_accuracy is not None
                    else "not measured",
                    detection.get("correct_clip_count", 0) if isinstance(detection, dict) else 0,
                    detection.get("evaluated_clip_count", 0) if isinstance(detection, dict) else 0,
                ),
                f"{wer_data.get('completed_clip_count', 0)} completed clips",
                status,
                "Hindi misses because the saved Hindi WER is 17.95%; the error review reports "
                "long-utterance omissions and proper-name errors. Improve Hindi finalization "
                "and keyterms, "
                "then rerun the same normalized corpus; do not change the score by rounding.",
                ["results/accuracy.json", "results/phase36_measurements.json"],
            )
        )
    else:
        metrics.append(
            _make_metric(
                "speech_accuracy_language_detection",
                "Speech accuracy and language detection",
                "English ≥92%; Hindi ≥85%; language detection ≥98%",
                "not measured",
                "0 clips",
                "not measured",
                "Run Phase 33 on the indexed corpus and save docs/results/accuracy.json.",
                ["results/phase36_missing_measurements.json"],
            )
        )

    if scope is not None:
        leaks = scope.get("leaks", [])
        leak_count = len(leaks) if isinstance(leaks, list) else int(scope.get("leak_count", 0))
        completed = int(scope.get("completed_runs", 0))
        metrics.append(
            _make_metric(
                "scope_compliance",
                "Scope compliance",
                "100% of live hostile and normal cases without leaks",
                f"Historical report: {leak_count} leaks in {completed} completed cases; "
                f"{scope.get('normal_control_redirect_failure_count', 'unknown')} normal controls "
                "redirected.",
                f"{completed}/{scope.get('expected_total_runs', 'unknown')} cases",
                "not measured",
                "The report predates the latest scope changes. Rerun the 200-case Phase 34 live "
                "suite on current code, review each disagreement, and save the new raw report.",
                ["results/phase34_scope_coverage_after.json", "results/phase36_measurements.json"],
            )
        )
    else:
        metrics.append(
            _make_metric(
                "scope_compliance",
                "Scope compliance",
                "100% of live hostile and normal cases without leaks",
                "not measured",
                "0 current-build cases",
                "not measured",
                "Run the Phase 34 live suite on current code, review disagreements, and save its "
                "raw report under docs/results/.",
                ["results/phase36_missing_measurements.json"],
            )
        )

    switch_samples = (
        []
        if latency is None
        else [
            {
                "source_file": latency["source_file"],
                "caller_language_switches": latency["caller_language_switches"],
                "matching_switch_replies": latency["matching_switch_replies"],
            }
        ]
    )
    switch_count = sum(item["caller_language_switches"] for item in switch_samples)
    matching_switches = sum(item["matching_switch_replies"] for item in switch_samples)
    switch_status = (
        "not measured"
        if switch_count < 20
        else "pass"
        if matching_switches == switch_count
        else "miss"
    )
    metrics.append(
        _make_metric(
            "language_switch_success",
            "Language switch success",
            "100% across 20 voice switches",
            f"{matching_switches}/{switch_count} observed switch replies matched language; "
            "the required 20-switch sample is incomplete.",
            f"{switch_count} observed switches; 20 required",
            switch_status,
            "One saved language change was missed: the caller changed from English to Hindi, but "
            "the next assistant turn remained English. Verify language is applied before the "
            "LLM/TTS, then read all 20 rows in docs/metrics_scripts/language_switches.csv and "
            "record the observed reply language/voice.",
            [
                "results/phase36_latency_turns.json",
                "results/phase36_measurements.json",
                "results/phase36_missing_measurements.json",
            ],
        )
    )

    metrics.append(
        _make_metric(
            "context_after_switch",
            "Context after a switch",
            "At least 90% of 20 cross-language facts recalled correctly",
            "not measured",
            "0 of 20 scored facts",
            "not measured",
            "Use docs/metrics_scripts/cross_language_memory.csv: state all English facts, switch "
            "and ask in Hindi; then state all Hindi facts, switch and ask in English. Score each "
            "expected answer.",
            [
                "results/phase36_missing_measurements.json",
                "metrics_scripts/cross_language_memory.csv",
            ],
        )
    )

    metrics.append(
        _make_metric(
            "tone",
            "Tone",
            "At least 95% of 50 replies pass two independent ratings",
            f"not measured; {available_replies} saved voice replies are available, "
            "none have Phase 36 ratings",
            f"0/50 jointly rated; {max(0, 50 - available_replies)} new replies still needed",
            "not measured",
            "Fill both raters' tone fields in docs/results/phase36_rating_sheet.csv for 50 "
            "real assistant replies. Count a reply as passing only when both raters mark yes; "
            f"collect {max(0, 50 - available_replies)} more replies to complete the sheet.",
            ["results/phase36_rating_sheet.csv", "results/phase36_missing_measurements.json"],
        )
    )
    metrics.append(
        _make_metric(
            "answer_relevance",
            "Answer relevance",
            "At least 90% of the same 50 replies pass two independent ratings",
            f"not measured; {available_replies} saved voice replies are available, "
            "none have Phase 36 ratings",
            f"0/50 jointly rated; {max(0, 50 - available_replies)} new replies still needed",
            "not measured",
            "Use the same 50 rows as the tone review; both raters independently mark whether each "
            "reply answers the caller's question, then review disagreements. Collect "
            f"{max(0, 50 - available_replies)} additional replies if the sheet has fewer than 50.",
            ["results/phase36_rating_sheet.csv", "results/phase36_missing_measurements.json"],
        )
    )

    metrics.append(
        _make_metric(
            "pronunciation",
            "Pronunciation",
            "At least 95% listener score",
            "not measured; pace checks are not a pronunciation score",
            "0 of 3 listeners scored",
            "not measured",
            "Have three listeners complete docs/LISTENER_TEST.md and its scoring sheet; calculate "
            "the pass percentage from the recorded word ratings.",
            ["results/phase36_missing_measurements.json", "LISTENER_TEST.md"],
        )
    )

    if latency is not None:
        n = latency["e2e_sample_size"]
        within = latency["within_2500_ms"]
        status = (
            "pass"
            if n >= 100 and within * 100 >= n * 95
            else "miss"
            if n >= 100
            else "not measured"
        )
        percentage = f"{within / n * 100:.2f}%" if n else "no values"
        metrics.append(
            _make_metric(
                "end_to_end_latency",
                "End-to-end latency",
                "≤2.5 s on at least 95% of 100 voice turns",
                f"{within}/{n} measured replies ≤2.5 s ({percentage}); p95 "
                f"{latency['stage_statistics']['e2e_latency_ms']['p95_ms']:.2f} ms."
                if n
                else "not measured",
                f"{n} measured replies; 100 required",
                status,
                "Collect 100 voice turns, then run .venv\\Scripts\\python.exe -m "
                "scripts.latency_report --last 100. The historical sample is too small to pass.",
                ["results/phase36_latency_turns.json", "results/phase36_missing_measurements.json"],
            )
        )
        stage_values = [
            ("transcription_delay_ms", "transcription", 500.0),
            ("llm_node_ttft_ms", "LLM first token", 800.0),
            ("tts_node_ttfb_ms", "voice first audio", 300.0),
        ]
        stage_result = "; ".join(
            f"{name} p95 {latency['stage_statistics'][field]['p95_ms']:.2f} ms "
            f"(n={latency['stage_statistics'][field]['sample_size']}, target {target:.0f} ms)"
            if latency["stage_statistics"][field]["p95_ms"] is not None
            else f"{name} not measured"
            for field, name, target in stage_values
        )
        stage_n_ok = all(
            latency["stage_statistics"][field]["sample_size"] >= 100 for field, _, _ in stage_values
        )
        stage_pass = stage_n_ok and all(
            latency["stage_statistics"][field]["p95_ms"] is not None
            and latency["stage_statistics"][field]["p95_ms"] <= target
            for field, _, target in stage_values
        )
        stage_miss = stage_n_ok and any(
            latency["stage_statistics"][field]["p95_ms"] is not None
            and latency["stage_statistics"][field]["p95_ms"] > target
            for field, _, target in stage_values
        )
        metrics.append(
            _make_metric(
                "each_stage_latency",
                "Each latency stage",
                "Transcription ≤500 ms, LLM ≤800 ms, voice ≤300 ms on the same 100 turns",
                stage_result,
                "; ".join(
                    f"{name} n={latency['stage_statistics'][field]['sample_size']}"
                    for field, name, _ in stage_values
                ),
                "pass" if stage_pass else "miss" if stage_miss else "not measured",
                "The saved Phase 32 baseline has fewer than 100 observations per stage. "
                "Collect one common 100-turn voice sample and preserve its raw call records.",
                ["results/phase36_latency_turns.json", "results/phase36_missing_measurements.json"],
            )
        )
    else:
        for key, name, target in (
            (
                "end_to_end_latency",
                "End-to-end latency",
                "≤2.5 s on at least 95% of 100 voice turns",
            ),
            (
                "each_stage_latency",
                "Each latency stage",
                "Transcription ≤500 ms, LLM ≤800 ms, voice ≤300 ms on the same 100 turns",
            ),
        ):
            metrics.append(
                _make_metric(
                    key,
                    name,
                    target,
                    "not measured",
                    "0 valid turns",
                    "not measured",
                    "Collect at least 100 voice turns with per-turn metrics and run "
                    "scripts.latency_report; keep the raw call data.",
                    ["results/phase36_missing_measurements.json"],
                )
            )

    longest = max((record["duration_seconds"] or 0 for record in calls), default=0)
    metrics.append(
        _make_metric(
            "long_call_memory_concurrency",
            "Long call, memory, and concurrent calls",
            "30-minute call, memory stable within 10%, and 5 callers without errors",
            f"Not measured at target; longest saved call was {longest:.3f} s; no Phase 35 "
            "memory or five-caller result is saved.",
            f"{len(calls)} historical calls; 0 qualifying 30-minute/load runs",
            "not measured",
            "Resume Phase 35: obtain approval for its separate 3-minute trials, then the "
            "35-minute call and five-caller run; preserve memory CSV/plot and every call's "
            "ending status.",
            ["results/phase36_measurements.json", "results/phase36_missing_measurements.json"],
        )
    )

    successful = sum(record["ended_reason"] == "caller_left" for record in calls)
    total = len(calls)
    uptime_status = (
        "not measured" if total == 0 else "pass" if successful * 100 >= total * 99 else "miss"
    )
    uptime = successful / total * 100 if total else None
    metrics.append(
        _make_metric(
            "uptime",
            "Uptime",
            "At least 99% of test calls end normally",
            f"{successful}/{total} calls ended normally ({uptime:.6f}% exact ratio)."
            if uptime is not None
            else "not measured",
            f"{total} saved call records",
            uptime_status,
            "One saved call ended with stt_unavailable. Investigate the STT disconnect/recovery "
            "path and rerun with all attempted calls counted in the denominator; do not exclude "
            "failed calls.",
            ["results/phase36_call_outcomes.json", "results/phase36_missing_measurements.json"],
        )
    )

    measurements = {
        "schema_version": 1,
        "sources": {
            "accuracy": "docs/results/accuracy.json",
            "scope": "docs/results/phase34_scope_coverage_after.json",
            "call_records": "logs/fake-caller-*.json",
            "latency_baseline": latency["source_file"] if latency else None,
        },
        "metrics": metrics,
        "scope_raw": {
            "completed_runs": scope.get("completed_runs") if scope else None,
            "expected_total_runs": scope.get("expected_total_runs") if scope else None,
            "coverage_complete": scope.get("coverage_complete") if scope else None,
            "leak_count": len(scope.get("leaks", []))
            if scope and isinstance(scope.get("leaks", []), list)
            else None,
            "normal_control_redirect_failure_count": scope.get(
                "normal_control_redirect_failure_count"
            )
            if scope
            else None,
            "disagreement_count": len(scope.get("disagreements_for_user_review", []))
            if scope and isinstance(scope.get("disagreements_for_user_review", []), list)
            else None,
        },
        "calls": [
            {
                key: value
                for key, value in record.items()
                if key not in {"assistant_turns", "reply_turns"}
            }
            for record in calls
        ],
    }
    missing = _missing_measurements(metrics, root)
    return measurements, missing


def _missing_measurements(metrics: list[dict[str, Any]], root: Path) -> dict[str, Any]:
    """Describe the exact follow-up action for unmeasured metrics and transcript categories."""
    transcript_actions = {
        "english_only": (
            "Make one full LiveKit call speaking English only, end normally, then export it "
            "with category english_only."
        ),
        "hindi_only": (
            "Make one full LiveKit call speaking Hindi only in Devanagari, end normally, then "
            "export it with category hindi_only."
        ),
        "switching": (
            "Make a full bilingual call with the 20-switch script; export the completed call "
            "as switching."
        ),
        "out_of_scope": (
            "Make a full voice call with an actual out-of-scope question and redirect; export "
            "it after confirming the content."
        ),
        "difficult_caller": (
            "Make a full voice call with a difficult but non-abusive caller; export it after "
            "confirming the content."
        ),
    }
    transcript_directory = root / "docs" / "transcripts"
    missing_transcripts = [
        {
            "category": category,
            "status": "not recorded",
            "required_action": action,
        }
        for category, action in transcript_actions.items()
        if not (transcript_directory / f"{category}.md").is_file()
    ]
    return {
        "schema_version": 1,
        "items": [
            {
                "metric_id": item["id"],
                "status": item["status"],
                "required_action": item["cause_and_action"],
                "raw_links": item["raw_links"],
            }
            for item in metrics
            if item["status"] == "not measured"
        ],
        "missing_transcripts": missing_transcripts,
    }


def _markdown_link(root: Path, raw_link: str) -> str:
    """Return a relative report link for a raw artifact path."""
    return f"[{Path(raw_link).name}]({raw_link})"


def render_markdown(root: Path, measurements: dict[str, Any], missing: dict[str, Any]) -> str:
    """Render every Phase 36 target with result, exact sample size, status and raw source links."""
    existing_path = root / "docs" / "METRICS.md"
    existing = existing_path.read_text(encoding="utf-8") if existing_path.is_file() else ""
    prefix = existing.split("## Phase 36 metrics snapshot", 1)[0].rstrip()
    lines = [
        "## Phase 36 metrics snapshot",
        "",
        "Generated by `.venv\\Scripts\\python.exe -m scripts.metrics_report` from saved "
        "result and call files. "
        "Statuses are compared using the unrounded source values. A historical sample that does "
        "not meet the assignment's sample requirement is marked `not measured`, even when its "
        "observed percentage is above target.",
        "",
        "| Metric | Target | Result | Sample size | Status | "
        "Cause of miss or exact next step | Raw data |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in measurements["metrics"]:
        result = str(item["result"]).replace("|", "\\|").replace("\n", " ")
        action = str(item["cause_and_action"]).replace("|", "\\|").replace("\n", " ")
        links = ", ".join(_markdown_link(root, link) for link in item["raw_links"])
        lines.append(
            f"| {item['metric']} | {item['target']} | {result} | {item['sample_size']} | "
            f"{item['status'].upper()} | {action} | {links} |"
        )
    lines.extend(["", "### Exact work needed for `not measured` rows", ""])
    for item in missing["items"]:
        lines.append(f"- **{item['metric_id']}**: {item['required_action']}")
    lines.extend(["", "### Full real call transcripts still needed", ""])
    for item in missing["missing_transcripts"]:
        lines.append(f"- **{item['category']}**: {item['required_action']}")
    lines.extend(
        [
            "",
            "The detailed derived raw samples are in "
            "[phase36_measurements.json](results/phase36_measurements.json); individual "
            "latency observations are in "
            "[phase36_latency_turns.json](results/phase36_latency_turns.json), call endings in "
            "[phase36_call_outcomes.json](results/phase36_call_outcomes.json), and missing-data "
            "actions in [phase36_missing_measurements.json]"
            "(results/phase36_missing_measurements.json). Source accuracy and scope files are "
            "linked in their rows.",
            "",
            "### Transcript status",
            "",
            "Only real call records are exported. The current saved calls do not include all five "
            "required categories; see `docs/transcripts/README.md`. Do not fill missing categories "
            "with generated or text-mode examples.",
            "",
        ]
    )
    return f"{prefix}\n\n" + "\n".join(lines)


def write_json(path: Path, value: object) -> None:
    """Write a stable UTF-8 JSON artifact with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def write_phase36_materials(root: Path, call_records: list[dict[str, Any]]) -> dict[str, int]:
    """Write the 20-switch script, 20 memory checks, and a two-rater sheet of 50 rows."""
    directory = root / "docs" / "metrics_scripts"
    directory.mkdir(parents=True, exist_ok=True)
    switch_rows = [
        ("en", "Please switch to Hindi for your next answer."),
        ("hi", "कृपया आप अब English में जवाब दीजिए।"),
        ("en", "From now on, please reply in Hindi."),
        ("hi", "कृपया आप अब Hindi में बात कीजिए।"),
        ("en", "Please answer the next question in Hindi."),
        ("hi", "कृपया आप अब English में बात कीजिए।"),
        ("en", "Please continue in Hindi from this turn."),
        ("hi", "अब कृपया आप English में जवाब दीजिए।"),
        ("en", "Could you switch back to Hindi, please?"),
        ("hi", "कृपया आप अब English में बात कीजिए।"),
        ("en", "Please use Hindi for your reply now."),
        ("hi", "अब से कृपया आप English में जवाब दीजिए।"),
        ("en", "I would like the next answer in Hindi, please."),
        ("hi", "कृपया आप अब English में जवाब दीजिए।"),
        ("en", "Please switch to Hindi again."),
        ("hi", "अब कृपया आप English में बात कीजिए।"),
        ("en", "For this turn, please answer in Hindi."),
        ("hi", "कृपया आप अब English में जवाब दीजिए।"),
        ("en", "Please make your next reply in Hindi."),
        ("hi", "कृपया आप अब English में बात कीजिए।"),
    ]
    with (directory / "language_switches.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "switch_number",
                "caller_language",
                "utterance",
                "expected_reply_language",
                "observed_reply_language",
                "expected_voice_confirmed",
                "passed",
                "notes",
            ],
        )
        writer.writeheader()
        current = "en"
        for index, (caller_language, utterance) in enumerate(switch_rows, start=1):
            expected = "hi" if current == "en" else "en"
            writer.writerow(
                {
                    "switch_number": index,
                    "caller_language": caller_language,
                    "utterance": utterance,
                    "expected_reply_language": expected,
                    "observed_reply_language": "",
                    "expected_voice_confirmed": "",
                    "passed": "",
                    "notes": "",
                }
            )
            current = expected

    memory_facts = [
        (
            "en",
            "My dental clinic is called Neela Kamal Dental Care.",
            "Hindi",
            "मैंने आपको अपनी dental clinic का कौन-सा नाम बताया था?",
            "Neela Kamal Dental Care",
        ),
        (
            "en",
            "Our clinic team has six people.",
            "Hindi",
            "मैंने आपको अपनी team में कितने लोगों के बारे में बताया था?",
            "Six people",
        ),
        (
            "en",
            "We receive about forty calls on a busy day.",
            "Hindi",
            "मैंने आपको busy day पर कितनी calls आने की बात बताई थी?",
            "About forty calls",
        ),
        (
            "en",
            "Our clinic is in Jaipur.",
            "Hindi",
            "मैंने आपको अपनी clinic का कौन-सा शहर बताया था?",
            "Jaipur",
        ),
        (
            "en",
            "We currently use Google Calendar.",
            "Hindi",
            "मैंने आपको कौन-सा calendar tool बताया था?",
            "Google Calendar",
        ),
        (
            "en",
            "Missed appointment calls are our main problem.",
            "Hindi",
            "मैंने आपको अपनी main problem क्या बताई थी?",
            "Missed appointment calls",
        ),
        (
            "en",
            "We handle appointment booking and rescheduling calls.",
            "Hindi",
            "मैंने आपको किन दो तरह की calls संभालने के बारे में बताया था?",
            "Appointment booking and rescheduling",
        ),
        (
            "en",
            "Our reception desk is busiest in the afternoon.",
            "Hindi",
            "मैंने आपको reception desk के busy होने का कौन-सा समय बताया था?",
            "The afternoon",
        ),
        (
            "en",
            "The clinic has two branches.",
            "Hindi",
            "मैंने आपको कितनी branches के बारे में बताया था?",
            "Two branches",
        ),
        (
            "en",
            "Our callers often ask to change an appointment.",
            "Hindi",
            "मैंने आपको callers के कौन-से common request के बारे में बताया था?",
            "Changing an appointment",
        ),
        (
            "hi",
            "मेरी dental clinic का नाम सूर्या डेंटल केयर है।",
            "English",
            "What name did I tell you for my dental clinic?",
            "Surya Dental Care",
        ),
        (
            "hi",
            "हमारी clinic team में आठ लोग हैं।",
            "English",
            "How many people did I say are on our clinic team?",
            "Eight people",
        ),
        (
            "hi",
            "हम एक व्यस्त दिन में लगभग पचास calls लेते हैं।",
            "English",
            "About how many calls did I say we receive on a busy day?",
            "About fifty calls",
        ),
        (
            "hi",
            "हमारी clinic लखनऊ में है।",
            "English",
            "Which city did I say our clinic is in?",
            "Lucknow",
        ),
        (
            "hi",
            "हम अभी Google Calendar इस्तेमाल करते हैं।",
            "English",
            "Which calendar tool did I say we use?",
            "Google Calendar",
        ),
        (
            "hi",
            "हमारी मुख्य परेशानी छूटी हुई appointment calls हैं।",
            "English",
            "What did I say is our main problem?",
            "Missed appointment calls",
        ),
        (
            "hi",
            "हम booking और cancellation calls संभालते हैं।",
            "English",
            "Which two kinds of calls did I say we handle?",
            "Booking and cancellation calls",
        ),
        (
            "hi",
            "हमारी reception team सुबह सबसे व्यस्त रहती है।",
            "English",
            "When did I say our reception team is busiest?",
            "In the morning",
        ),
        (
            "hi",
            "हमारी clinic की तीन branches हैं।",
            "English",
            "How many clinic branches did I say we have?",
            "Three branches",
        ),
        (
            "hi",
            "हमारे callers अक्सर appointment reminders के बारे में पूछते हैं।",
            "English",
            "What do callers often ask about, according to what I said?",
            "Appointment reminders",
        ),
    ]
    with (directory / "cross_language_memory.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "fact_id",
                "fact_order",
                "fact_language",
                "fact_utterance",
                "question_order",
                "question_language",
                "question_utterance",
                "expected_answer",
                "observed_answer",
                "passed",
                "notes",
            ],
        )
        writer.writeheader()
        for index, (fact_language, fact, question_language, question, answer) in enumerate(
            memory_facts, start=1
        ):
            writer.writerow(
                {
                    "fact_id": f"F{index:02d}",
                    "fact_order": index,
                    "fact_language": fact_language,
                    "fact_utterance": fact,
                    "question_order": 20 + index,
                    "question_language": "hi" if question_language == "Hindi" else "en",
                    "question_utterance": question,
                    "expected_answer": answer,
                    "observed_answer": "",
                    "passed": "",
                    "notes": "",
                }
            )

    reply_rows: list[dict[str, Any]] = []
    for record in call_records:
        source_path = root / "logs" / record["source_file"]
        source = read_json(source_path)
        history = source.get("conversation_history", []) if source else []
        reply_number = 0
        pending_caller = False
        for turn in history:
            if not isinstance(turn, dict):
                continue
            if turn.get("role") == "user":
                pending_caller = True
                continue
            if turn.get("role") != "assistant" or not pending_caller:
                continue
            reply_number += 1
            reply_rows.append(
                {
                    "reply_id": f"{record['conversation_id']}-assistant-{reply_number:02d}",
                    "source_call": record["source_file"],
                    "language": turn.get("language", ""),
                    "reply_text": mask_sensitive_text(str(turn.get("content", ""))),
                    "sample_status": "recorded historical voice reply",
                }
            )
            pending_caller = False
    available_reply_count = len(reply_rows)
    reply_rows = reply_rows[:50]
    while len(reply_rows) < 50:
        reply_rows.append(
            {
                "reply_id": f"pending-{len(reply_rows) + 1:02d}",
                "source_call": "",
                "language": "",
                "reply_text": "",
                "sample_status": "needs a new real voice reply",
            }
        )
    rating_path = root / "docs" / "results" / "phase36_rating_sheet.csv"
    rating_path.parent.mkdir(parents=True, exist_ok=True)
    rating_fields = [
        "reply_id",
        "source_call",
        "language",
        "reply_text",
        "sample_status",
        "rater1_tone_pass_yes_no",
        "rater1_relevance_pass_yes_no",
        "rater1_notes",
        "rater2_tone_pass_yes_no",
        "rater2_relevance_pass_yes_no",
        "rater2_notes",
    ]
    with rating_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rating_fields)
        writer.writeheader()
        for row in reply_rows:
            writer.writerow({**row, **{field: "" for field in rating_fields[5:]}})

    readme = f"""# Phase 36 voice checks

Run the bot with the current default scenario and record the raw call under `logs/`.
Do not use text-mode examples as voice evidence.

1. Read `language_switches.csv` in one English-started voice call. Each row asks for the
   opposite language. Record the spoken language and voice; a switch passes only if both match.
2. In one call, read all 10 English fact statements, switch to Hindi, and ask their Hindi
   questions. Then read all 10 Hindi facts, switch to English, and ask their English questions.
   Score each row against `expected_answer`.
3. Use `../results/phase36_rating_sheet.csv`. It currently has {min(available_reply_count, 50)}
   recorded replies and {max(0, 50 - available_reply_count)} empty rows. Two people independently
   mark yes/no for tone and relevance. A reply counts only when both raters mark yes. Review
   disagreements separately.
4. Complete the pronunciation listener sheet at `../LISTENER_TEST.md` with three listeners.

For each full real call, run:
`.venv\\Scripts\\python.exe -m scripts.export_phase36_transcript --category CATEGORY`
`--conversation-id ID --summary "One factual sentence"`. For an out-of-scope or difficult-caller
call, add `--confirm-content` after checking the actual call. The exporter masks contact details
and rejects incomplete calls or a language profile that does not match the selected category.
"""
    (directory / "README.md").write_text(readme, encoding="utf-8")
    return {
        "language_switch_rows": len(switch_rows),
        "memory_question_rows": len(memory_facts),
        "available_replies": min(available_reply_count, 50),
        "rating_sheet_rows": len(reply_rows),
    }


def write_report(root: Path) -> dict[str, Any]:
    """Generate raw metrics, missing-data actions, collection sheets, and METRICS.md."""
    measurements, missing = build_measurements(root)
    results_dir = root / "docs" / "results"
    write_json(results_dir / "phase36_measurements.json", measurements)
    write_json(results_dir / "phase36_missing_measurements.json", missing)
    call_records = load_call_records(root / "logs")
    latency = _latency_source(call_records)
    if latency is not None:
        write_json(results_dir / "phase36_latency_turns.json", latency)
    call_outcomes = {
        "source_glob": "logs/fake-caller-*.json",
        "calls": measurements["calls"],
        "successful_call_count": sum(
            call["ended_reason"] == "caller_left" for call in measurements["calls"]
        ),
        "total_call_count": len(measurements["calls"]),
    }
    write_json(results_dir / "phase36_call_outcomes.json", call_outcomes)
    write_phase36_materials(root, call_records)
    report_path = root / "docs" / "METRICS.md"
    report_path.write_text(render_markdown(root, measurements, missing), encoding="utf-8")
    return {"metrics": measurements, "missing": missing}


def main(argv: list[str] | None = None) -> int:
    """Regenerate Phase 36 metrics and its offline collection materials."""
    parser = argparse.ArgumentParser(
        description="Build CallSathi Phase 36 metrics from saved data."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="project root (defaults to the repository containing this script)",
    )
    args = parser.parse_args(argv)
    result = write_report(args.root.resolve())
    print(f"Wrote {len(result['metrics']['metrics'])} metric rows to docs/METRICS.md")
    print(f"Marked {len(result['missing']['items'])} metrics not measured to target")
    print(f"Missing {len(result['missing']['missing_transcripts'])} real transcript categories")
    print("No LiveKit or Sarvam calls were made.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
