"""Run five staggered, concurrent Phase 33 audio calls and report latency and errors per call."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from scripts.fake_caller import (
    ROOT,
    _start_agent,
    estimate_phase35_cost,
    print_phase35_estimate,
    run_phase35_caller,
    stop_agent,
    wait_for_worker,
    write_phase35_result,
)

CALLER_PROFILES = ("en", "hi", "mixed", "en", "hi")
START_SPACING_SECONDS = 2.0
DEFAULT_DURATION_MINUTES = 5.0


async def run_five_callers(
    process: subprocess.Popen[bytes],
    agent_log_path: Path,
    settings: Any,
    run_id: str,
    duration_seconds: float,
) -> list[dict[str, Any]]:
    """Start five caller rooms two seconds apart and collect their independent call results."""
    await wait_for_worker(process, agent_log_path)

    async def start_caller(index: int, profile: str) -> dict[str, Any]:
        """Wait for this caller's stagger, play its assigned language clips, and collect metrics."""
        await asyncio.sleep((index - 1) * START_SPACING_SECONDS)
        languages = ("en", "hi") if profile == "mixed" else (profile,)
        try:
            result = await run_phase35_caller(
                process,
                agent_log_path,
                settings,
                run_id,
                index,
                duration_seconds,
                languages=languages,
            )
        except Exception as exc:
            result = {
                "caller_id": f"phase35-{run_id}-{index:02d}",
                "sent_turns": 0,
                "recorded_caller_turns": 0,
                "recorded_assistant_replies": 0,
                "latency_count": 0,
                "latency_median_ms": None,
                "latency_p95_ms": None,
                "reply_timeouts": [],
                "errors": [{"error": type(exc).__name__}],
                "ended_reason": "connection_error",
                "ended_normally": False,
            }
        result["caller_number"] = index
        result["primary_language"] = profile
        result["start_offset_seconds"] = (index - 1) * START_SPACING_SECONDS
        result["passed"] = bool(
            result.get("ended_normally")
            and result.get("recorded_caller_turns", 0) > 0
            and result.get("recorded_assistant_replies", 0) > 0
            and not result.get("errors")
        )
        return result

    return list(
        await asyncio.gather(
            *(start_caller(index, profile) for index, profile in enumerate(CALLER_PROFILES, 1))
        )
    )


def write_latency_csv(path: Path, calls: list[dict[str, Any]]) -> None:
    """Write the latency, turn counts and error status for each concurrent caller to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "caller_number",
        "primary_language",
        "start_offset_seconds",
        "duration_seconds",
        "sent_turns",
        "recorded_caller_turns",
        "recorded_assistant_replies",
        "latency_count",
        "latency_median_ms",
        "latency_p95_ms",
        "reply_timeouts",
        "errors",
        "ended_reason",
        "passed",
    )
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for call in calls:
            row = {key: call.get(key) for key in fields}
            row["reply_timeouts"] = json.dumps(call.get("reply_timeouts", []))
            row["errors"] = json.dumps(call.get("errors", []), ensure_ascii=False)
            writer.writerow(row)


def main(argv: list[str] | None = None) -> int:
    """Print the five-caller estimate and run only after explicit approval."""
    parser = argparse.ArgumentParser(description="Run the Phase 35 concurrent call test.")
    parser.add_argument("--duration-minutes", type=float, default=DEFAULT_DURATION_MINUTES)
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--approve-live-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        estimate = estimate_phase35_cost(args.duration_minutes, callers=len(CALLER_PROFILES))
    except ValueError as exc:
        print(f"Invalid load-test duration: {exc}", file=sys.stderr)
        return 2
    print_phase35_estimate(estimate)
    print(
        "Load plan: five simultaneous rooms, callers start 2 seconds apart; "
        "profiles are English, Hindi, mixed, English and Hindi."
    )
    if args.estimate_only or not args.approve_live_run:
        if not args.estimate_only:
            print("Not run: wait for approval, then add --approve-live-run.")
        return 0

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:6]
    process: subprocess.Popen[bytes] | None = None
    try:
        process, agent_log_path, settings = _start_agent(
            run_id, start_language="en", stt_rotate_minutes=25
        )
        calls = asyncio.run(
            run_five_callers(
                process,
                agent_log_path,
                settings,
                run_id,
                args.duration_minutes * 60,
            )
        )
        csv_path = ROOT / "docs" / "results" / f"phase35_load_test_{run_id}.csv"
        write_latency_csv(csv_path, calls)
        result = {
            "run_id": run_id,
            "duration_minutes_per_call": args.duration_minutes,
            "caller_start_spacing_seconds": START_SPACING_SECONDS,
            "max_concurrent_callers": len(CALLER_PROFILES),
            "estimated_sarvam_inr": round(estimate.sarvam_total_inr, 2),
            "livekit_estimate": {
                "agent_session_minutes": estimate.livekit_agent_session_minutes,
                "caller_participant_minutes": estimate.livekit_caller_participant_minutes,
                "total_connected_participant_minutes": estimate.livekit_total_participant_minutes,
            },
            "passed_call_count": sum(call["passed"] for call in calls),
            "failed_call_count": sum(not call["passed"] for call in calls),
            "all_calls_passed": all(call["passed"] for call in calls),
            "latency_csv": str(csv_path.relative_to(ROOT)),
            "calls": calls,
        }
        saved = write_phase35_result("load_test", run_id, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print(f"Results saved to {saved.relative_to(ROOT)} and {csv_path.relative_to(ROOT)}.")
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        print(
            f"Load test failed: {type(exc).__name__}; no credentials were displayed.",
            file=sys.stderr,
        )
        return 1
    finally:
        if process is not None:
            stop_agent(process)
    return 0 if result.get("all_calls_passed") else 2


if __name__ == "__main__":
    raise SystemExit(main())
