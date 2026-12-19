"""Run one timed Phase 33 clip call and sample the LiveKit agent process tree."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psutil

from scripts.fake_caller import (
    ROOT,
    _read_records,
    _start_agent,
    estimate_phase35_cost,
    print_phase35_estimate,
    run_phase35_caller,
    stop_agent,
    write_phase35_result,
)


def sample_process_tree(agent_pid: int) -> dict[str, Any]:
    """Read RSS from the active agent process and its descendants, not this sampler process."""
    root = psutil.Process(agent_pid)
    parent_rss = root.memory_info().rss
    descendants = root.children(recursive=True)
    worker_rows: list[tuple[int, int]] = []
    for child in descendants:
        try:
            worker_rows.append((child.pid, child.memory_info().rss))
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    if not worker_rows:
        worker_rows.append((root.pid, parent_rss))
    return {
        "sampled_at": datetime.now(UTC).isoformat(),
        "agent_pid": root.pid,
        "worker_pids": ",".join(str(pid) for pid, _ in worker_rows),
        "worker_rss_bytes": sum(rss for _, rss in worker_rows),
        "parent_rss_bytes": parent_rss,
        "process_tree_rss_bytes": parent_rss
        + sum(rss for pid, rss in worker_rows if pid != root.pid),
    }


async def collect_memory_samples(
    agent_pid: int,
    destination: Path,
    stop_event: asyncio.Event,
    sample_interval_seconds: float,
) -> list[dict[str, Any]]:
    """Append a timestamped process-tree RSS sample at each interval and flush it to CSV."""
    if sample_interval_seconds <= 0:
        raise ValueError("sample_interval_seconds must be positive")
    destination.parent.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    started = time.monotonic()
    fields = (
        "sampled_at",
        "elapsed_seconds",
        "agent_pid",
        "worker_pids",
        "worker_rss_bytes",
        "parent_rss_bytes",
        "process_tree_rss_bytes",
    )
    with destination.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        while True:
            row = sample_process_tree(agent_pid)
            row["elapsed_seconds"] = round(time.monotonic() - started, 2)
            writer.writerow(row)
            output.flush()
            samples.append(row)
            if stop_event.is_set():
                break
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=sample_interval_seconds)
            except TimeoutError:
                continue
    return samples


def assess_memory_stability(
    samples: list[dict[str, Any]], duration_seconds: float
) -> dict[str, Any]:
    """Compare every sample in the last ten minutes with the nearest minute-ten sample."""
    if duration_seconds < 30 * 60 or not samples:
        return {"evaluated": False, "passed": None, "reason": "trial shorter than 30 minutes"}
    baseline = min(
        samples,
        key=lambda row: abs(float(row["elapsed_seconds"]) - 10 * 60),
    )
    baseline_bytes = int(baseline["worker_rss_bytes"])
    if abs(float(baseline["elapsed_seconds"]) - 10 * 60) > 35 or baseline_bytes <= 0:
        return {"evaluated": True, "passed": False, "reason": "minute-ten sample missing"}
    final_window_start = duration_seconds - 10 * 60
    last_window = [row for row in samples if float(row["elapsed_seconds"]) >= final_window_start]
    if not last_window:
        return {"evaluated": True, "passed": False, "reason": "last-ten-minute samples missing"}
    deviations = [
        abs(int(row["worker_rss_bytes"]) - baseline_bytes) / baseline_bytes for row in last_window
    ]
    maximum = max(deviations)
    return {
        "evaluated": True,
        "passed": maximum <= 0.10,
        "baseline_minute": 10,
        "baseline_worker_rss_bytes": baseline_bytes,
        "last_window_start_seconds": final_window_start,
        "last_window_sample_count": len(last_window),
        "max_deviation_fraction": round(maximum, 5),
        "max_deviation_percent": round(maximum * 100, 2),
        "limit_percent": 10,
    }


def render_memory_svg(samples: list[dict[str, Any]], destination: Path) -> None:
    """Draw worker and full process-tree RSS series into a dependency-free SVG plot."""
    width, height = 960, 480
    left, right, top, bottom = 82, 24, 34, 64
    plot_width = width - left - right
    plot_height = height - top - bottom
    if not samples:
        raise ValueError("at least one memory sample is required to render the plot")
    elapsed = [float(row["elapsed_seconds"]) / 60 for row in samples]
    series = {
        "Agent process RSS": [int(row["worker_rss_bytes"]) / (1024 * 1024) for row in samples],
        "Process tree RSS": [int(row["process_tree_rss_bytes"]) / (1024 * 1024) for row in samples],
    }
    max_x = max(elapsed) or 1.0
    all_values = [value for values in series.values() for value in values]
    min_y = min(all_values)
    max_y = max(all_values)
    if max_y == min_y:
        max_y += 1.0
    padding = (max_y - min_y) * 0.08
    min_y = max(0.0, min_y - padding)
    max_y += padding

    def point(index: int, value: float) -> tuple[float, float]:
        """Map one sample to the SVG plot coordinates."""
        x = left + elapsed[index] / max_x * plot_width
        y = top + (max_y - value) / (max_y - min_y) * plot_height
        return x, y

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="20" y="24" font-family="sans-serif" font-size="16">Phase 35 memory use</text>',
    ]
    for tick in range(5):
        y_value = min_y + (max_y - min_y) * tick / 4
        y = top + plot_height - plot_height * tick / 4
        lines.append(f'<path d="M {left} {y:.1f} H {width - right}" stroke="#dddddd"/>')
        lines.append(
            f'<text x="{left - 9}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="12">{y_value:.1f} MB</text>'
        )
    lines.append(f'<path d="M {left} {top} V {top + plot_height}" stroke="#333333"/>')
    lines.append(f'<path d="M {left} {top + plot_height} H {width - right}" stroke="#333333"/>')
    for name, values, color in (
        ("Agent process RSS", series["Agent process RSS"], "#0077bb"),
        ("Process tree RSS", series["Process tree RSS"], "#ee7733"),
    ):
        coordinates = [point(index, value) for index, value in enumerate(values)]
        path = " ".join(
            f"{'M' if index == 0 else 'L'} {x:.1f} {y:.1f}"
            for index, (x, y) in enumerate(coordinates)
        )
        lines.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2"/>')
        legend_y = 27 if name == "Agent process RSS" else 47
        lines.append(
            f'<path d="M {width - 250} {legend_y} h 20" stroke="{color}" stroke-width="3"/>'
        )
        lines.append(
            f'<text x="{width - 220}" y="{legend_y + 4}" font-family="sans-serif" '
            f'font-size="12">{name}</text>'
        )
    lines.extend(
        [
            f'<text x="{width / 2}" y="{height - 15}" text-anchor="middle" '
            'font-family="sans-serif" font-size="13">Minutes</text>',
            "</svg>",
        ]
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def count_rotation_handovers(agent_log_path: Path) -> int:
    """Count completed STT handover log events without exposing full log content."""
    if not agent_log_path.is_file():
        return 0
    return agent_log_path.read_text(encoding="utf-8", errors="replace").count(
        "stt_rotation_handover handover="
    )


def assistant_replies_after_handover(result: dict[str, Any], handover_minutes: float = 25) -> int:
    """Count saved assistant turns after the configured STT rotation time."""
    record_path = result.get("record_jsonl")
    started_at = result.get("started_at")
    if not isinstance(record_path, str) or not isinstance(started_at, str):
        return 0
    try:
        start = datetime.fromisoformat(started_at)
    except ValueError:
        return 0
    threshold = start + timedelta(minutes=handover_minutes)
    records = _read_records(ROOT / record_path)
    return sum(
        1
        for row in records
        if row.get("record_type") == "turn"
        and row.get("role") == "assistant"
        and int(row.get("turn_number") or 0) > 0
        and _record_time_at_or_after(row.get("timestamp"), threshold)
    )


def _record_time_at_or_after(value: object, threshold: datetime) -> bool:
    """Safely compare a serialized turn timestamp with the handover threshold."""
    if not isinstance(value, str):
        return False
    try:
        return datetime.fromisoformat(value) >= threshold
    except ValueError:
        return False


async def run_long_call(
    process: subprocess.Popen[bytes],
    agent_log_path: Path,
    settings: Any,
    run_id: str,
    duration_seconds: float,
    sample_interval_seconds: float,
    memory_csv_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run the timed room while sampling the agent's process tree every fixed interval."""
    stop_event = asyncio.Event()
    sampler = asyncio.create_task(
        collect_memory_samples(process.pid, memory_csv_path, stop_event, sample_interval_seconds)
    )
    try:
        call_result = await run_phase35_caller(
            process,
            agent_log_path,
            settings,
            run_id,
            1,
            duration_seconds,
        )
    except Exception as exc:
        call_result = {
            "caller_id": f"phase35-{run_id}-01",
            "ended_normally": False,
            "errors": [{"error": type(exc).__name__}],
            "record_jsonl": None,
            "started_at": None,
        }
    finally:
        stop_event.set()
    samples = await sampler
    handovers = count_rotation_handovers(agent_log_path)
    replies_after = assistant_replies_after_handover(call_result)
    memory_result = assess_memory_stability(samples, duration_seconds)
    return (
        {
            **call_result,
            "stt_rotate_minutes": 25,
            "stt_handover_count": handovers,
            "assistant_replies_after_handover": replies_after,
            "memory_stability": memory_result,
            "memory_csv": str(memory_csv_path.relative_to(ROOT)),
            "memory_sample_count": len(samples),
            "memory_process_tree_sampled": True,
            "memory_sampling_scope": (
                "Agent worker descendant RSS when present; agent process RSS otherwise"
            ),
        },
        samples,
    )


def main(argv: list[str] | None = None) -> int:
    """Print a usage estimate and run a long call only after explicit user approval."""
    parser = argparse.ArgumentParser(description="Measure Phase 35 long-call stability.")
    parser.add_argument("--duration-minutes", type=float, default=35.0)
    parser.add_argument("--sample-interval-seconds", type=float, default=30.0)
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--approve-live-run", action="store_true")
    args = parser.parse_args(argv)
    if args.sample_interval_seconds <= 0:
        print("Invalid sample interval: it must be positive.", file=sys.stderr)
        return 2
    try:
        estimate = estimate_phase35_cost(args.duration_minutes)
    except ValueError as exc:
        print(f"Invalid run duration: {exc}", file=sys.stderr)
        return 2
    print_phase35_estimate(estimate)
    print(
        f"Memory samples expected: about "
        f"{math.floor(args.duration_minutes * 60 / args.sample_interval_seconds) + 1}."
    )
    if args.estimate_only or not args.approve_live_run:
        if not args.estimate_only:
            print("Not run: wait for approval, then add --approve-live-run.")
        return 0

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    process: subprocess.Popen[bytes] | None = None
    result: dict[str, Any] = {}
    output = ROOT / "docs" / "results"
    memory_csv = output / f"phase35_long_call_{run_id}_memory.csv"
    memory_svg = output / f"phase35_long_call_{run_id}_memory.svg"
    try:
        process, agent_log_path, settings = _start_agent(
            run_id, start_language="en", stt_rotate_minutes=25
        )
        result, samples = asyncio.run(
            run_long_call(
                process,
                agent_log_path,
                settings,
                run_id,
                args.duration_minutes * 60,
                args.sample_interval_seconds,
                memory_csv,
            )
        )
        render_memory_svg(samples, memory_svg)
        result["memory_plot_svg"] = str(memory_svg.relative_to(ROOT))
        result["estimated_sarvam_inr"] = round(estimate.sarvam_total_inr, 2)
        result["livekit_estimate"] = {
            "agent_session_minutes": estimate.livekit_agent_session_minutes,
            "caller_participant_minutes": estimate.livekit_caller_participant_minutes,
        }
        saved = write_phase35_result("long_call", run_id, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print(f"Result saved to {saved.relative_to(ROOT)}.")
    except (OSError, RuntimeError, TimeoutError, ValueError, psutil.Error) as exc:
        print(
            f"Long-call run failed: {type(exc).__name__}; no credentials were displayed.",
            file=sys.stderr,
        )
        return 1
    finally:
        if process is not None:
            stop_agent(process)
    duration_ok = args.duration_minutes < 30 or (
        result.get("stt_handover_count", 0) >= 1
        and result.get("assistant_replies_after_handover", 0) >= 1
        and result.get("memory_stability", {}).get("passed") is True
    )
    return 0 if result.get("ended_normally") and duration_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
