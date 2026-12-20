"""Export a blind caller-turn CSV and a separate key from saved, masked call records."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.call_records import mask_sensitive_text

SENTIMENTS = ("positive", "neutral", "negative")


def collect_caller_turns(logs_dir: Path, limit: int) -> list[dict[str, str]]:
    """Collect up to limit non-empty caller turns and their saved sentiment labels."""
    turns: list[dict[str, str]] = []
    for path in sorted(logs_dir.glob("*.json")):
        if path.name.startswith("."):
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(record, dict) or not isinstance(record.get("conversation_history"), list):
            continue
        caller_number = 0
        for turn in record["conversation_history"]:
            if not isinstance(turn, dict) or turn.get("role") != "user":
                continue
            caller_number += 1
            text = mask_sensitive_text(str(turn.get("content", ""))).strip()
            if not text:
                continue
            label = turn.get("sentiment")
            turns.append(
                {
                    "sample_id": f"S{len(turns) + 1:03d}",
                    "language": str(turn.get("language") or "unknown"),
                    "caller_text": text,
                    "source_conversation": str(record.get("conversation_id") or path.stem),
                    "source_caller_turn": str(caller_number),
                    "bot_sentiment": label if label in SENTIMENTS else "",
                }
            )
            if len(turns) == limit:
                return turns
    if len(turns) < limit:
        raise ValueError(f"Only {len(turns)} caller turns found; {limit} are required")
    return turns


def export_review_files(
    logs_dir: Path,
    output_dir: Path,
    limit: int = 30,
) -> tuple[Path, Path, int]:
    """Write caller-only turns and the bot answer key into separate CSV files."""
    turns = collect_caller_turns(logs_dir, limit)
    output_dir.mkdir(parents=True, exist_ok=True)
    blind_path = output_dir / "caller_turns.csv"
    key_path = output_dir / "bot_labels_hidden.csv"
    with blind_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("sample_id", "language", "caller_text", "your_label"),
        )
        writer.writeheader()
        writer.writerows(
            {
                "sample_id": turn["sample_id"],
                "language": turn["language"],
                "caller_text": turn["caller_text"],
                "your_label": "",
            }
            for turn in turns
        )
    with key_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("sample_id", "bot_sentiment", "source_conversation", "source_caller_turn"),
        )
        writer.writeheader()
        writer.writerows(
            {
                key: turn[key]
                for key in (
                    "sample_id",
                    "bot_sentiment",
                    "source_conversation",
                    "source_caller_turn",
                )
            }
            for turn in turns
        )
    return blind_path, key_path, sum(bool(turn["bot_sentiment"]) for turn in turns)


def main(argv: list[str] | None = None) -> int:
    """Export the default 30-turn blind review set from the project's call logs."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Export a blind sentiment review set.")
    parser.add_argument("--logs-dir", type=Path, default=root / "logs")
    parser.add_argument("--output-dir", type=Path, default=root / "docs" / "sentiment_review")
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit must be at least 1")
    blind_path, key_path, labeled = export_review_files(args.logs_dir, args.output_dir, args.limit)
    print(f"Exported {args.limit} caller turns; saved sentiment labels exist for {labeled}.")
    print(f"Blind CSV: {blind_path}")
    print(f"Separate answer key: {key_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
