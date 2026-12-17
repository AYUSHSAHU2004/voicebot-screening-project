"""Rebuild final call JSON files from their JSONL lines after a crash: `python -m src.recover`.

With no arguments, every logs/<conversation_id>.jsonl that has no matching .json is rebuilt.
Name one or more conversation ids to rebuild just those, or pass --all to rebuild every call.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.call_records import recover_jsonl, safe_conversation_name

DEFAULT_LOG_DIR = Path(__file__).resolve().parents[1] / "logs"


def recover_logs(
    log_dir: Path | str = DEFAULT_LOG_DIR,
    conversation_ids: list[str] | None = None,
    include_finished: bool = False,
) -> list[Path]:
    """Rebuild final JSON files and return their paths.

    Named conversation ids are always rebuilt. Without names, calls that already have a final
    JSON are skipped unless include_finished is true. Files with no turn lines, such as
    review.jsonl, are ignored.
    """
    directory = Path(log_dir)
    if conversation_ids:
        sources = [directory / f"{safe_conversation_name(cid)}.jsonl" for cid in conversation_ids]
    elif directory.exists():
        sources = [
            source
            for source in sorted(directory.glob("*.jsonl"))
            if include_finished or not source.with_suffix(".json").exists()
        ]
    else:
        sources = []
    return [source.with_suffix(".json") for source in sources if recover_jsonl(source) is not None]


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, rebuild the records, print what was rebuilt, and return an exit code."""
    parser = argparse.ArgumentParser(description="Rebuild final call JSON files from JSONL.")
    parser.add_argument("conversation_ids", nargs="*", help="calls to rebuild (default: all)")
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help="folder holding <conversation_id>.jsonl files (default: the project's logs/)",
    )
    parser.add_argument(
        "--all", action="store_true", help="also rebuild calls that already have a final JSON"
    )
    args = parser.parse_args(argv)
    recovered = recover_logs(args.logs_dir, args.conversation_ids, include_finished=args.all)
    for path in recovered:
        print(f"Rebuilt {path.name}")
    print(f"Rebuilt {len(recovered)} call record(s) in {args.logs_dir}.")
    if args.conversation_ids and len(recovered) < len(args.conversation_ids):
        print("Some named calls had no turn lines to rebuild from.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
