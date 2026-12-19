"""Export a categorized, masked Phase 36 transcript from a completed real call record."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.metrics_report import read_json
from src.call_records import mask_sensitive_text


def find_call_record(logs_dir: Path, conversation_id: str) -> tuple[Path, dict[str, object]]:
    """Find one saved call JSON whose conversation id matches the requested id."""
    for path in sorted(logs_dir.glob("*.json")):
        record = read_json(path)
        if record is not None and record.get("conversation_id") == conversation_id:
            return path, record
    raise FileNotFoundError(f"No saved call JSON found for conversation {conversation_id!r}")


def validate_call(
    record: dict[str, object], category: str, confirm_content: bool
) -> list[dict[str, object]]:
    """Validate call completion and language profile before a transcript receives a category."""
    history = record.get("conversation_history")
    if not isinstance(history, list):
        raise ValueError("Call record has no conversation_history")
    turns = [turn for turn in history if isinstance(turn, dict)]
    callers = [turn for turn in turns if turn.get("role") == "user"]
    if not callers:
        raise ValueError("Call record has no caller turns")
    if record.get("ended_reason") != "caller_left":
        raise ValueError(
            f"Call is not a completed normal call: ended_reason={record.get('ended_reason')!r}"
        )
    caller_languages = [turn.get("language") for turn in callers]
    if category == "english_only" and any(language != "en" for language in caller_languages):
        raise ValueError("english_only requires every caller turn to be English")
    if category == "hindi_only" and any(language != "hi" for language in caller_languages):
        raise ValueError("hindi_only requires every caller turn to be Hindi")
    transitions = sum(
        caller_languages[index] != caller_languages[index - 1]
        for index in range(1, len(caller_languages))
    )
    if category == "switching" and (len(set(caller_languages)) < 2 or transitions < 20):
        raise ValueError("switching requires the Phase 36 twenty caller-language changes")
    if category in {"out_of_scope", "difficult_caller"} and not confirm_content:
        raise ValueError(
            f"{category} requires --confirm-content after checking the caller's actual utterance"
        )
    return turns


def render_transcript(
    record: dict[str, object], category: str, summary: str, turns: list[dict[str, object]]
) -> str:
    """Render a full call with a one-line summary and contact details masked."""
    if not summary.strip() or "\n" in summary or "\r" in summary:
        raise ValueError("summary must be one nonempty line")
    if len(summary) > 220:
        raise ValueError("summary must be at most 220 characters")
    lines = [
        f"# {category.replace('_', ' ').title()} call",
        "",
        f"Summary: {mask_sensitive_text(summary.strip())}",
        "",
        f"- Conversation ID: {mask_sensitive_text(str(record.get('conversation_id', 'unknown')))}",
        f"- Duration: {record.get('duration_seconds', 'not recorded')} seconds",
        f"- End reason: {record.get('ended_reason', 'not recorded')}",
        "",
    ]
    for turn in turns:
        role = "Caller" if turn.get("role") == "user" else "Assistant"
        language = turn.get("language", "unknown")
        content = (
            mask_sensitive_text(str(turn.get("content", ""))).replace("\r", " ").replace("\n", " ")
        )
        lines.append(f"**{role} ({language})**: {content}")
        lines.append("")
    return "\n".join(lines)


def export_transcript(
    root: Path,
    category: str,
    conversation_id: str,
    summary: str,
    confirm_content: bool = False,
) -> Path:
    """Validate and export one completed call under its Phase 36 category name."""
    _, record = find_call_record(root / "logs", conversation_id)
    turns = validate_call(record, category, confirm_content)
    destination = root / "docs" / "transcripts" / f"{category}.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    body = render_transcript(record, category, summary, turns)
    destination.write_text(body, encoding="utf-8")
    return destination


def main(argv: list[str] | None = None) -> int:
    """Export a completed categorized call without connecting to LiveKit or a speech service."""
    parser = argparse.ArgumentParser(description="Export one saved real call for Phase 36.")
    parser.add_argument(
        "--category",
        required=True,
        choices=("english_only", "hindi_only", "switching", "out_of_scope", "difficult_caller"),
    )
    parser.add_argument("--conversation-id", required=True)
    parser.add_argument("--summary", required=True, help="one factual summary line")
    parser.add_argument(
        "--confirm-content",
        action="store_true",
        help="confirm an out-of-scope or difficult-caller utterance was actually present",
    )
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1], help="project root"
    )
    args = parser.parse_args(argv)
    destination = export_transcript(
        args.root.resolve(),
        args.category,
        args.conversation_id,
        args.summary,
        args.confirm_content,
    )
    print(f"Saved masked transcript to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
