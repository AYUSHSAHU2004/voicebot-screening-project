"""Offline checks for exporting complete, masked Phase 36 call transcripts."""

import json
from pathlib import Path

import pytest

from scripts.export_phase36_transcript import export_transcript


def _write_call(
    root: Path, conversation_id: str, languages: list[str], end_reason: str = "caller_left"
) -> None:
    """Write a minimal final call record used to check transcript category validation."""
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    history = []
    for index, language in enumerate(languages):
        history.append(
            {
                "role": "user",
                "content": "Please contact me at 9876543210 or a@example.com",
                "language": language,
                "timestamp": f"2026-12-19T00:0{index}:00+00:00",
            }
        )
        history.append(
            {
                "role": "assistant",
                "content": "I can help with that.",
                "language": language,
                "timestamp": f"2026-12-19T00:0{index}:01+00:00",
            }
        )
    record = {
        "conversation_id": conversation_id,
        "duration_seconds": 30,
        "ended_reason": end_reason,
        "conversation_history": history,
    }
    (logs / f"{conversation_id}.json").write_text(json.dumps(record), encoding="utf-8")


def test_transcript_export_masks_contact_details_and_puts_summary_first(tmp_path: Path) -> None:
    """A completed call is exported with a one-line summary and no raw contact details."""
    _write_call(tmp_path, "en-call", ["en", "en"])

    destination = export_transcript(
        tmp_path, "english_only", "en-call", "A completed English voice call with two caller turns."
    )

    transcript = destination.read_text(encoding="utf-8")
    assert transcript.splitlines()[2].startswith("Summary:")
    assert "9876543210" not in transcript
    assert "a@example.com" not in transcript
    assert transcript.count("**Caller (en)**") == 2


def test_transcript_export_rejects_wrong_single_language_category(tmp_path: Path) -> None:
    """A bilingual call cannot be mislabeled as an English-only transcript."""
    _write_call(tmp_path, "mixed-call", ["en", "hi"])

    with pytest.raises(ValueError, match="every caller turn to be English"):
        export_transcript(tmp_path, "english_only", "mixed-call", "A test call.")


def test_switching_transcript_requires_a_real_language_change(tmp_path: Path) -> None:
    """A switching transcript must come from the complete twenty-change Phase 36 call."""
    _write_call(tmp_path, "switch-call", ["en" if index % 2 == 0 else "hi" for index in range(21)])

    destination = export_transcript(
        tmp_path,
        "switching",
        "switch-call",
        "A completed call with twenty caller language changes.",
    )

    assert destination.is_file()


def test_switching_transcript_rejects_fewer_than_twenty_changes(tmp_path: Path) -> None:
    """A single switch does not qualify as the required twenty-switch call."""
    _write_call(tmp_path, "short-switch-call", ["en", "hi"])

    with pytest.raises(ValueError, match="twenty caller-language changes"):
        export_transcript(
            tmp_path,
            "switching",
            "short-switch-call",
            "A call with only one language change.",
        )


def test_out_of_scope_and_difficult_labels_require_review_confirmation(tmp_path: Path) -> None:
    """Special-category transcripts require confirmation that the caller actually tested it."""
    _write_call(tmp_path, "special-call", ["en"])

    with pytest.raises(ValueError, match="--confirm-content"):
        export_transcript(tmp_path, "out_of_scope", "special-call", "A completed call.")


def test_incomplete_call_cannot_be_exported_as_a_full_transcript(tmp_path: Path) -> None:
    """A call that ended on service failure remains partial rather than qualifying as full."""
    _write_call(tmp_path, "failed-call", ["en"], end_reason="stt_unavailable")

    with pytest.raises(ValueError, match="not a completed normal call"):
        export_transcript(tmp_path, "english_only", "failed-call", "A call that failed.")
