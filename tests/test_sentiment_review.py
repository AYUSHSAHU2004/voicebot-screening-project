"""Tests for the separated blind caller-turn sentiment review files."""

import csv
import json
from pathlib import Path

from scripts.export_sentiment_review import export_review_files


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Read one UTF-8 review CSV into dictionaries for test assertions."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_review_turns_and_bot_labels_are_written_to_separate_files(tmp_path: Path) -> None:
    """Caller text is blind while saved bot labels remain in a separate keyed CSV."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    record = {
        "conversation_id": "review-call",
        "conversation_history": [
            {
                "role": "user",
                "language": "en",
                "content": "My number is 9876543210 and we are happy with reminders.",
                "sentiment": "positive",
            },
            {"role": "assistant", "content": "Thank you."},
            {
                "role": "user",
                "language": "hi",
                "content": "यह तंग करने वाला है।",
                "sentiment": "negative",
            },
        ],
    }
    (logs_dir / "review-call.json").write_text(json.dumps(record, ensure_ascii=False), "utf-8")

    blind_path, key_path, labeled_count = export_review_files(logs_dir, tmp_path / "review", 2)
    blind_rows = _read_csv(blind_path)
    key_rows = _read_csv(key_path)

    assert labeled_count == 2
    assert len(blind_rows) == len(key_rows) == 2
    assert set(blind_rows[0]) == {"sample_id", "language", "caller_text", "your_label"}
    assert all(row["your_label"] == "" for row in blind_rows)
    assert "9876543210" not in blind_rows[0]["caller_text"]
    assert blind_rows[0]["sample_id"] == key_rows[0]["sample_id"]
    assert [row["bot_sentiment"] for row in key_rows] == ["positive", "negative"]
    assert "caller_text" not in key_rows[0]


def test_historical_turns_without_bot_labels_stay_blank_in_answer_key(tmp_path: Path) -> None:
    """Pre-Phase 38 logs do not get fabricated labels in the hidden answer key."""
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    record = {
        "conversation_id": "old-call",
        "conversation_history": [
            {"role": "user", "language": "en", "content": "What does it do?"},
            {"role": "assistant", "content": "It handles appointments."},
        ],
    }
    (logs_dir / "old-call.json").write_text(json.dumps(record), "utf-8")

    blind_path, key_path, labeled_count = export_review_files(logs_dir, tmp_path / "review", 1)

    assert len(_read_csv(blind_path)) == 1
    assert _read_csv(key_path)[0]["bot_sentiment"] == ""
    assert labeled_count == 0
