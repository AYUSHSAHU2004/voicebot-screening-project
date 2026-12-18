"""Offline checks for the fake caller's turn-completion accounting."""

from scripts.fake_caller import validate_call_records


def _records(*, interrupted_turn: int | None = None) -> list[dict[str, object]]:
    """Build a complete fake 20-turn JSONL readback without conversation text."""
    records: list[dict[str, object]] = []
    for turn in range(1, 21):
        records.extend(
            [
                {"record_type": "turn", "role": "user", "turn_number": turn},
                {
                    "record_type": "turn",
                    "role": "assistant",
                    "turn_number": turn,
                    "interrupted": turn == interrupted_turn,
                },
            ]
        )
    return records


def test_recorded_reply_after_audio_monitor_timeout_is_not_called_missed() -> None:
    """The saved assistant event is authoritative even if the monitor timed out first."""
    result = validate_call_records(_records(), 20, [1])

    assert result["reply_timeouts"] == [1]
    assert result["missing_caller_turns"] == []
    assert result["missing_assistant_replies"] == []
    assert result["interrupted_turns"] == []
    assert result["assistant_replies_recorded"] == 20
    assert result["all_turns_completed"] is True


def test_cut_off_reply_makes_the_fake_call_incomplete() -> None:
    """Any assistant turn marked interrupted fails the no-cut-off check."""
    result = validate_call_records(_records(interrupted_turn=7), 20, [])

    assert result["interrupted_turns"] == [7]
    assert result["all_turns_completed"] is False
