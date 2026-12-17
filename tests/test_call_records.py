"""Offline tests for masked call records, crash recovery and `python -m src.recover`."""

import asyncio
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.call_records import (
    EMAIL_MARK,
    PHONE_MARK,
    CallRecordWriter,
    build_final_payload,
    mask_sensitive_text,
    recover_jsonl,
    sanitize_record,
)
from src.conversation_manager import ConversationContext
from src.recover import main as recover_main

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_PHONE = "9876543210"
REAL_EMAIL = "buyer@example.com"
END_FIELDS = ("end_time", "duration_seconds", "ended_reason")


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("Call me at +91 98765-43210", f"Call me at {PHONE_MARK}"),
        ("It is 098765 43210.", f"It is {PHONE_MARK}."),
        ("nine eight seven six five four three two one zero", PHONE_MARK),
        ("98765 four three two one zero", PHONE_MARK),
        ("nine eight double seven six five four three two one", PHONE_MARK),
        ("nine eight seven triple six five four three two", PHONE_MARK),
        ("nine eight seven six five, uh, four three two one zero", PHONE_MARK),
        ("ninety eight seventy six fifty four thirty two ten", PHONE_MARK),
        ("Write to jane.doe@example.com.", f"Write to {EMAIL_MARK}."),
        ("my email is jane dot doe at gmail dot com", f"my email is {EMAIL_MARK}"),
        ("it is jane dot doe at the rate gmail dot com ok", f"it is {EMAIL_MARK} ok"),
    ],
)
def test_masks_english_phone_numbers_and_emails(spoken: str, expected: str) -> None:
    """English numbers and emails are masked whether written or spoken as words."""
    assert mask_sensitive_text(spoken) == expected


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("मेरा फोन ९८७६५४३२१० है", f"मेरा फोन {PHONE_MARK} है"),
        ("मेरा नंबर नौ आठ सात छह पाँच चार तीन दो एक शून्य है", f"मेरा नंबर {PHONE_MARK} है"),
        ("नंबर नाइन एट सेवन सिक्स फाइव फोर थ्री टू वन ज़ीरो है", f"नंबर {PHONE_MARK} है"),
        # The same zero with a decomposed nukta (ज + ़), as some transcripts write it.
        ("नंबर नाइन एट सेवन सिक्स फाइव फोर थ्री टू वन ज़ीरो", f"नंबर {PHONE_MARK}"),
        ("नंबर नौ आठ डबल सात छह पांच चार तीन दो एक", f"नंबर {PHONE_MARK}"),
        ("Mera number nau aath saat chhe paanch chaar teen do ek shunya hai",
         f"Mera number {PHONE_MARK} hai"),
        ("मेरा ईमेल जेन डॉट डो एट द रेट जीमेल डॉट कॉम है", f"मेरा ईमेल {EMAIL_MARK} है"),
        ("ईमेल rahul.sharma@gmail.co.in पर भेजिए", f"ईमेल {EMAIL_MARK} पर भेजिए"),
    ],
)  # fmt: skip
def test_masks_hindi_phone_numbers_and_emails(spoken: str, expected: str) -> None:
    """Hindi, Roman Hindi and English-in-Devanagari numbers and emails are masked."""
    assert mask_sensitive_text(spoken) == expected


@pytest.mark.parametrize(
    "ordinary",
    [
        "We receive 500 calls every day with 20 agents",
        "Friday 18 December at 3:30 PM",
        "meet at 3.30 tomorrow",
        "I will call you at five",
        "look at the rate card",
        "one two three, we have one two three plans",
        "slot 2026-12-18T04:30:00+00:00 booked",
        "क्या आप दो दिन में setup कर सकती हैं",
        "हमें रोज़ 500 कॉल आती हैं",
        "nine eight seven triple six five four three",
    ],
)
def test_ordinary_numbers_and_words_are_not_masked(ordinary: str) -> None:
    """Counts, times, dates and everyday words are left as they are."""
    assert mask_sensitive_text(ordinary) == ordinary


def test_sanitize_record_keeps_timestamps_and_does_not_touch_live_state() -> None:
    """Timestamps stay verbatim, nested values are masked, and the source dict is unchanged."""
    timestamp = "2026-12-17T09:30:00+00:00"
    source = {
        "timestamp": timestamp,
        "conversation_history": [{"content": f"Email {REAL_EMAIL} and call {REAL_PHONE}"}],
    }
    sanitized = sanitize_record(source)

    assert sanitized["timestamp"] == timestamp
    assert REAL_EMAIL not in json.dumps(sanitized)
    assert REAL_PHONE not in json.dumps(sanitized)
    assert REAL_PHONE in source["conversation_history"][0]["content"]


def _add_exchange(
    context: ConversationContext,
    writer: CallRecordWriter,
    caller_text: str,
    reply: str,
    language: str,
    *,
    confidence: float | None = 0.95,
    scope_result: str = "in_scope",
    topic: str | None = None,
    interrupted: bool = False,
) -> int:
    """Add one caller turn and reply the way the live call does, and queue both lines."""
    context.add_user_turn(caller_text, language)
    context.update_latest_turn_metadata(
        "user",
        caller_text,
        {"detection_confidence": confidence, "topic": topic, "scope_result": scope_result},
    )
    context.attach_turn_metrics("user", caller_text, {"transcription_delay_ms": 210.0}, False)
    writer.schedule_turn(len(context.conversation_history) - 1)
    context.add_assistant_turn(reply, language)
    context.attach_turn_metrics(
        "assistant",
        reply,
        {
            "e2e_latency_ms": 980.0,
            "transcription_delay_ms": 210.0,
            "llm_node_ttft_ms": 320.0,
            "tts_node_ttfb_ms": 150.0,
        },
        interrupted,
    )
    assistant_index = len(context.conversation_history) - 1
    writer.schedule_turn(assistant_index)
    return assistant_index


def _write_rich_call(log_dir: Path) -> tuple[ConversationContext, CallRecordWriter]:
    """Write a three-exchange call with a language switch, lead, violation, escalation and audit.

    It stops without finalize(), as if the process died after the third reply.
    """
    context = ConversationContext(
        conversation_id="rich-call",
        conversation_start_time=datetime(2026, 12, 17, 10, 0, tzinfo=UTC),
    )
    writer = CallRecordWriter(context, log_dir)

    async def run() -> None:
        """Play the three exchanges and one audit."""
        first_reply = _add_exchange(
            context, writer, "We run a dental clinic", "CallSathi can remind patients.", "en"
        )
        await writer.wait_for_pending_turns()
        audit = {"topic": "appointments", "in_scope": True, "reason": "Approved feature."}
        context.conversation_history[first_reply]["audit"] = audit
        await writer.append_audit_result(1, first_reply, audit)

        context.record_language_switch("hi")
        context.entities_extracted = {"company": "Smile Dental", "contact_phone": REAL_PHONE}
        _add_exchange(
            context,
            writer,
            "मेरा नंबर नौ आठ सात छह पाँच चार तीन दो एक शून्य है",
            "धन्यवाद, मैंने आपका नंबर नोट कर लिया है।",
            "hi",
            confidence=0.91,
        )
        context.runtime_state().scope_violations.append(
            {"turn": 3, "topic": "pricing", "layer": "input", "caller_words": "कितना खर्च?"}
        )
        context.mark_escalated("caller_upset")
        context.entities_extracted["contact_email"] = REAL_EMAIL
        context.runtime_state().latest_booking_reference = "A1B2C3"
        _add_exchange(
            context,
            writer,
            "कितना खर्च? ईमेल buyer@example.com पर भेजो",
            "कीमत के लिए हमारी sales team आपसे बात करेगी।",
            "hi",
            scope_result="possible",
            topic="pricing",
            interrupted=True,
        )
        await writer.wait_for_pending_turns()

    asyncio.run(run())
    return context, writer


def _without_end_fields(payload: dict[str, object]) -> dict[str, object]:
    """Drop the fields that only exist once the call has ended."""
    return {key: value for key, value in payload.items() if key not in END_FIELDS}


def test_turn_lines_hold_required_fields_and_only_their_own_turn(tmp_path: Path) -> None:
    """Each turn line has the required fields and its own item, never the whole history."""
    context, writer = _write_rich_call(tmp_path)
    lines = [json.loads(line) for line in writer.jsonl_path.read_text("utf-8").splitlines()]
    turns = [line for line in lines if line["record_type"] == "turn"]

    assert len(turns) == len(context.conversation_history) == 6
    required = {
        "timestamp", "role", "text", "language", "detection_confidence", "topic", "scope_result",
        "e2e_latency_ms", "transcription_delay_ms", "llm_node_ttft_ms", "tts_node_ttfb_ms",
        "interrupted",
    }  # fmt: skip
    for line in turns:
        assert required <= line.keys()
        assert "conversation_history" not in line["state"]
        assert line["item"]["timestamp"] == line["timestamp"]
    last_reply = turns[-1]
    assert last_reply["role"] == "assistant"
    assert last_reply["turn_number"] == 3
    assert last_reply["topic"] == "pricing"
    assert last_reply["scope_result"] == "possible"
    assert last_reply["e2e_latency_ms"] == 980.0
    assert last_reply["interrupted"] is True
    assert turns[2]["language"] == "hi"
    assert turns[2]["detection_confidence"] == 0.91

    audit_position = next(i for i, line in enumerate(lines) if line["record_type"] == "audit")
    first_reply_position = next(
        i
        for i, line in enumerate(lines)
        if line["record_type"] == "turn" and line["history_index"] == 1
    )
    assert audit_position > first_reply_position
    assert lines[audit_position]["turn_number"] == 1


def test_crash_recovery_matches_what_a_normal_save_would_write(tmp_path: Path) -> None:
    """Rebuilding a crashed call gives the same record a normal hang-up would, bar end fields."""
    context, writer = _write_rich_call(tmp_path)

    recovered = recover_jsonl(writer.jsonl_path)
    expected = build_final_payload(
        context, end_time=datetime.now(UTC), duration_seconds=0.0, ended_reason="caller_left"
    )

    assert recovered is not None
    assert _without_end_fields(recovered) == _without_end_fields(expected)
    assert recovered["ended_reason"] == "recovered_after_crash"
    assert recovered["end_time"] == context.conversation_history[-1]["timestamp"]
    assert recovered["escalation"] == {
        "escalated": True,
        "reason": "caller_upset",
        "turn_number": 2,
    }
    assert recovered["booking_reference"] == "A1B2C3"
    assert recovered["violations"][0]["topic"] == "pricing"
    assert recovered["conversation_history"][1]["audit"]["topic"] == "appointments"
    written = writer.jsonl_path.read_text("utf-8") + writer.json_path.read_text("utf-8")
    assert REAL_PHONE not in written
    assert REAL_EMAIL not in written
    assert "नौ आठ सात" not in written
    assert context.entities_extracted["contact_phone"] == REAL_PHONE


def test_recovery_of_a_normally_closed_call_matches_its_saved_json(tmp_path: Path) -> None:
    """Replaying a closed call's JSONL produces exactly the final JSON written at hang-up."""
    context, writer = _write_rich_call(tmp_path / "normal")
    end_time = datetime(2026, 12, 17, 10, 4, tzinfo=UTC)
    normal = asyncio.run(writer.finalize(end_time, 240.5, "caller_left"))

    copy = tmp_path / "replay" / writer.jsonl_path.name
    copy.parent.mkdir()
    copy.write_bytes(writer.jsonl_path.read_bytes())
    recovered = recover_jsonl(copy)

    assert recovered == normal
    assert json.loads(writer.json_path.read_text("utf-8")) == normal
    assert normal["ended_reason"] == "caller_left"
    assert normal["duration_seconds"] == 240.5
    assert normal["turn_count"] == context.turn_count == 3


def test_half_written_last_line_is_skipped(tmp_path: Path) -> None:
    """A line cut off by a crash mid-write does not stop recovery."""
    context, writer = _write_rich_call(tmp_path)
    with writer.jsonl_path.open("a", encoding="utf-8") as stream:
        stream.write('{"record_type":"turn","history_index":6,"text":"cut o')

    recovered = recover_jsonl(writer.jsonl_path)

    assert recovered is not None
    assert len(recovered["conversation_history"]) == len(context.conversation_history)


_KILLED_CALL_SCRIPT = """
import asyncio
import sys
from pathlib import Path

from src.call_records import CallRecordWriter
from src.conversation_manager import ConversationContext

TURNS = [
    ("Hello, we run a dental clinic", "CallSathi can remind your patients.", "en"),
    ("My number is nine eight seven six five four three two one zero", "Thank you.", "en"),
    ("मेरा ईमेल जेन डॉट डो एट द रेट जीमेल डॉट कॉम है", "धन्यवाद, मैंने नोट कर लिया।", "hi"),
]


async def main():
    context = ConversationContext(conversation_id="killed-call")
    writer = CallRecordWriter(context, Path(sys.argv[1]))
    for caller_text, reply, language in TURNS:
        context.add_user_turn(caller_text, language)
        writer.schedule_turn(len(context.conversation_history) - 1)
        context.add_assistant_turn(reply, language)
        writer.schedule_turn(len(context.conversation_history) - 1)
        await writer.wait_for_pending_turns()
    audit = {"topic": "appointments", "in_scope": True, "reason": "Approved feature."}
    await writer.append_audit_result(1, 1, audit)
    print("THREE_TURNS_WRITTEN", flush=True)
    await asyncio.sleep(120)  # still mid-call when the test kills the process


asyncio.run(main())
"""


def test_killed_process_after_three_turns_is_recovered_by_the_cli(tmp_path: Path) -> None:
    """Kill a real process mid-call after three turns, then rebuild with `python -m src.recover`."""
    script = tmp_path / "killed_call.py"
    script.write_text(_KILLED_CALL_SCRIPT, encoding="utf-8")
    log_dir = tmp_path / "logs"
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT), "PYTHONIOENCODING": "utf-8"}

    call = subprocess.Popen(
        [sys.executable, str(script), str(log_dir)],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert call.stdout is not None
        assert call.stdout.readline().strip() == "THREE_TURNS_WRITTEN"
    finally:
        call.kill()  # hard kill: no finalize, no clean shutdown
        call.wait(timeout=30)
        if call.stdout is not None:
            call.stdout.close()
    assert not (log_dir / "killed-call.json").exists()

    result = subprocess.run(
        [sys.executable, "-m", "src.recover", "--logs-dir", str(log_dir)],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert "Rebuilt killed-call.json" in result.stdout
    record = json.loads((log_dir / "killed-call.json").read_text("utf-8"))
    assert record["ended_reason"] == "recovered_after_crash"
    assert record["turn_count"] == 3
    assert [turn["role"] for turn in record["conversation_history"]] == ["user", "assistant"] * 3
    assert record["conversation_history"][1]["audit"]["topic"] == "appointments"
    assert record["conversation_history"][2]["content"] == f"My number is {PHONE_MARK}"
    assert record["conversation_history"][4]["content"] == f"मेरा ईमेल {EMAIL_MARK} है"


def test_recover_cli_skips_finished_calls_and_rebuilds_named_ones(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Default run rebuilds only calls without a final JSON; a named call is always rebuilt."""
    _, crashed = _write_rich_call(tmp_path)
    finished_context = ConversationContext(conversation_id="finished-call")
    finished = CallRecordWriter(finished_context, tmp_path)

    async def finish() -> None:
        """Write and close a one-exchange call."""
        _add_exchange(finished_context, finished, "Hello", "Hi there.", "en")
        await finished.finalize(datetime.now(UTC), 12.0, "caller_left")

    asyncio.run(finish())
    finished_before = finished.json_path.read_text("utf-8")

    assert recover_main(["--logs-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Rebuilt rich-call.json" in out
    assert "finished-call" not in out
    assert crashed.json_path.exists()
    assert finished.json_path.read_text("utf-8") == finished_before

    assert recover_main(["--logs-dir", str(tmp_path), "finished-call"]) == 0
    assert json.loads(finished.json_path.read_text("utf-8")) == json.loads(finished_before)
    assert recover_main(["--logs-dir", str(tmp_path), "no-such-call"]) == 1
