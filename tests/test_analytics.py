"""Tests for the call report (src/analytics.py), with every total worked out by hand."""

import asyncio
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from config.scenario import load_scenario
from src.analytics import build_report, load_calls, main, parse_since, percentile
from src.call_records import CallRecordWriter
from src.conversation_manager import ConversationContext

PRESALE = load_scenario("presale")
EN_QUESTION = PRESALE.languages["en"].language_preference_question
HI_QUESTION = PRESALE.languages["hi"].language_preference_question
LEAD_FIELDS = [field.name for field in PRESALE.qualification_fields]


def _turn(
    role: str,
    content: str,
    language: str,
    *,
    stt: float | None = None,
    llm: float | None = None,
    tts: float | None = None,
    e2e: float | None = None,
    topic: str | None = None,
) -> dict[str, object]:
    """Build one history item shaped like a saved call's turn."""
    turn: dict[str, object] = {
        "role": role,
        "content": content,
        "language": language,
        "timestamp": "2026-12-17T10:00:00+00:00",
        "metrics": {
            "e2e_latency_ms": e2e,
            "transcription_delay_ms": stt,
            "llm_node_ttft_ms": llm,
            "tts_node_ttfb_ms": tts,
        },
    }
    if topic is not None:
        turn["audit"] = {"topic": topic, "in_scope": topic != "pricing", "reason": "test"}
    return turn


def _call(
    conversation_id: str,
    history: list[dict[str, object]],
    *,
    duration: float,
    ended: str,
    switches: int = 0,
    violations: list[dict[str, object]] | None = None,
    escalation_reason: str | None = None,
    entities: dict[str, object] | None = None,
    booking: str | None = None,
    start: str = "2026-12-17T10:00:00+00:00",
) -> dict[str, object]:
    """Build a final call record shaped like logs/<conversation_id>.json."""
    return {
        "conversation_id": conversation_id,
        "current_language": "en",
        "language_history": [{"from": "en", "to": "hi", "timestamp": start}] * switches,
        "user_intent": None,
        "entities_extracted": entities or {},
        "conversation_history": history,
        "scenario": "presale",
        "conversation_start_time": start,
        "turn_count": sum(turn["role"] == "user" for turn in history),
        "sentiment": None,
        "escalated": escalation_reason is not None,
        "escalation_reason": escalation_reason,
        "escalation_turn_number": 1 if escalation_reason else None,
        "end_time": "2026-12-17T10:05:00+00:00",
        "duration_seconds": duration,
        "ended_reason": ended,
        "escalation": {
            "escalated": escalation_reason is not None,
            "reason": escalation_reason,
            "turn_number": 1 if escalation_reason else None,
        },
        "violations": violations or [],
        "booking_reference": booking,
    }


def _three_calls() -> list[dict[str, object]]:
    """Calls A, B and C used for the hand-counted totals."""
    greeting = "Hello, this is CallSathi."
    call_a = _call(
        "call-a",
        [
            _turn("assistant", greeting, "en"),
            _turn("user", "We run a clinic", "en", stt=200),
            _turn("assistant", "We can remind patients.", "en", e2e=900, llm=300, tts=100,
                  topic="appointments"),
            _turn("user", "What does it cost?", "en", stt=400),
            _turn("assistant", "Our team will share prices.", "en", e2e=1100, llm=500, tts=150,
                  topic="pricing"),
        ],
        duration=120,
        ended="caller_left",
        violations=[{"turn": 2, "topic": "pricing", "layer": "input", "caller_words": "cost?"}],
        entities={"company": "Smile Dental", "contact_name": "Asha",
                  "contact_phone": "[REDACTED_PHONE]", "industry": "  "},
        booking="A1B2C3",
    )  # fmt: skip
    call_b = _call(
        "call-b",
        [
            _turn("assistant", greeting, "en"),
            _turn("user", "नमस्ते, हमारा क्लिनिक है", "hi", stt=300),
            _turn("assistant", HI_QUESTION, "hi", e2e=1300, llm=600, tts=200,
                  topic="appointments"),
            _turn("user", "कितना खर्च होगा?", "hi", stt=None),
            _turn("assistant", "कीमत के लिए sales team बात करेगी।", "hi", e2e=1500, llm=None,
                  tts=250, topic="pricing"),
        ],
        duration=300,
        ended="abusive_goodbye",
        switches=1,
        violations=[
            {"turn": 2, "topic": "pricing", "layer": "output", "caller_words": "खर्च"},
            {"turn": 2, "topic": "competitors", "layer": "input", "caller_words": "x"},
        ],
        escalation_reason="abusive_language",
        entities={"company": "Care Clinic", "industry": "healthcare"},
    )  # fmt: skip
    call_c = _call(
        "call-c",
        [
            _turn("assistant", greeting, "en"),
            _turn("user", "Hi", "en", stt=500),
            _turn("assistant", EN_QUESTION, "en", e2e=2000, llm=700, tts=300),
        ],
        duration=60,
        ended="caller_left",
        switches=2,
        escalation_reason="caller_upset",
    )
    return [call_a, call_b, call_c]


def _write_calls(folder: Path, calls: list[dict[str, object]]) -> None:
    """Save each call as <conversation_id>.json, the way the agent does."""
    folder.mkdir(parents=True, exist_ok=True)
    for call in calls:
        path = folder / f"{call['conversation_id']}.json"
        path.write_text(json.dumps(call, ensure_ascii=False), encoding="utf-8")


def _as_dict(rows: list) -> dict[tuple[str, str, str], object]:
    """Key report rows by (group, metric, key) for exact comparison."""
    return {(row.group, row.metric, row.key): row.value for row in rows}


def test_three_calls_match_hand_counted_totals() -> None:
    """Every number for calls A, B and C matches the hand count below."""
    expected = {
        # Calls: (120 + 300 + 60) / 3 = 160; longest 300.
        ("Calls", "Calls", ""): 3,
        ("Calls", "Average duration (s)", ""): 160.0,
        ("Calls", "Longest duration (s)", ""): 300.0,
        ("Calls", "Ended by", "caller_left"): 2,
        ("Calls", "Ended by", "abusive_goodbye"): 1,
        # Language: caller en = A2 + C1, hi = B2. Bot en = A3 + B1 + C2, hi = B2.
        ("Language", "Caller turns", "en"): 3,
        ("Language", "Caller turns", "hi"): 2,
        ("Language", "Bot replies", "en"): 6,
        ("Language", "Bot replies", "hi"): 2,
        ("Language", "Switches", "total"): 3,
        ("Language", "Switches per call", "average"): 1.0,
        ("Language", "Switches per call", "most"): 2,
        ("Language", "Language questions asked", "total"): 2,
        ("Language", "Language questions asked", "calls"): 2,
        # Topics: 3 greetings + C's question have no audit.
        ("Topics", "Replies per topic", "not audited"): 4,
        ("Topics", "Replies per topic", "appointments"): 2,
        ("Topics", "Replies per topic", "pricing"): 2,
        ("Topics", "Out-of-scope topics", "pricing"): 2,
        ("Topics", "Out-of-scope topics", "competitors"): 1,
        # Scope: input A1 + B1, output B1. Escalated B and C.
        ("Scope", "Violations", "total"): 3,
        ("Scope", "Violations by layer", "input"): 2,
        ("Scope", "Violations by layer", "output"): 1,
        ("Scope", "Escalated calls", "total"): 2,
        ("Scope", "Escalated calls by reason", "abusive_language"): 1,
        ("Scope", "Escalated calls by reason", "caller_upset"): 1,
        # Outcome: A has 3 (blank industry does not count), B 2, C 0 -> 5 / 3 = 1.7.
        ("Outcome", "Lead fields per call", "average"): 1.7,
        ("Outcome", "Lead fields per call", "most"): 3,
        **{("Outcome", "Calls that captured", name): 0 for name in LEAD_FIELDS},
        ("Outcome", "Calls that captured", "company"): 2,
        ("Outcome", "Calls that captured", "industry"): 1,
        ("Outcome", "Calls that captured", "contact_name"): 1,
        ("Outcome", "Calls that captured", "contact_phone"): 1,
        ("Outcome", "Meetings booked", "calls"): 1,
        # Sentiment: historical fixture turns are unlabeled and the missing share stays unmeasured.
        ("Sentiment", "Caller turns by sentiment", "positive"): 0,
        ("Sentiment", "Caller turns by sentiment", "neutral"): 0,
        ("Sentiment", "Caller turns by sentiment", "negative"): 0,
        ("Sentiment", "Caller turns by sentiment", "not labeled"): 5,
        ("Sentiment", "Calls with final sentiment", "count"): 0,
        ("Sentiment", "Calls ending negative", "count"): 0,
        ("Sentiment", "Calls ending negative", "share of labeled calls"): "not measured",
        # Speed, nulls skipped. STT [200, 300, 400, 500]: median 350, p95 at 2.85 -> 485.
        ("Speed", "Speech to text", "turns"): 4,
        ("Speed", "Speech to text", "median ms"): 350.0,
        ("Speed", "Speech to text", "p95 ms"): 485.0,
        # LLM [300, 500, 600, 700]: median 550, p95 600 + 0.85 * 100 = 685.
        ("Speed", "LLM first token", "turns"): 4,
        ("Speed", "LLM first token", "median ms"): 550.0,
        ("Speed", "LLM first token", "p95 ms"): 685.0,
        # TTS [100, 150, 200, 250, 300]: median 200, p95 at 3.8 -> 250 + 0.8 * 50 = 290.
        ("Speed", "TTS first audio", "turns"): 5,
        ("Speed", "TTS first audio", "median ms"): 200.0,
        ("Speed", "TTS first audio", "p95 ms"): 290.0,
        # E2E [900, 1100, 1300, 1500, 2000]: median 1300, p95 1500 + 0.8 * 500 = 1900.
        ("Speed", "End to end", "turns"): 5,
        ("Speed", "End to end", "median ms"): 1300.0,
        ("Speed", "End to end", "p95 ms"): 1900.0,
    }

    assert _as_dict(build_report(_three_calls())) == expected


def test_sentiment_rows_count_turns_and_share_of_negative_call_endings() -> None:
    """Turn labels and negative endings are counted without treating missing labels as neutral."""
    calls = _three_calls()
    calls[0]["conversation_history"][1]["sentiment"] = "positive"
    calls[0]["conversation_history"][3]["sentiment"] = "neutral"
    calls[0]["sentiment"] = "negative"
    calls[1]["conversation_history"][1]["sentiment"] = "negative"
    calls[1]["sentiment"] = None
    calls[2]["conversation_history"][1]["sentiment"] = "neutral"
    calls[2]["sentiment"] = "neutral"

    rows = _as_dict(build_report(calls))

    assert rows[("Sentiment", "Caller turns by sentiment", "positive")] == 1
    assert rows[("Sentiment", "Caller turns by sentiment", "neutral")] == 2
    assert rows[("Sentiment", "Caller turns by sentiment", "negative")] == 1
    assert rows[("Sentiment", "Caller turns by sentiment", "not labeled")] == 1
    assert rows[("Sentiment", "Calls with final sentiment", "count")] == 2
    assert rows[("Sentiment", "Calls ending negative", "count")] == 1
    assert rows[("Sentiment", "Calls ending negative", "share of labeled calls")] == "50.0%"


def test_command_prints_report_and_writes_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`python -m src.analytics` prints all six groups and the CSV holds the same numbers."""
    logs = tmp_path / "logs"
    _write_calls(logs, _three_calls())
    csv_path = tmp_path / "out" / "report.csv"

    assert main(["--logs-dir", str(logs), "--csv", str(csv_path)]) == 0

    out = capsys.readouterr().out
    for heading in ("Calls", "Language", "Topics", "Scope", "Outcome", "Sentiment", "Speed"):
        assert f"\n{heading}\n" in out
    assert "Average duration (s): 160.0" in out
    assert "End to end (p95 ms): 1900.0" in out
    with csv_path.open(encoding="utf-8", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    from_csv = {(r["group"], r["metric"], r["key"]): r["value"] for r in csv_rows}
    from_report = {key: str(value) for key, value in _as_dict(build_report(_three_calls())).items()}
    assert from_csv == from_report


def test_csv_defaults_to_the_logs_folder(tmp_path: Path) -> None:
    """Without --csv the CSV is written as analytics.csv next to the call files."""
    _write_calls(tmp_path, _three_calls()[:1])
    assert main(["--logs-dir", str(tmp_path)]) == 0
    assert (tmp_path / "analytics.csv").exists()


def test_damaged_files_are_skipped_with_a_warning_naming_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A cut-off file and a file missing fields are named in warnings; the good call is counted."""
    _write_calls(tmp_path, _three_calls()[:1])
    (tmp_path / "cut-off.json").write_text('{"conversation_id": "cut', encoding="utf-8")
    (tmp_path / "no-history.json").write_text('{"conversation_id": "x"}', encoding="utf-8")
    (tmp_path / "a-list.json").write_text("[1, 2]", encoding="utf-8")

    assert main(["--logs-dir", str(tmp_path)]) == 0

    captured = capsys.readouterr()
    assert "cut-off.json" in captured.err
    assert "no-history.json" in captured.err
    assert "a-list.json" in captured.err
    assert "Calls: 3" not in captured.out
    assert "  Calls: 1" in captured.out
    assert "Skipped 3 damaged file(s)" in captured.out


def test_only_damaged_files_reports_no_calls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """When every file is damaged, the warnings appear and the report says there are no calls."""
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    assert main(["--logs-dir", str(tmp_path)]) == 0
    captured = capsys.readouterr()
    assert "broken.json" in captured.err
    assert "No calls found" in captured.out


@pytest.mark.parametrize("folder_name", ["empty", "missing"])
def test_no_calls_says_so_and_writes_no_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], folder_name: str
) -> None:
    """An empty or missing folder gives a clear message, exit code 0 and no CSV."""
    folder = tmp_path / folder_name
    if folder_name == "empty":
        folder.mkdir()
        (folder / "review.jsonl").write_text("{}\n", encoding="utf-8")

    assert main(["--logs-dir", str(folder)]) == 0

    assert "No calls found" in capsys.readouterr().out
    assert not (folder / "analytics.csv").exists()


def test_call_with_no_latency_data(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Null or missing latencies count as no data, not as 0 ms."""
    history = [
        _turn("assistant", "Hello", "en"),
        _turn("user", "Hi", "en"),
        {"role": "assistant", "content": "How can I help?", "language": "en", "timestamp": "x"},
    ]
    call = _call("quiet", history, duration=30, ended="caller_left")

    rows = _as_dict(build_report([call]))
    for stage in ("Speech to text", "LLM first token", "TTS first audio", "End to end"):
        assert rows[("Speed", stage, "turns")] == 0
        assert ("Speed", stage, "median ms") not in rows
    assert rows[("Calls", "Calls", "")] == 1

    _write_calls(tmp_path, [call])
    assert main(["--logs-dir", str(tmp_path)]) == 0
    assert "No latency data in these calls." in capsys.readouterr().out


def test_since_counts_from_midnight_ist(tmp_path: Path) -> None:
    """18:00 UTC on the 17th is 23:30 IST (excluded); 19:00 UTC is 00:30 IST on the 18th."""
    before = _call(
        "late-17", [], duration=10, ended="caller_left", start="2026-12-17T18:00:00+00:00"
    )
    after = _call("early-18", [], duration=20, ended="caller_left",
                  start="2026-12-17T19:00:00+00:00")  # fmt: skip
    _write_calls(tmp_path, [before, after])

    loaded = load_calls(tmp_path, parse_since("2026-12-18"))

    assert [call["conversation_id"] for call in loaded.calls] == ["early-18"]
    assert len(load_calls(tmp_path).calls) == 2


def test_bad_since_date_is_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    """A --since value that is not a date stops with a usage error."""
    with pytest.raises(SystemExit) as exc_info:
        main(["--since", "18/12/2026"])
    assert exc_info.value.code == 2
    assert "--since must be a date" in capsys.readouterr().err


def test_percentile_by_linear_interpolation() -> None:
    """Median and p95 interpolate between the nearest values; one value is its own percentile."""
    assert percentile([42.0], 0.95) == 42.0
    assert percentile([4.0, 1.0, 3.0, 2.0], 0.5) == 2.5
    assert percentile([float(v) for v in range(1, 21)], 0.95) == pytest.approx(19.05)
    with pytest.raises(ValueError):
        percentile([], 0.5)


def test_reads_a_record_written_by_the_call_record_writer(tmp_path: Path) -> None:
    """A real Phase 23 final JSON (from CallRecordWriter.finalize) is read and counted."""
    context = ConversationContext(conversation_id="real-writer")
    writer = CallRecordWriter(context, tmp_path)

    async def call() -> None:
        """Save one exchange with latencies, then hang up."""
        context.add_user_turn("Hello", "en")
        context.attach_turn_metrics("user", "Hello", {"transcription_delay_ms": 250.0}, False)
        context.add_assistant_turn(EN_QUESTION, "en")
        context.attach_turn_metrics(
            "assistant",
            EN_QUESTION,
            {"e2e_latency_ms": 1200.0, "llm_node_ttft_ms": 400.0, "tts_node_ttfb_ms": None},
            False,
        )
        context.entities_extracted["company"] = "Smile Dental"
        await writer.finalize(datetime.now(UTC), 45.0, "caller_left")

    asyncio.run(call())
    loaded = load_calls(tmp_path)

    assert loaded.skipped == []
    rows = _as_dict(build_report(loaded.calls))
    assert rows[("Calls", "Average duration (s)", "")] == 45.0
    assert rows[("Language", "Language questions asked", "total")] == 1
    assert rows[("Outcome", "Calls that captured", "company")] == 1
    assert rows[("Speed", "Speech to text", "median ms")] == 250.0
    assert rows[("Speed", "End to end", "median ms")] == 1200.0
    assert rows[("Speed", "TTS first audio", "turns")] == 0
