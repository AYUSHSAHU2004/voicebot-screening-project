"""Per-call records: one masked JSONL line per turn, a final JSON at hang-up, and recovery.

Each turn line holds the required turn fields, that turn's own history item and the small call
state (everything in ConversationContext except the history). A line therefore costs the same at
minute 1 and minute 30, and the audio loop never re-serializes the whole call. The full context is
written once, in the call_end line at hang-up. After a crash, recover_jsonl rebuilds the final JSON
from the turn lines, with audit results that arrived later as their own lines.

Phone numbers and emails are masked before anything is written, including numbers spoken as
words in English, Hindi and Roman Hindi. Real values stay only in the bookings database.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.conversation_manager import ConversationContext

PHONE_MARK = "[REDACTED_PHONE]"
EMAIL_MARK = "[REDACTED_EMAIL]"
MIN_PHONE_DIGITS = 10

_TIMESTAMP_KEYS = frozenset({"timestamp", "conversation_start_time", "end_time"})
_CONTEXT_FIELDS = tuple(field.name for field in fields(ConversationContext))
_LATENCY_NAMES = (
    "e2e_latency_ms",
    "transcription_delay_ms",
    "llm_node_ttft_ms",
    "tts_node_ttfb_ms",
)

# Written emails. The final lookahead lets an email end a sentence ("... at a@b.com.").
_EMAIL_PATTERN = re.compile(
    r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}(?![\w-])(?!\.[\w-])"
)

# Spoken emails such as "jane dot doe at the rate gmail dot com" or "जेन एट द रेट जीमेल डॉट कॉम".
_LETTERS = r"A-Za-z0-9ऀ-ॣ०-ॿ"
_SPOKEN_WORD = rf"[{_LETTERS}]+(?:[._-][{_LETTERS}]+)*"
_SPOKEN_DOT = r"\s+(?:dot|डॉट|डोट)\s+"
_SPOKEN_JOIN = r"\s+(?:dot|underscore|hyphen|dash|डॉट|डोट|अंडरस्कोर)\s+"
_SPOKEN_AT = (
    r"\s+(?:at\s+the\s+rate(?:\s+of)?|at\s+sign|at|"
    r"[एऐ]ट\s+(?:द|दि|दा)\s+रेट|[एऐ]ट)\s+"
)
_SPOKEN_EMAIL_PATTERN = re.compile(
    rf"(?<![{_LETTERS}])(?P<local>{_SPOKEN_WORD}(?:{_SPOKEN_JOIN}{_SPOKEN_WORD})*)"
    rf"{_SPOKEN_AT}(?P<domain>{_SPOKEN_WORD}(?:{_SPOKEN_DOT}{_SPOKEN_WORD})*)(?![{_LETTERS}])",
    re.IGNORECASE,
)
_DOMAIN_SPLIT = re.compile(rf"{_SPOKEN_DOT}|\.", re.IGNORECASE)
_TLD_PATTERN = re.compile(r"[A-Za-zऀ-ॣ॰-ॿ]{2,}")

# Written phone numbers: ten digits with optional +91 or leading 0, separators allowed.
_PHONE_DIGIT_PATTERN = re.compile(
    r"(?<!\d)(?:\+?\s*91[\s().-]*|0[\s().-]*)?(?:\(?\d[\s().-]*){9}\d(?!\d)"
)
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_TOKEN_PATTERN = re.compile(r"[A-Za-z]+|[ऀ-ॣ॰-ॿ]+|[0-9०-९]+")


def _normalized(word: str) -> str:
    """Return a lookup key that treats composed and decomposed nukta letters alike."""
    return unicodedata.normalize("NFC", word).casefold()


def _word_set(*words: str) -> frozenset[str]:
    """Build a normalized lookup set of spoken words."""
    return frozenset(_normalized(word) for word in words)


# One spoken digit each: English, Roman Hindi, Hindi, and English words in Devanagari script,
# which is how Sarvam often writes English digits inside a Hindi transcript.
_UNIT_WORDS = _word_set(
    "zero", "oh", "nought", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "shunya", "sunya", "shoonya", "ek", "do", "teen", "tin", "char", "chaar", "panch", "paanch",
    "chhe", "chhah", "chah", "che", "chhai", "saat", "aath", "aat", "nau", "nao",
    "शून्य", "शुन्य", "एक", "दो", "तीन", "चार", "पाँच", "पांच", "छह", "छः", "छे", "छै",
    "सात", "आठ", "नौ",
    "ज़ीरो", "जीरो", "ज़ेरो", "वन", "टू", "थ्री", "थ्रि", "फोर", "फ़ोर", "फाइव", "फ़ाइव",
    "फाईव", "सिक्स", "सेवन", "एट", "ऐट", "एइट", "नाइन", "नाईन",
)  # fmt: skip
# Two digits each ("ninety eight" is 98: the unit after a tens word adds nothing).
_TENS_WORDS = _word_set(
    "twenty", "thirty", "forty", "fourty", "fifty", "sixty", "seventy", "eighty", "ninety"
)
_TEEN_WORDS = _word_set(
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen",
)  # fmt: skip
# "double seven" is two digits and "triple five" three: the word adds the extra copies.
_REPEAT_WORDS = {
    _normalized(word): extra
    for word, extra in {"double": 1, "triple": 2, "डबल": 1, "ट्रिपल": 2, "ट्रीपल": 2}.items()
}
# Fillers a caller says inside a number; they neither count nor break the number.
_FILLER_WORDS = _word_set(
    "uh", "uhh", "um", "umm", "er", "erm", "hmm", "and", "aur", "matlab", "और", "मतलब"
)

_NON_FILENAME_CHARACTERS = re.compile(r"[^A-Za-z0-9._-]+")


def mask_sensitive_text(text: str) -> str:
    """Replace emails and phone numbers, written or spoken as words, with safe markers."""
    result = _EMAIL_PATTERN.sub(EMAIL_MARK, text)
    result = _replace_spans(
        result,
        [
            (match.start(), match.end(), EMAIL_MARK)
            for match in _SPOKEN_EMAIL_PATTERN.finditer(result)
            if _looks_like_domain(match.group("domain"))
        ],
    )
    # Devanagari digits map one-to-one onto ASCII digits, so match offsets stay valid.
    ascii_digits = result.translate(_DEVANAGARI_DIGITS)
    result = _replace_spans(
        result,
        [
            (match.start(), match.end(), PHONE_MARK)
            for match in _PHONE_DIGIT_PATTERN.finditer(ascii_digits)
        ],
    )
    return _replace_spans(result, _spoken_phone_spans(result))


def _looks_like_domain(domain: str) -> bool:
    """Return whether a spoken domain has a dot and ends in a letters-only top-level label."""
    labels = _DOMAIN_SPLIT.split(domain)
    return len(labels) >= 2 and _TLD_PATTERN.fullmatch(labels[-1]) is not None


def _spoken_phone_spans(text: str) -> list[tuple[int, int, str]]:
    """Find runs of digits and digit words that add up to at least ten digits.

    A run must hold at least one spoken word: runs of written digits alone are left to the
    digit pattern, so times such as 04:30:00 are not mistaken for a phone number.
    """
    spans: list[tuple[int, int, str]] = []
    run_start: int | None = None
    run_end = 0
    digits = 0
    has_word = False
    after_tens = False

    def close_run() -> None:
        """Mask the current run if it is long enough to be a phone number."""
        if run_start is not None and has_word and digits >= MIN_PHONE_DIGITS:
            spans.append((run_start, run_end, PHONE_MARK))

    for token in _TOKEN_PATTERN.finditer(text):
        word = _normalized(token.group(0))
        if word.isdecimal():
            added = len(word)
        elif word in _UNIT_WORDS:
            added = 0 if after_tens else 1
        elif word in _TENS_WORDS or word in _TEEN_WORDS:
            added = 2
        elif word in _REPEAT_WORDS:
            added = _REPEAT_WORDS[word]
        elif word in _FILLER_WORDS and run_start is not None:
            after_tens = False
            continue
        else:
            close_run()
            run_start, digits, has_word, after_tens = None, 0, False, False
            continue
        if run_start is None:
            run_start = token.start()
        run_end = token.end()
        digits += added
        has_word = has_word or not word.isdecimal()
        after_tens = word in _TENS_WORDS
    close_run()
    return spans


def sanitize_record(value: Any, key: str | None = None) -> Any:
    """Return a detached copy with every string masked, keeping timestamp fields verbatim."""
    if isinstance(value, Mapping):
        return {str(name): sanitize_record(item, str(name)) for name, item in value.items()}
    if isinstance(value, list | tuple):
        return [sanitize_record(item) for item in value]
    if isinstance(value, str):
        return value if key in _TIMESTAMP_KEYS else mask_sensitive_text(value)
    return value


def safe_conversation_name(conversation_id: str) -> str:
    """Return the file name stem for a call, with no phone or email left in it."""
    masked = mask_sensitive_text(conversation_id)
    safe = _NON_FILENAME_CHARACTERS.sub("_", masked).strip("._-")
    return safe or "conversation"


def claim_conversation_id(log_dir: Path | str, conversation_id: str) -> str:
    """Return an id whose record files no earlier or concurrent call in log_dir uses.

    The id is the room name, and some rooms are reused: console mode names every call's room
    "console-room". Without this, later calls would append to the same JSONL and overwrite the
    same JSON. The name is claimed by creating its empty JSONL exclusively, so two calls can
    never claim the same one; later calls get "<room>-2", "<room>-3" and so on.
    """
    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        candidate = conversation_id if number == 1 else f"{conversation_id}-{number}"
        stem = safe_conversation_name(candidate)
        if not (directory / f"{stem}.json").exists():
            try:
                with (directory / f"{stem}.jsonl").open("x", encoding="utf-8"):
                    return candidate
            except FileExistsError:
                pass
        number += 1


class CallRecordWriter:
    """Write one call's masked turn lines and final summary without blocking audio."""

    def __init__(
        self,
        context: ConversationContext,
        log_dir: Path | str,
        logger: logging.Logger | None = None,
    ) -> None:
        """Bind per-call paths, state and the write lock to the supplied context."""
        self.context = context
        self.logger = logger or logging.getLogger("callsathi.records")
        self.safe_name = safe_conversation_name(context.conversation_id)
        self.jsonl_path = Path(log_dir) / f"{self.safe_name}.jsonl"
        self.json_path = Path(log_dir) / f"{self.safe_name}.json"
        self._write_lock = asyncio.Lock()

    def schedule_turn(self, history_index: int) -> asyncio.Task[None] | None:
        """Queue a turn line for a background write, once per history index."""
        runtime = self.context.runtime_state()
        if not 0 <= history_index < len(self.context.conversation_history):
            return None
        if (
            history_index in runtime.scheduled_record_turn_indices
            or history_index in runtime.written_record_turn_indices
        ):
            return None
        runtime.scheduled_record_turn_indices.add(history_index)
        task = asyncio.create_task(
            self._write_turn_after_turn_ends(history_index),
            name=f"callsathi-record-{self.safe_name}-{history_index}",
        )
        runtime.recording_tasks.add(task)
        task.add_done_callback(runtime.recording_tasks.discard)
        return task

    async def append_audit_result(
        self,
        turn_number: int,
        history_index: int,
        result: Mapping[str, object],
    ) -> None:
        """Append a finished audit as a later line linked to its turn number and history item."""
        await self.wait_for_pending_turns()
        event = {
            "record_type": "audit",
            "timestamp": datetime.now(UTC).isoformat(),
            "turn_number": turn_number,
            "history_index": history_index,
            "result": dict(result),
        }
        await self._append_event(sanitize_record(event))

    async def wait_for_pending_turns(self) -> None:
        """Wait until this call's queued turn writes have finished or logged an error."""
        while tasks := tuple(self.context.runtime_state().recording_tasks):
            await asyncio.gather(*tasks, return_exceptions=True)

    async def finalize(
        self,
        end_time: datetime,
        duration_seconds: float,
        ended_reason: str,
        call_summary: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """Write missing turn lines, the optional summary, and the final JSON record."""
        for _ in range(2):
            for history_index in range(len(self.context.conversation_history)):
                self.schedule_turn(history_index)
            await self.wait_for_pending_turns()
            if len(self.context.runtime_state().written_record_turn_indices) == len(
                self.context.conversation_history
            ):
                break
        snapshot = _context_snapshot(self.context)
        end_iso = end_time.astimezone(UTC).isoformat()
        payload = _build_payload_from_snapshot(
            snapshot,
            end_time=end_iso,
            duration_seconds=duration_seconds,
            ended_reason=ended_reason,
            call_summary=call_summary,
        )
        end_event = {
            "record_type": "call_end",
            "timestamp": end_iso,
            "end_time": end_iso,
            "duration_seconds": payload["duration_seconds"],
            "ended_reason": ended_reason,
            "context_snapshot": snapshot,
            "call_summary": payload["call_summary"],
        }
        await self._append_event(end_event)
        await asyncio.to_thread(_write_final_json, self.json_path, payload)
        return payload

    async def _write_turn_after_turn_ends(self, history_index: int) -> None:
        """Yield once to LiveKit's item callback, then append the finished turn's line."""
        await asyncio.sleep(0)
        try:
            if history_index >= len(self.context.conversation_history):
                return
            event = sanitize_record(build_turn_record(self.context, history_index))
            await self._append_event(event)
            self.context.runtime_state().written_record_turn_indices.add(history_index)
        except Exception:
            self.context.runtime_state().scheduled_record_turn_indices.discard(history_index)
            self.logger.exception("call_record_turn_write_failed history_index=%s", history_index)

    async def _append_event(self, event: Mapping[str, object]) -> None:
        """Serialize appends for this call and do the file work in a worker thread."""
        async with self._write_lock:
            await asyncio.to_thread(_append_jsonl_event, self.jsonl_path, event)


def build_turn_record(context: ConversationContext, history_index: int) -> dict[str, object]:
    """Build one unmasked turn line: the required fields, the history item and the call state."""
    history = context.conversation_history
    turn = history[history_index]
    role = str(turn.get("role", "unknown"))
    caller_index = (
        history_index if role == "user" else _preceding_user_index(history, history_index)
    )
    caller_turn = history[caller_index] if caller_index is not None else {}
    metrics = turn.get("metrics")
    metrics = metrics if isinstance(metrics, Mapping) else {}
    event: dict[str, object] = {
        "record_type": "turn",
        "timestamp": turn.get("timestamp") or datetime.now(UTC).isoformat(),
        "turn_number": _caller_turn_number(history, caller_index),
        "history_index": history_index,
        "role": role,
        "text": turn.get("content", ""),
        "language": turn.get("language"),
        "detection_confidence": caller_turn.get("detection_confidence"),
        "topic": caller_turn.get("topic"),
        "scope_result": caller_turn.get("scope_result"),
        **{name: metrics.get(name) for name in _LATENCY_NAMES},
        "interrupted": bool(turn.get("caller_interrupted", turn.get("interrupted", False))),
        "providers": turn.get("providers"),
        "item": turn,
        "state": _state_snapshot(context),
    }
    return event


def build_final_payload(
    context: ConversationContext,
    *,
    end_time: datetime,
    duration_seconds: float,
    ended_reason: str,
) -> dict[str, object]:
    """Build the final record: full context plus end, escalation, violations and booking."""
    return _build_payload_from_snapshot(
        _context_snapshot(context),
        end_time=end_time.astimezone(UTC).isoformat(),
        duration_seconds=duration_seconds,
        ended_reason=ended_reason,
    )


def recover_jsonl(
    jsonl_path: Path | str, output_path: Path | str | None = None
) -> dict[str, object] | None:
    """Rebuild and save a call's final JSON from its JSONL lines; None if nothing to rebuild.

    A call that ended normally is rebuilt from its call_end line. A call that crashed is rebuilt
    from its turn lines and audit lines, and is marked ended_reason "recovered_after_crash".
    A half-written last line is skipped.
    """
    source = Path(jsonl_path)
    if not source.exists():
        return None
    events = _read_events(source)
    call_end = next(
        (
            event
            for event in reversed(events)
            if event.get("record_type") == "call_end"
            and isinstance(event.get("context_snapshot"), dict)
        ),
        None,
    )
    if call_end is not None:
        snapshot = dict(call_end["context_snapshot"])  # type: ignore[arg-type]
        history = snapshot.get("conversation_history")
        history = history if isinstance(history, list) else []
        _apply_audits(events, lambda index: history[index] if 0 <= index < len(history) else None)
        end_time = str(call_end.get("end_time") or call_end.get("timestamp"))
        duration_seconds = float(call_end.get("duration_seconds") or 0.0)
        ended_reason = str(call_end.get("ended_reason") or "agent_stopped")
        raw_summary = call_end.get("call_summary")
        call_summary = raw_summary if isinstance(raw_summary, Mapping) else None
    else:
        rebuilt = _snapshot_from_turn_lines(events)
        if rebuilt is None:
            return None
        snapshot = rebuilt
        end_time = _last_event_timestamp(events, snapshot)
        duration_seconds = _recovered_duration(snapshot, end_time)
        ended_reason = "recovered_after_crash"
        call_summary = None
    payload = _build_payload_from_snapshot(
        snapshot,
        end_time=end_time,
        duration_seconds=duration_seconds,
        ended_reason=ended_reason,
        call_summary=call_summary,
    )
    destination = Path(output_path) if output_path is not None else source.with_suffix(".json")
    _write_final_json(destination, payload)
    return payload


def _read_events(source: Path) -> list[dict[str, object]]:
    """Read every complete JSON object line, skipping a line cut short by a crash."""
    events: list[dict[str, object]] = []
    with source.open("r", encoding="utf-8") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                events.append(event)
    return events


def _snapshot_from_turn_lines(events: list[dict[str, object]]) -> dict[str, object] | None:
    """Rebuild a context snapshot from turn lines and audit lines; None if no turn was written."""
    items: dict[int, dict[str, object]] = {}
    state: dict[str, object] | None = None
    for event in events:
        if event.get("record_type") != "turn":
            continue
        history_index = event.get("history_index")
        item = event.get("item")
        if isinstance(history_index, int) and isinstance(item, dict):
            items[history_index] = dict(item)
        if isinstance(event.get("state"), dict):
            state = event["state"]  # type: ignore[assignment]
    if state is None:
        return None
    _apply_audits(events, items.get)
    history = [items[index] for index in sorted(items)]
    snapshot: dict[str, object] = {
        name: history if name == "conversation_history" else state.get(name)
        for name in _CONTEXT_FIELDS
    }
    has_sentiment, latest_sentiment = _latest_audited_sentiment(events)
    if has_sentiment:
        snapshot["sentiment"] = latest_sentiment
    snapshot["_runtime"] = state.get("_runtime", {})
    return snapshot


def _apply_audits(
    events: list[dict[str, object]],
    find_item: Callable[[int], dict[str, object] | None],
) -> None:
    """Attach each audit line's result to the history item it is linked to."""
    for event in events:
        if event.get("record_type") != "audit":
            continue
        history_index = event.get("history_index")
        result = event.get("result")
        if isinstance(history_index, int) and isinstance(result, dict):
            item = find_item(history_index)
            if isinstance(item, dict):
                item["audit"] = result
            if "sentiment" not in result:
                continue
            sentiment = result.get("sentiment")
            sentiment = sentiment if sentiment in ("positive", "neutral", "negative") else None
            caller_item = next(
                (
                    candidate
                    for index in range(history_index - 1, -1, -1)
                    if isinstance(candidate := find_item(index), dict)
                    and candidate.get("role") == "user"
                ),
                None,
            )
            if isinstance(caller_item, dict):
                caller_item["sentiment"] = sentiment


def _latest_audited_sentiment(events: list[dict[str, object]]) -> tuple[bool, str | None]:
    """Return the highest-numbered caller turn's audit sentiment, including an explicit null."""
    candidates = [
        (event.get("turn_number"), event["result"].get("sentiment"))
        for event in events
        if event.get("record_type") == "audit"
        and isinstance(event.get("turn_number"), int)
        and isinstance(event.get("result"), dict)
        and "sentiment" in event["result"]
    ]
    if not candidates:
        return False, None
    _turn_number, sentiment = max(candidates, key=lambda item: item[0])
    if sentiment in ("positive", "neutral", "negative"):
        return True, sentiment
    return True, None


def _build_payload_from_snapshot(
    context_snapshot: Mapping[str, object],
    *,
    end_time: str,
    duration_seconds: float,
    ended_reason: str,
    call_summary: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Give normal saves and recovery the same final-record shape, including a summary."""
    payload = dict(context_snapshot)
    runtime_data = payload.pop("_runtime", {})
    if not isinstance(runtime_data, Mapping):
        runtime_data = {}
    payload.update(
        {
            "end_time": end_time,
            "duration_seconds": round(max(0.0, duration_seconds), 3),
            "ended_reason": ended_reason,
            "escalation": {
                "escalated": payload.get("escalated", False),
                "reason": payload.get("escalation_reason"),
                "turn_number": payload.get("escalation_turn_number"),
            },
            "violations": runtime_data.get("scope_violations", []),
            "booking_reference": runtime_data.get("latest_booking_reference"),
            "false_interruptions": runtime_data.get("false_interruption_count", 0),
            "stt_handovers": runtime_data.get("stt_handovers", 0),
            "call_summary": dict(call_summary) if call_summary is not None else None,
        }
    )
    return sanitize_record(payload)


def _state_snapshot(context: ConversationContext) -> dict[str, object]:
    """Return every context field except the history, plus violations and booking reference."""
    state: dict[str, object] = {}
    for name in _CONTEXT_FIELDS:
        if name == "conversation_history":
            continue
        value = getattr(context, name)
        state[name] = value.isoformat() if isinstance(value, datetime) else value
    runtime = context.runtime_state()
    state["_runtime"] = {
        "scope_violations": runtime.scope_violations,
        "latest_booking_reference": runtime.latest_booking_reference,
        "false_interruption_count": runtime.false_interruption_count,
        "stt_handovers": runtime.stt_handovers,
    }
    return state


def _context_snapshot(context: ConversationContext) -> dict[str, object]:
    """Return a detached, masked snapshot of the full context; used once, at hang-up."""
    payload = json.loads(context.export_json(indent=None))
    runtime = context.runtime_state()
    payload["_runtime"] = {
        "scope_violations": runtime.scope_violations,
        "latest_booking_reference": runtime.latest_booking_reference,
        "false_interruption_count": runtime.false_interruption_count,
        "stt_handovers": runtime.stt_handovers,
    }
    return sanitize_record(payload)


def _preceding_user_index(history: list[dict[str, object]], history_index: int) -> int | None:
    """Find the most recent caller item at or before a reply's history index."""
    for index in range(history_index, -1, -1):
        if history[index].get("role") == "user":
            return index
    return None


def _caller_turn_number(history: list[dict[str, object]], caller_index: int | None) -> int:
    """Count caller turns up to the given caller item; the greeting is turn zero."""
    if caller_index is None:
        return 0
    return sum(1 for turn in history[: caller_index + 1] if turn.get("role") == "user")


def _last_event_timestamp(events: list[dict[str, object]], snapshot: Mapping[str, object]) -> str:
    """Return the last written line's timestamp, falling back to the call start."""
    for event in reversed(events):
        value = event.get("timestamp")
        if isinstance(value, str):
            return value
    start = snapshot.get("conversation_start_time")
    return str(start or datetime.now(UTC).isoformat())


def _recovered_duration(snapshot: Mapping[str, object], end_time: str) -> float:
    """Estimate a crashed call's duration from its start to its last written line."""
    start = snapshot.get("conversation_start_time")
    if not isinstance(start, str):
        return 0.0
    try:
        return max(
            0.0, (datetime.fromisoformat(end_time) - datetime.fromisoformat(start)).total_seconds()
        )
    except ValueError:
        return 0.0


def _replace_spans(text: str, spans: list[tuple[int, int, str]]) -> str:
    """Replace non-overlapping ranges from right to left so earlier offsets stay valid."""
    result = text
    last_start = len(text) + 1
    for start, end, replacement in sorted(spans, reverse=True):
        if end <= last_start:
            result = result[:start] + replacement + result[end:]
            last_start = start
    return result


def _append_jsonl_event(path: Path, event: Mapping[str, object]) -> None:
    """Append one JSON line, then flush and fsync it so a crash cannot lose it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _write_final_json(path: Path, payload: Mapping[str, object]) -> None:
    """Write the final JSON through a temporary file and an atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
