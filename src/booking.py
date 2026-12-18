"""SQLite booking storage and per-call meeting confirmation flow."""

import re
import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, timezone
from pathlib import Path

from config.scenario import BookingConfig, ScenarioConfig
from src.conversation_manager import ConversationContext, _ConversationRuntime

IST = timezone(timedelta(hours=5, minutes=30), name="IST")


class SlotUnavailableError(ValueError):
    """Raised when a slot is missing, in the past, or already booked."""


@dataclass(frozen=True)
class BookingSlot:
    """A persisted slot with UTC start and end timestamps."""

    slot_id: int
    start_utc: datetime
    end_utc: datetime

    def label(self, language: str) -> str:
        """Return this slot's full weekday, date and time in the requested language."""
        local = self.start_utc.astimezone(IST)
        date_label = _date_label(local.date(), language)
        hour = local.hour % 12 or 12
        minute = f":{local.minute:02d}" if local.minute else ""
        if language == "hi":
            period = "सुबह" if local.hour < 12 else "दोपहर" if local.hour < 17 else "शाम"
            return f"{date_label}, {period} {hour}{minute} बजे आईएसटी"
        if language != "en":
            raise ValueError("language must be 'en' or 'hi'")
        period = "AM" if local.hour < 12 else "PM"
        return f"{date_label} at {hour}{minute} {period} IST"


@dataclass(frozen=True)
class Booking:
    """A successfully stored booking and its short caller-facing reference."""

    reference: str
    slot: BookingSlot


BUSY_TIMEOUT_MS = 30000


@contextmanager
def _connect(database_path: Path | str) -> Iterator[sqlite3.Connection]:
    """Open one SQLite connection for a single operation and always close it.

    sqlite3's own `with connection:` only commits or rolls back; it never closes, so every
    lookup used to leave a connection open. Several calls share this database file, so each
    waits up to 30 s for another call's write (busy timeout) instead of failing at once.
    """
    connection = sqlite3.connect(
        str(database_path), timeout=BUSY_TIMEOUT_MS / 1000, isolation_level=None
    )
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        yield connection
    finally:
        connection.close()


def initialize_database(database_path: Path | str) -> None:
    """Create slot and booking tables with a database-enforced unique slot booking."""
    target = Path(database_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with _connect(target) as connection:
        # WAL lets calls read slots while another call writes a booking. The setting is stored
        # in the database file, so this only changes something the first time.
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS slots (
                id INTEGER PRIMARY KEY,
                start_utc TEXT NOT NULL UNIQUE,
                end_utc TEXT NOT NULL,
                CHECK (start_utc < end_utc)
            );
            CREATE TABLE IF NOT EXISTS bookings (
                id INTEGER PRIMARY KEY,
                reference TEXT NOT NULL UNIQUE,
                slot_id INTEGER NOT NULL UNIQUE REFERENCES slots(id),
                caller_name TEXT,
                caller_phone TEXT,
                created_utc TEXT NOT NULL,
                escalation_reason TEXT
            );
            """
        )
        booking_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(bookings)").fetchall()
        }
        if "escalation_reason" not in booking_columns:
            try:
                connection.execute("ALTER TABLE bookings ADD COLUMN escalation_reason TEXT")
            except sqlite3.OperationalError as exc:
                # Another call upgraded the same old database a moment earlier.
                if "duplicate column name" not in str(exc):
                    raise


def seed_weekday_slots(
    database_path: Path | str,
    now: datetime | None = None,
    horizon_days: int = 14,
    slot_duration_minutes: int = 30,
) -> int:
    """Fill the next 14 IST calendar days with future weekday slots from 10:00 to 18:00."""
    if horizon_days < 1 or slot_duration_minutes < 1 or 480 % slot_duration_minutes:
        raise ValueError("horizon and slot duration must be positive and divide an eight-hour day")
    current = _as_utc(now or datetime.now(UTC)).astimezone(IST)
    initialize_database(database_path)
    rows: list[tuple[str, str]] = []
    for offset in range(horizon_days):
        slot_date = current.date() + timedelta(days=offset)
        if slot_date.weekday() >= 5:
            continue
        for minute_of_day in range(10 * 60, 18 * 60, slot_duration_minutes):
            local_start = datetime.combine(
                slot_date, time(minute_of_day // 60, minute_of_day % 60), IST
            )
            local_end = local_start + timedelta(minutes=slot_duration_minutes)
            start_utc = local_start.astimezone(UTC)
            if start_utc <= current.astimezone(UTC):
                continue
            rows.append((_utc_text(start_utc), _utc_text(local_end.astimezone(UTC))))

    with _connect(database_path) as connection:
        cursor = connection.executemany(
            "INSERT OR IGNORE INTO slots (start_utc, end_utc) VALUES (?, ?)", rows
        )
    return max(cursor.rowcount, 0)


def get_available_slots(
    database_path: Path | str,
    requested_date: str | date | None = None,
    limit: int = 3,
    now: datetime | None = None,
) -> list[BookingSlot]:
    """Read up to three free future slots, optionally restricted to one IST date."""
    if limit < 1:
        raise ValueError("limit must be at least one")
    current_utc = _as_utc(now or datetime.now(UTC))
    initialize_database(database_path)
    local_today = current_utc.astimezone(IST).date()
    if requested_date is None:
        lower = _utc_text(current_utc)
        upper = None
    else:
        selected_date = _parse_date(requested_date)
        if selected_date < local_today or selected_date.weekday() >= 5:
            return []
        lower = _utc_text(datetime.combine(selected_date, time.min, IST).astimezone(UTC))
        upper = _utc_text(
            datetime.combine(selected_date + timedelta(days=1), time.min, IST).astimezone(UTC)
        )

    sql = (
        "SELECT s.id, s.start_utc, s.end_utc FROM slots AS s "
        "WHERE s.start_utc >= ? AND NOT EXISTS "
        "(SELECT 1 FROM bookings AS b WHERE b.slot_id = s.id)"
    )
    values: list[object] = [lower]
    if upper is not None:
        sql += " AND s.start_utc < ?"
        values.append(upper)
    sql += " ORDER BY s.start_utc LIMIT ?"
    values.append(min(limit, 3))
    with _connect(database_path) as connection:
        rows = connection.execute(sql, values).fetchall()
    return [
        BookingSlot(
            slot_id=row["id"],
            start_utc=datetime.fromisoformat(row["start_utc"]),
            end_utc=datetime.fromisoformat(row["end_utc"]),
        )
        for row in rows
    ]


def create_booking(
    database_path: Path | str,
    slot_id: int,
    *,
    confirmed: bool,
    caller_name: str | None = None,
    caller_phone: str | None = None,
    escalation_reason: str | None = None,
    now: datetime | None = None,
) -> Booking:
    """Atomically book a caller-confirmed, future slot or raise a typed conflict."""
    if not confirmed:
        raise ValueError("caller confirmation is required before booking")
    current_utc = _as_utc(now or datetime.now(UTC))
    initialize_database(database_path)
    with _connect(database_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT id, start_utc, end_utc FROM slots WHERE id = ?", (slot_id,)
        ).fetchone()
        if row is None or datetime.fromisoformat(row["start_utc"]) <= current_utc:
            connection.rollback()
            raise SlotUnavailableError("The selected slot is missing or no longer available.")
        reference = secrets.token_hex(3).upper()
        try:
            connection.execute(
                "INSERT INTO bookings "
                "(reference, slot_id, caller_name, caller_phone, created_utc, escalation_reason) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    reference,
                    slot_id,
                    caller_name,
                    caller_phone,
                    _utc_text(current_utc),
                    escalation_reason,
                ),
            )
        except sqlite3.IntegrityError as exc:
            connection.rollback()
            if "UNIQUE constraint failed: bookings.slot_id" in str(exc):
                raise SlotUnavailableError("The selected slot has already been booked.") from exc
            raise
        connection.commit()
    return Booking(
        reference=reference,
        slot=BookingSlot(
            slot_id=row["id"],
            start_utc=datetime.fromisoformat(row["start_utc"]),
            end_utc=datetime.fromisoformat(row["end_utc"]),
        ),
    )


def process_booking_turn(
    context: ConversationContext,
    scenario: ScenarioConfig,
    text: str,
    now: datetime | None = None,
) -> None:
    """Update per-call date and slot confirmation state from one caller transcript."""
    booking_config = scenario.booking
    if booking_config is None:
        return
    runtime = context.runtime_state()
    language = context.current_language
    current_date = _as_utc(now or datetime.now(UTC)).astimezone(IST).date()
    lowered = text.casefold()

    if runtime.awaiting_explicit_booking_date:
        selected_date = _parse_spoken_date(text)
        if selected_date is None:
            prompt = (
                booking_config.prompts.escalation_clarify_full_date
                if runtime.escalation_booking_active
                else booking_config.prompts.clarify_full_date
            )
            runtime.pending_booking_prompt = prompt.model_dump()[language]
        else:
            runtime.awaiting_explicit_booking_date = False
            runtime.pending_booking_date_confirmation = selected_date.isoformat()
            confirm_date = (
                booking_config.prompts.escalation_confirm_date
                if runtime.escalation_booking_active
                else booking_config.prompts.confirm_date
            )
            runtime.pending_booking_prompt = confirm_date.model_dump()[language].format(
                date=_date_label(selected_date, language)
            )
        return

    if runtime.pending_booking_date_confirmation is not None:
        if _is_affirmative(text):
            confirmed_date = runtime.pending_booking_date_confirmation
            runtime.confirmed_booking_date = confirmed_date
            runtime.pending_booking_date_confirmation = None
            booking_subject = "sales call" if runtime.escalation_booking_active else "meeting"
            _append_runtime_instruction(
                runtime,
                f"The caller confirmed the exact {booking_subject} date {confirmed_date}. "
                "Check slots only for that date, then ask which exact slot they want.",
            )
        elif _is_negative(text):
            runtime.pending_booking_date_confirmation = None
            runtime.confirmed_booking_date = None
            runtime.awaiting_explicit_booking_date = True
            prompt = (
                booking_config.prompts.escalation_clarify_full_date
                if runtime.escalation_booking_active
                else booking_config.prompts.clarify_full_date
            )
            runtime.pending_booking_prompt = prompt.model_dump()[language]
        else:
            runtime.pending_booking_prompt = _ambiguous_date_prompt(
                booking_config,
                language,
                runtime.pending_booking_date_confirmation,
                current_date,
                escalation_booking=runtime.escalation_booking_active,
            )
        return

    if runtime.pending_booking_slot_id is not None:
        if _is_affirmative(text):
            runtime.confirmed_booking_slot_id = runtime.pending_booking_slot_id
            runtime.pending_booking_slot_id = None
            booking_subject = "sales call" if runtime.escalation_booking_active else "meeting"
            _append_runtime_instruction(
                runtime,
                f"The caller confirmed the exact offered {booking_subject} slot. "
                "Call book_meeting for that slot now; do not offer an email or text message.",
            )
        elif _is_negative(text):
            runtime.pending_booking_slot_id = None
            runtime.confirmed_booking_slot_id = None
            _append_runtime_instruction(
                runtime,
                "The caller declined that slot. Do not book it; offer another available slot.",
            )
        else:
            slot = _offered_slot(runtime.offered_booking_slots, runtime.pending_booking_slot_id)
            if slot is not None:
                runtime.pending_booking_prompt = _slot_confirmation_line(
                    booking_config, runtime, language, _slot_label(slot, language)
                )
        return

    ambiguous_kind = _ambiguous_relative_day(lowered)
    if ambiguous_kind is not None and has_booking_request(text):
        past_offset, future_offset = (1, 1) if ambiguous_kind == "kal" else (2, 2)
        future_date = current_date + timedelta(days=future_offset)
        runtime.confirmed_booking_date = None
        runtime.pending_booking_date_confirmation = future_date.isoformat()
        runtime.offered_booking_slots.clear()
        runtime.pending_booking_prompt = _ambiguous_date_prompt(
            booking_config,
            language,
            future_date.isoformat(),
            current_date,
            past_offset,
            escalation_booking=runtime.escalation_booking_active,
        )
        return

    if not runtime.offered_booking_slots:
        return
    selected_slot = _select_offered_slot(text, runtime.offered_booking_slots)
    if selected_slot is None:
        return
    slot_id = int(selected_slot["slot_id"])
    runtime.offered_booking_slots.clear()
    runtime.confirmed_booking_slot_id = None
    if _is_affirmative(text):
        runtime.confirmed_booking_slot_id = slot_id
        runtime.confirmed_offered_slot_ids.add(slot_id)
        booking_subject = "sales call" if runtime.escalation_booking_active else "meeting"
        _append_runtime_instruction(
            runtime,
            f"The caller explicitly selected and confirmed an offered {booking_subject} slot. "
            "Call book_meeting for that slot; do not offer an email or text message.",
        )
    else:
        runtime.pending_booking_slot_id = slot_id
        runtime.confirmed_offered_slot_ids.add(slot_id)
        runtime.pending_booking_prompt = _slot_confirmation_line(
            booking_config, runtime, language, _slot_label(selected_slot, language)
        )


def booking_system_instruction(
    context: ConversationContext,
    scenario: ScenarioConfig,
    now: datetime | None = None,
) -> str:
    """Build turn-specific booking rules with the current full date and weekday in IST."""
    if scenario.booking is None:
        return ""
    current_date = _as_utc(now or datetime.now(UTC)).astimezone(IST).date()
    date_en = _date_label(current_date, "en")
    date_hi = _date_label(current_date, "hi")
    instruction = (
        f"Current date in IST: {date_en} ({date_hi}). Use this date for all relative-date work. "
        "Use check_slots before offering availability. Read the complete weekday, date, and IST "
        "time for every option, and never book until the caller confirms the exact date and slot. "
        "If the caller says Hindi ‘kal’ or ‘parso’, use the configured clarification line that "
        "states both possible full dates and wait for a clear yes before checking or booking. "
        "A booking is only complete after book_meeting succeeds. Speak the returned reference "
        "exactly, then repeat that same reference exactly once. Never offer or promise an email, "
        "SMS, text, or other message. If a booking tool reports a database failure, say its "
        "configured apology and give the configured sales contact."
    )
    if context.runtime_state().escalation_booking_active:
        escalation_slots = scenario.booking.prompts.escalation_call_slot
        escalation_confirmations = scenario.booking.prompts.escalation_confirm_slot
        instruction += (
            " This booking is a call with the sales team. Use these exact configured slot and "
            "confirmation lines, replacing {slot} with the full weekday, date, and IST time: "
            f"English slot {escalation_slots.en!r}; Hindi slot {escalation_slots.hi!r}; "
            f"English confirmation {escalation_confirmations.en!r}; "
            f"Hindi confirmation {escalation_confirmations.hi!r}. Never imply someone will "
            "call immediately. "
            "If no slot is free or booking fails, "
            "call get_sales_contact and read its configured result."
        )
    return instruction


def _slot_confirmation_line(
    booking: BookingConfig,
    runtime: _ConversationRuntime,
    language: str,
    slot_label: str,
) -> str:
    """Format the ordinary booking confirmation or the configured escalation-call line."""
    prompt = (
        booking.prompts.escalation_confirm_slot
        if runtime.escalation_booking_active
        else booking.prompts.confirm_slot
    )
    return prompt.model_dump()[language].format(slot=slot_label)


def _ambiguous_date_prompt(
    scenario: BookingConfig,
    language: str,
    future_date_text: str,
    current_date: date,
    past_offset: int = 1,
    escalation_booking: bool = False,
) -> str:
    """Format the YAML clarification with full past and future weekday dates."""
    prompts = scenario.prompts
    if escalation_booking:
        ambiguous_line = (
            prompts.escalation_ambiguous_kal
            if past_offset == 1
            else prompts.escalation_ambiguous_parso
        )
    else:
        ambiguous_line = prompts.ambiguous_kal if past_offset == 1 else prompts.ambiguous_parso
    past_date = current_date - timedelta(days=past_offset)
    future_date = date.fromisoformat(future_date_text)
    return ambiguous_line.model_dump()[language].format(
        past_date=_date_label(past_date, language),
        future_date=_date_label(future_date, language),
    )


def _date_label(value: date, language: str) -> str:
    """Format a date with an explicit weekday and month in English or Hindi."""
    if language == "en":
        return f"{value.strftime('%A')}, {value.day} {value.strftime('%B')} {value.year}"
    if language != "hi":
        raise ValueError("language must be 'en' or 'hi'")
    weekdays = ("सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार")
    months = (
        "जनवरी",
        "फ़रवरी",
        "मार्च",
        "अप्रैल",
        "मई",
        "जून",
        "जुलाई",
        "अगस्त",
        "सितंबर",
        "अक्टूबर",
        "नवंबर",
        "दिसंबर",
    )
    return f"{weekdays[value.weekday()]}, {value.day} {months[value.month - 1]} {value.year}"


def _parse_date(value: str | date) -> date:
    """Parse a supplied calendar date without accepting relative or partial dates."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(value)


def _parse_spoken_date(text: str) -> date | None:
    """Parse a full ISO, English month-name, or Devanagari month-name calendar date."""
    normalized = text.translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    iso_match = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", normalized)
    if iso_match:
        try:
            return date.fromisoformat(iso_match.group(1))
        except ValueError:
            return None
    weekdays = "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday"
    months = "January|February|March|April|May|June|July|August|September|October|November|December"
    english_patterns = (
        rf"(?:{weekdays}[, ]+)?({months})\s+(\d{{1,2}}),?\s+(20\d{{2}})",
        rf"(?:{weekdays}[, ]+)?(\d{{1,2}})\s+({months})\s+(20\d{{2}})",
    )
    for pattern in english_patterns:
        match = re.search(pattern, normalized, re.IGNORECASE)
        if match is None:
            continue
        groups = match.groups()[-3:]
        first, second, year_text = groups
        date_text = (
            f"{first} {second} {year_text}" if first.isalpha() else f"{second} {first} {year_text}"
        )
        try:
            return datetime.strptime(date_text, "%B %d %Y").date()
        except ValueError:
            continue
    devanagari_months = {
        "जनवरी": 1,
        "फ़रवरी": 2,
        "फरवरी": 2,
        "मार्च": 3,
        "अप्रैल": 4,
        "मई": 5,
        "जून": 6,
        "जुलाई": 7,
        "अगस्त": 8,
        "सितंबर": 9,
        "अक्टूबर": 10,
        "नवंबर": 11,
        "दिसंबर": 12,
    }
    devanagari_match = re.search(
        r"(?<!\d)(\d{1,2})\s*(जनवरी|फ़रवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|"
        r"सितंबर|अक्टूबर|नवंबर|दिसंबर)\s*(20\d{2})(?!\d)",
        normalized,
    )
    if devanagari_match:
        day_number = int(devanagari_match.group(1))
        month_number = devanagari_months[devanagari_match.group(2)]
        year_number = int(devanagari_match.group(3))
        try:
            return date(year_number, month_number, day_number)
        except ValueError:
            return None
    return None


def _as_utc(value: datetime) -> datetime:
    """Require timezone-aware timestamps and normalize them to UTC."""
    if value.tzinfo is None:
        raise ValueError("datetime values must include a timezone")
    return value.astimezone(UTC)


def _utc_text(value: datetime) -> str:
    """Serialize an aware datetime as ISO-8601 UTC text for SQLite comparisons."""
    return _as_utc(value).isoformat(timespec="seconds")


def _ambiguous_relative_day(text: str) -> str | None:
    """Recognize Roman Hindi and Devanagari forms of the ambiguous kal/parso words."""
    if re.search(r"(?<![a-z])kal(?![a-z])|कल", text):
        return "kal"
    if re.search(r"(?<![a-z])parso(?![a-z])|परसों", text):
        return "parso"
    return None


def has_booking_request(text: str) -> bool:
    """Return whether the turn mentions arranging a meeting, demo, or appointment."""
    lowered = text.casefold()
    return bool(
        re.search(
            r"\b(?:book|booking|schedule|meeting|demo|appointment|slot)\b|"
            r"बुक|तय|मीटिंग|डेमो|अपॉइंटमेंट",
            lowered,
        )
    )


def _is_affirmative(text: str) -> bool:
    """Recognize short English, Roman Hindi, and Devanagari confirmations."""
    return bool(
        re.search(
            r"\b(?:yes|yeah|yep|correct|right|haan|han|hanji|bilkul|theek|ji)\b|"
            r"हाँ|हां|जी|बिल्कुल|ठीक|सही",
            text.casefold(),
        )
    )


def _is_negative(text: str) -> bool:
    """Recognize short English, Roman Hindi, and Devanagari declines."""
    return bool(re.search(r"\b(?:no|nope|nah|nahi|nahin)\b|नहीं|नही|मत", text.casefold()))


def _select_offered_slot(text: str, offered: list[dict[str, object]]) -> dict[str, object] | None:
    """Match an offered slot by option number, ordinal, or its displayed date label."""
    lowered = text.casefold()
    standalone_option = re.fullmatch(r"\s*([1-3])\s*", lowered)
    if standalone_option is not None:
        option_index = int(standalone_option.group(1)) - 1
        return offered[option_index] if option_index < len(offered) else None
    ordinals = (
        (r"\b(?:first|1st|one|option 1|slot 1|pehla|pehli)\b|पहला|पहली", 0),
        (r"\b(?:second|2nd|two|option 2|slot 2|doosra|doosri)\b|दूसरा|दूसरी", 1),
        (r"\b(?:third|3rd|three|option 3|slot 3|teesra|teesri)\b|तीसरा|तीसरी", 2),
    )
    matches = [index for pattern, index in ordinals if re.search(pattern, lowered)]
    if len(matches) == 1 and matches[0] < len(offered):
        return offered[matches[0]]
    for slot in offered:
        labels = (str(slot.get("label_en", "")), str(slot.get("label_hi", "")))
        if any(label and label.casefold() in lowered for label in labels):
            return slot
    return None


def _offered_slot(slots: list[dict[str, object]], slot_id: int) -> dict[str, object] | None:
    """Find a previously offered slot by its database id."""
    return next((slot for slot in slots if int(slot["slot_id"]) == slot_id), None)


def _slot_label(slot: dict[str, object], language: str) -> str:
    """Read the language-specific spoken label from a saved offered-slot record."""
    key = "label_hi" if language == "hi" else "label_en"
    return str(slot[key])


def _append_runtime_instruction(runtime: _ConversationRuntime, instruction: str) -> None:
    """Append one booking instruction without overwriting lead-capture guidance."""
    current = runtime.pending_response_instruction
    runtime.pending_response_instruction = (
        f"{current} {instruction}".strip() if current else instruction
    )
