"""Offline coverage for IST slot generation, call confirmations and SQLite bookings."""

import asyncio
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from config.scenario import ScenarioConfig, load_scenario
from src.booking import (
    SlotUnavailableError,
    booking_system_instruction,
    create_booking,
    get_available_slots,
    initialize_database,
    process_booking_turn,
    seed_weekday_slots,
)
from src.conversation_manager import ConversationContext
from src.llm_processor import PresaleAgent

IST = timezone(timedelta(hours=5, minutes=30), name="IST")


class FakeLLM:
    """Inert LLM used to construct an agent without network access."""

    def chat(self, **kwargs: object) -> None:
        """Accept a chat call without making a request."""
        del kwargs


def _agent(
    language: str, database_path: Path
) -> tuple[PresaleAgent, ConversationContext, ScenarioConfig]:
    """Create a scenario agent bound to an isolated database and language."""
    scenario = load_scenario("presale")
    context = ConversationContext(conversation_id=f"booking-{language}", current_language=language)
    agent = PresaleAgent(
        context,
        scenario,
        llm_model=FakeLLM(),
        booking_db_path=database_path,
    )
    return agent, context, scenario


def _next_weekday(after: date) -> date:
    """Return the first weekday strictly after the supplied date."""
    candidate = after + timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate += timedelta(days=1)
    return candidate


def test_booking_tool_speaks_english_reference_twice(tmp_path: Path) -> None:
    """An English caller confirms an offered slot and hears one reference repeated once."""
    database_path = tmp_path / "english.sqlite3"
    agent, context, scenario = _agent("en", database_path)
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    seed_weekday_slots(database_path, now=now)
    requested_day = _next_weekday(now.astimezone(IST).date())

    options = asyncio.run(agent.check_slots(requested_day.isoformat()))
    assert "IST" in options
    assert "Option 1:" in options
    slot_id = int(context.runtime_state().offered_booking_slots[0]["slot_id"])

    process_booking_turn(context, scenario, "the first option")
    assert context.runtime_state().pending_booking_slot_id == slot_id
    process_booking_turn(context, scenario, "yes")
    result = asyncio.run(agent.book_meeting(slot_id))

    reference = re.search(r"\b[A-F0-9]{6}\b", result)
    assert reference is not None
    assert result.count(reference.group()) == 2
    assert context.runtime_state().confirmed_booking_slot_id is None


def test_booking_tool_speaks_hindi_reference_twice(tmp_path: Path) -> None:
    """A Hindi caller sees Hindi date labels and receives a twice-spoken reference line."""
    database_path = tmp_path / "hindi.sqlite3"
    agent, context, scenario = _agent("hi", database_path)
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    seed_weekday_slots(database_path, now=now)
    requested_day = _next_weekday(now.astimezone(IST).date())

    options = asyncio.run(agent.check_slots(requested_day.isoformat()))
    assert "आईएसटी" in options
    assert "Option 1:" in options
    slot_id = int(context.runtime_state().offered_booking_slots[0]["slot_id"])

    process_booking_turn(context, scenario, "pehli option")
    process_booking_turn(context, scenario, "हाँ")
    result = asyncio.run(agent.book_meeting(slot_id))

    reference = re.search(r"\b[A-F0-9]{6}\b", result)
    assert reference is not None
    assert result.count(reference.group()) == 2
    assert "दोहरा रही हूँ" in result


@pytest.mark.parametrize(
    ("language", "expected_slot_line", "expected_confirmation"),
    [
        (
            "en",
            "A call with our sales team at",
            "You chose a call with our sales team at",
        ),
        ("hi", "आपके लिए sales team के साथ call का समय", "आपने sales team के साथ call के लिए"),
    ],
)
def test_escalation_sales_call_uses_phase16_slots_and_stores_reason(
    tmp_path: Path,
    language: str,
    expected_slot_line: str,
    expected_confirmation: str,
) -> None:
    """An escalation call uses localized IST slot wording and stores its trigger reason."""
    database_path = tmp_path / f"escalation-call-{language}.sqlite3"
    agent, context, scenario = _agent(language, database_path)
    context.add_user_turn("I want a person to help me", language)
    context.mark_escalated("requested_person")
    context.runtime_state().escalation_booking_active = True
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    seed_weekday_slots(database_path, now=now)
    requested_day = _next_weekday(now.astimezone(IST).date())

    options = asyncio.run(agent.check_slots(requested_day.isoformat()))
    slot_id = int(context.runtime_state().offered_booking_slots[0]["slot_id"])
    process_booking_turn(context, scenario, "the first option")
    confirmation = context.runtime_state().pending_booking_prompt
    process_booking_turn(context, scenario, "yes")
    result = asyncio.run(agent.book_meeting(slot_id))

    assert expected_slot_line in options
    assert expected_confirmation in confirmation
    assert "callback" not in options.casefold()
    assert "callback" not in confirmation.casefold()
    assert result.count(re.search(r"\b[A-F0-9]{6}\b", result).group()) == 2
    with sqlite3.connect(database_path) as connection:
        row = connection.execute(
            "SELECT escalation_reason FROM bookings WHERE slot_id = ?", (slot_id,)
        ).fetchone()
    assert row == ("requested_person",)


def test_escalation_call_without_free_slots_returns_sales_contact(tmp_path: Path) -> None:
    """An escalation booking with no free slot falls back directly to the YAML contact."""
    database_path = tmp_path / "escalation-no-slots.sqlite3"
    agent, context, scenario = _agent("en", database_path)
    context.runtime_state().escalation_booking_active = True
    weekend = date(2026, 12, 19)

    result = asyncio.run(agent.check_slots(weekend.isoformat()))

    assert scenario.booking is not None
    assert scenario.booking.sales_contact.name in result
    assert "phone number is not available" in result
    assert "No slots" not in result


def test_escalation_slot_booking_conflict_returns_sales_contact(tmp_path: Path) -> None:
    """A sales-call slot taken by another caller falls back to the configured contact."""
    database_path = tmp_path / "escalation-conflict.sqlite3"
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    seed_weekday_slots(database_path, now=now)
    agent, context, _scenario = _agent("en", database_path)
    context.add_user_turn("I want to speak to a person", "en")
    context.mark_escalated("requested_person")
    runtime = context.runtime_state()
    runtime.escalation_booking_active = True
    requested_day = _next_weekday(now.astimezone(IST).date())
    asyncio.run(agent.check_slots(requested_day.isoformat()))
    slot_id = int(runtime.offered_booking_slots[0]["slot_id"])
    runtime.confirmed_booking_slot_id = slot_id
    create_booking(database_path, slot_id, confirmed=True, now=now)

    result = asyncio.run(agent.book_meeting(slot_id))

    assert "CallSathi Sales Team" in result
    assert "phone number is not available" in result


def test_initialize_database_migrates_existing_bookings_table(tmp_path: Path) -> None:
    """Existing Phase 16 databases gain the escalation-reason column without data loss."""
    database_path = tmp_path / "legacy-bookings.sqlite3"
    with sqlite3.connect(database_path) as connection:
        connection.executescript(
            """
            CREATE TABLE slots (
                id INTEGER PRIMARY KEY, start_utc TEXT NOT NULL UNIQUE,
                end_utc TEXT NOT NULL, CHECK (start_utc < end_utc)
            );
            CREATE TABLE bookings (
                id INTEGER PRIMARY KEY, reference TEXT NOT NULL UNIQUE,
                slot_id INTEGER NOT NULL UNIQUE REFERENCES slots(id), caller_name TEXT,
                caller_phone TEXT, created_utc TEXT NOT NULL
            );
            """
        )

    initialize_database(database_path)

    with sqlite3.connect(database_path) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(bookings)")}
    assert "escalation_reason" in columns


@pytest.mark.parametrize(
    ("utterance", "expected_day_offset", "past_date", "future_date", "date_prompt_word"),
    [
        (
            "Book a demo for kal",
            1,
            "Wednesday, 16 December 2026",
            "Friday, 18 December 2026",
            "kal",
        ),
        (
            "meeting parso please",
            2,
            "Tuesday, 15 December 2026",
            "Saturday, 19 December 2026",
            "parso",
        ),
    ],
)
def test_ambiguous_roman_hindi_date_states_both_dates_and_requires_yes(
    utterance: str,
    expected_day_offset: int,
    past_date: str,
    future_date: str,
    date_prompt_word: str,
) -> None:
    """Kal and parso prompts give past and future full dates and block slots until yes."""
    scenario = load_scenario("presale")
    context = ConversationContext(conversation_id=f"ambiguous-{date_prompt_word}")
    now = datetime(2026, 12, 17, 7, 0, tzinfo=UTC)

    process_booking_turn(context, scenario, utterance, now=now)

    runtime = context.runtime_state()
    assert (
        runtime.pending_booking_date_confirmation
        == (
            datetime(2026, 12, 17, tzinfo=UTC).astimezone(IST).date()
            + timedelta(days=expected_day_offset)
        ).isoformat()
    )
    assert runtime.pending_booking_prompt is not None
    assert past_date in runtime.pending_booking_prompt
    assert future_date in runtime.pending_booking_prompt

    process_booking_turn(context, scenario, "yes", now=now)
    assert runtime.pending_booking_date_confirmation is None
    assert runtime.confirmed_booking_date is not None


def test_ambiguous_devanagari_dates_are_detected() -> None:
    """The Devanagari forms कल and परसों use the same explicit date confirmation flow."""
    scenario = load_scenario("presale")
    context = ConversationContext(conversation_id="ambiguous-devanagari", current_language="hi")

    process_booking_turn(context, scenario, "कल के लिए demo book कीजिए")

    assert context.runtime_state().pending_booking_date_confirmation is not None
    assert "कल" in context.runtime_state().pending_booking_prompt


def test_no_to_ambiguous_date_requires_a_full_date_then_a_yes() -> None:
    """After rejecting an ambiguous date, the caller supplies and confirms a complete date."""
    scenario = load_scenario("presale")
    context = ConversationContext(conversation_id="explicit-date", current_language="hi")
    now = datetime(2026, 12, 17, 7, 0, tzinfo=UTC)

    process_booking_turn(context, scenario, "meeting kal", now=now)
    process_booking_turn(context, scenario, "नहीं", now=now)
    assert context.runtime_state().awaiting_explicit_booking_date is True
    process_booking_turn(context, scenario, "शुक्रवार, 18 दिसंबर 2026", now=now)
    assert context.runtime_state().pending_booking_date_confirmation == "2026-12-18"
    assert "18 दिसंबर 2026" in context.runtime_state().pending_booking_prompt
    process_booking_turn(context, scenario, "हाँ", now=now)

    assert context.runtime_state().confirmed_booking_date == "2026-12-18"


def test_llm_booking_instruction_has_current_ist_weekday_and_date() -> None:
    """Every generated booking reply receives the current English and Hindi IST date labels."""
    scenario = load_scenario("presale")
    context = ConversationContext(conversation_id="current-date")
    now = datetime(2026, 12, 17, 7, 0, tzinfo=UTC)

    instruction = booking_system_instruction(context, scenario, now=now)

    assert "Thursday, 17 December 2026" in instruction
    assert "गुरुवार, 17 दिसंबर 2026" in instruction
    assert "IST" in instruction


def test_past_date_and_weekend_have_no_available_slots(tmp_path: Path) -> None:
    """Past dates and weekends are rejected even when a database has weekday slots."""
    database_path = tmp_path / "boundaries.sqlite3"
    now = datetime(2026, 12, 17, 7, 0, tzinfo=UTC)
    seed_weekday_slots(database_path, now=now)

    assert get_available_slots(database_path, date(2026, 12, 16), now=now) == []
    assert get_available_slots(database_path, date(2026, 12, 19), now=now) == []


def test_seeded_slots_cover_two_weeks_of_weekday_work_hours(tmp_path: Path) -> None:
    """Seeded slots use UTC storage and cover future weekdays from 10:00 to 18:00 IST."""
    database_path = tmp_path / "seeded-hours.sqlite3"
    now = datetime(2026, 12, 17, 7, 0, tzinfo=UTC)

    inserted = seed_weekday_slots(database_path, now=now)
    inserted_again = seed_weekday_slots(database_path, now=now)

    assert inserted > 0
    assert inserted_again == 0
    with sqlite3.connect(database_path) as connection:
        rows = connection.execute("SELECT start_utc, end_utc FROM slots").fetchall()
    local_starts = [datetime.fromisoformat(start).astimezone(IST) for start, _end in rows]
    assert all(start.weekday() < 5 for start in local_starts)
    assert all(10 <= start.hour < 18 for start in local_starts)
    assert all(start.minute in {0, 30} for start in local_starts)
    assert all("+00:00" in start for start, _end in rows)
    assert all(
        datetime.fromisoformat(end) - datetime.fromisoformat(start) == timedelta(minutes=30)
        for start, end in rows
    )


def test_all_slots_on_a_weekday_can_be_filled(tmp_path: Path) -> None:
    """A fully booked day returns no options for another caller."""
    database_path = tmp_path / "full-day.sqlite3"
    now = datetime(2026, 12, 17, 7, 0, tzinfo=UTC)
    seed_weekday_slots(database_path, now=now)
    selected_date = date(2026, 12, 18)
    initialize_database(database_path)
    with sqlite3.connect(database_path) as connection:
        start_utc = datetime.combine(selected_date, datetime.min.time(), IST).astimezone(UTC)
        end_utc = datetime.combine(
            selected_date + timedelta(days=1), datetime.min.time(), IST
        ).astimezone(UTC)
        slot_ids = [
            row[0]
            for row in connection.execute(
                "SELECT id FROM slots WHERE start_utc >= ? AND start_utc < ? ORDER BY start_utc",
                (
                    start_utc.isoformat(timespec="seconds"),
                    end_utc.isoformat(timespec="seconds"),
                ),
            ).fetchall()
        ]
    assert slot_ids
    for slot_id in slot_ids:
        create_booking(database_path, slot_id, confirmed=True, now=now)

    assert get_available_slots(database_path, selected_date, now=now) == []


def test_database_unique_constraint_prevents_concurrent_double_booking(tmp_path: Path) -> None:
    """Two independent callers racing for the same slot produce exactly one booking."""
    database_path = tmp_path / "race.sqlite3"
    now = datetime(2026, 12, 17, 7, 0, tzinfo=UTC)
    seed_weekday_slots(database_path, now=now)
    first_slot = get_available_slots(database_path, date(2026, 12, 18), now=now)[0]

    def attempt_booking() -> str:
        """Try to take the shared slot, reporting either success or the database conflict."""
        try:
            return create_booking(
                database_path, first_slot.slot_id, confirmed=True, now=now
            ).reference
        except SlotUnavailableError:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _index: attempt_booking(), range(2)))

    assert sum(result != "conflict" for result in results) == 1
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 1
        unique_slot_constraint = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='bookings'"
        ).fetchone()[0]
    assert "slot_id INTEGER NOT NULL UNIQUE" in unique_slot_constraint


def test_database_error_apologizes_and_gives_configured_sales_contact(tmp_path: Path) -> None:
    """A broken SQLite file returns the localized apology and configured sales team."""
    database_path = tmp_path / "not-a-database.sqlite3"
    database_path.write_text("not a SQLite database", encoding="utf-8")
    agent, _context, _scenario = _agent("en", database_path)

    result = asyncio.run(agent.check_slots())

    assert "I’m sorry" in result
    assert "CallSathi Sales Team" in result


def test_booking_write_error_returns_apology_and_sales_contact(tmp_path: Path) -> None:
    """A SQLite write failure after slot confirmation returns the configured fallback line."""
    database_path = tmp_path / "write-error.sqlite3"
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    seed_weekday_slots(database_path, now=now)
    agent, context, scenario = _agent("en", database_path)
    requested_day = _next_weekday(now.astimezone(IST).date())
    asyncio.run(agent.check_slots(requested_day.isoformat()))
    slot_id = int(context.runtime_state().offered_booking_slots[0]["slot_id"])
    process_booking_turn(context, scenario, "first option")
    process_booking_turn(context, scenario, "yes")
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            "CREATE TRIGGER reject_booking BEFORE INSERT ON bookings "
            "BEGIN SELECT RAISE(FAIL, 'injected database failure'); END"
        )

    result = asyncio.run(agent.book_meeting(slot_id))

    assert "I’m sorry" in result
    assert "CallSathi Sales Team" in result


def test_sales_contact_comes_from_scenario_yaml(tmp_path: Path) -> None:
    """The contact tool returns only configured values and does not invent a phone number."""
    agent, _context, scenario = _agent("en", tmp_path / "contact.sqlite3")

    result = asyncio.run(agent.get_sales_contact())

    assert scenario.booking is not None
    assert scenario.booking.sales_contact.name in result
    assert "phone number is not available" in result
