"""Offline tests for Phase 29: calls running together never affect each other.

Five fake calls run at once, first in one event loop and then each in its own thread with its
own loop, which is how LiveKit 1.9.3 runs calls on Windows (JobExecutorType.THREAD). Each call
has its own language and lead details; each record must hold only its own data, and nothing may
be left running afterwards.
"""

import asyncio
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest
from livekit.agents import llm
from livekit.agents.llm.chat_context import ChatMessage

from config.scenario import load_scenario
from src import booking, llm_processor
from src.call_records import claim_conversation_id
from src.conversation_manager import ConversationContext
from src.fallback import FallbackLLM
from src.livekit_manager import close_call_resources, run_call
from src.logging_setup import JsonFormatter
from src.sarvam_connections import PacedSession
from src.stt_engine import build_stt
from src.tts_engine import build_tts
from tests.test_livekit_manager import FakeRoom, FakeSession

SCENARIO = load_scenario("presale")

CALLERS = [
    {"room": "call-a", "language": "en", "company": "Asha Dental", "team_size": "4"},
    {"room": "call-b", "language": "hi", "company": "Bharat Tiles", "team_size": "12"},
    {"room": "call-c", "language": "en", "company": "Coastal Realty", "team_size": "7"},
    {"room": "call-d", "language": "hi", "company": "Dhoop Bakery", "team_size": "3"},
    {"room": "call-e", "language": "en", "company": "Eagle Logistics", "team_size": "40"},
]


@pytest.fixture
def json_log() -> Iterator[list[dict[str, object]]]:
    """Collect app log lines as the JSON the real handler writes, with each conversation_id."""
    lines: list[dict[str, object]] = []
    lock = threading.Lock()
    formatter = JsonFormatter()

    class JsonListHandler(logging.Handler):
        """Format each record as the app does and keep it."""

        def emit(self, record: logging.LogRecord) -> None:
            """Store the parsed JSON line."""
            with lock:
                lines.append(json.loads(formatter.format(record)))

    handler = JsonListHandler(level=logging.DEBUG)
    logger = logging.getLogger("callsathi")
    previous = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield lines
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)


class QuietLLM(llm.LLM):
    """An LLM that is never asked anything, but records being closed."""

    def __init__(self) -> None:
        """Start open."""
        super().__init__()
        self.closed = False

    def chat(self, **kwargs: object) -> llm.LLMStream:
        """Never called."""
        raise NotImplementedError

    async def aclose(self) -> None:
        """Record the close."""
        self.closed = True


class ClosableService:
    """A stand-in STT or voice that records being closed."""

    def __init__(self) -> None:
        """Start open."""
        self.closed = False

    async def aclose(self) -> None:
        """Record the close."""
        self.closed = True


async def _one_call(
    caller: dict[str, str],
    log_dir: Path,
    *,
    switch_to_hindi: bool = False,
    booking_db: Path | None = None,
    slot_id: int | None = None,
) -> dict[str, object]:
    """Run one fake call: greeting, three caller turns with lead details, optional booking."""
    room = FakeRoom(caller["room"])
    participant = SimpleNamespace(identity=f"caller-{caller['room']}")
    sessions: list[FakeSession] = []
    services = {"stt": ClosableService(), "tts": ClosableService(), "llm": QuietLLM()}

    class FakeJob:
        """One room with one caller."""

        def __init__(self) -> None:
            """Use this call's room."""
            self.room = room

        async def wait_for_participant(self) -> SimpleNamespace:
            """Return this call's caller."""
            return participant

    def session_factory(**kwargs: object) -> FakeSession:
        """Create the session; it stays connected after the greeting."""
        session = FakeSession(**kwargs)
        session.disconnect_after_speech = False
        sessions.append(session)
        return session

    task = asyncio.create_task(
        run_call(
            FakeJob(),
            SCENARIO,
            start_language=caller["language"],
            tts_factory=lambda *_args: services["tts"],
            stt_factory=lambda *_args: services["stt"],
            llm_factory=lambda *_args: services["llm"],
            noise_filter_factory=lambda *_args: None,
            session_factory=session_factory,
            record_dir=log_dir,
        )
    )
    while not sessions or not sessions[0].playout_completed.is_set():
        await asyncio.sleep(0.001)
    session = sessions[0]
    agent = session.agent
    assert isinstance(agent, llm_processor.PresaleAgent)
    context = agent.conversation_context
    for number, text in enumerate(
        (
            f"We are {caller['company']}.",
            f"Our team has {caller['team_size']} people.",
            f"Please remember {caller['company']} uses spreadsheets.",
        )
    ):
        await asyncio.sleep(0.002 * (number + 1))  # let the other calls interleave
        context.add_user_turn(text, context.current_language)
        session.emit(
            "conversation_item_added",
            SimpleNamespace(item=ChatMessage(role="user", content=[text])),
        )
        if number == 0:
            await agent.save_lead_details(company=caller["company"], team_size=caller["team_size"])
        if number == 1 and switch_to_hindi:
            context.record_language_switch("hi")
        reply = f"Thank you, {caller['company']}."
        session.emit(
            "conversation_item_added",
            SimpleNamespace(item=ChatMessage(role="assistant", content=[reply])),
        )
    if booking_db is not None and slot_id is not None:
        agent.booking_db_path = booking_db
        runtime = context.runtime_state()
        runtime.confirmed_booking_slot_id = slot_id
        runtime.offered_booking_slots = [{"slot_id": slot_id}]
        await agent.book_meeting(slot_id)
    room.emit("participant_disconnected", participant)
    final_context = await task
    record_path = log_dir / f"{final_context.conversation_id}.json"
    return {
        "context": final_context,
        "record": json.loads(record_path.read_text(encoding="utf-8")),
        "jsonl": (log_dir / f"{final_context.conversation_id}.jsonl").read_text(encoding="utf-8"),
        "services": services,
    }


def _assert_only_its_own_data(caller: dict[str, str], result: dict[str, object]) -> None:
    """The record and its JSONL hold this caller's details and no other caller's."""
    record = result["record"]
    assert isinstance(record, dict)
    assert record["conversation_id"] == caller["room"]
    assert record["entities_extracted"]["company"] == caller["company"]
    assert str(record["entities_extracted"]["team_size"]) == caller["team_size"]
    texts = " ".join(str(turn["content"]) for turn in record["conversation_history"])
    assert caller["company"] in texts
    for other in CALLERS:
        if other is caller:
            continue
        assert other["company"] not in json.dumps(record, ensure_ascii=False)
        assert other["company"] not in str(result["jsonl"])


# --- Five calls at once -----------------------------------------------------------------------


def test_five_calls_in_one_loop_keep_their_own_language_details_and_logs(
    tmp_path: Path, json_log: list[dict[str, object]]
) -> None:
    """Five interleaved calls: own record, own language, own log lines, nothing left running."""

    async def five_calls() -> tuple[list[dict[str, object]], set[asyncio.Task[object]]]:
        """Run all five together, then list any task still alive besides this one."""
        results = await asyncio.gather(
            *(
                _one_call(caller, tmp_path, switch_to_hindi=(caller["room"] == "call-c"))
                for caller in CALLERS
            )
        )
        await asyncio.sleep(0)
        leftovers = asyncio.all_tasks() - {asyncio.current_task()}
        return list(results), leftovers  # type: ignore[return-value]

    results, leftovers = asyncio.run(five_calls())

    assert leftovers == set()
    for caller, result in zip(CALLERS, results, strict=True):
        _assert_only_its_own_data(caller, result)
        record = result["record"]
        expected_language = "hi" if caller["room"] == "call-c" else caller["language"]
        assert record["current_language"] == expected_language
        greeting = SCENARIO.languages[caller["language"]].greeting
        assert record["conversation_history"][0]["content"] == greeting
        assert all(service.closed for service in result["services"].values())
    switches = [line for line in json_log if str(line["message"]).startswith("language_switch")]
    assert switches == [] or {line["conversation_id"] for line in switches} == {"call-c"}
    cleanups = [line for line in json_log if str(line["message"]).startswith("call_cleanup")]
    assert sorted(line["conversation_id"] for line in cleanups) == [c["room"] for c in CALLERS]
    assert all("tasks_remaining=0" in str(line["message"]) for line in cleanups)
    assert all("services_closed=3" in str(line["message"]) for line in cleanups)


def test_five_calls_as_threads_share_one_booking_database_safely(
    tmp_path: Path, json_log: list[dict[str, object]]
) -> None:
    """As on Windows: one thread and loop per call, one log dir, one SQLite file, five bookings."""
    database = tmp_path / "bookings.sqlite3"
    booking.seed_weekday_slots(database, horizon_days=14)
    slot_ids = [slot.slot_id for slot in booking.get_available_slots(database, limit=3)]
    with sqlite3.connect(database) as connection:
        slot_ids = [row[0] for row in connection.execute("SELECT id FROM slots LIMIT 5")]
    connection.close()
    results: dict[str, dict[str, object]] = {}
    errors: list[BaseException] = []

    def run_in_thread(caller: dict[str, str], slot_id: int) -> None:
        """Run one call in this thread's own event loop."""
        try:
            results[caller["room"]] = asyncio.run(
                _one_call(caller, tmp_path / "logs", booking_db=database, slot_id=slot_id)
            )
        except BaseException as exc:  # reported below with the thread's call
            errors.append(exc)

    threads = [
        threading.Thread(target=run_in_thread, args=(caller, slot_id))
        for caller, slot_id in zip(CALLERS, slot_ids, strict=True)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert errors == []
    references = set()
    for caller in CALLERS:
        result = results[caller["room"]]
        _assert_only_its_own_data(caller, result)
        reference = result["record"]["booking_reference"]
        assert reference
        references.add(reference)
    assert len(references) == 5
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 5
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    connection.close()
    cleanups = [line for line in json_log if str(line["message"]).startswith("call_cleanup")]
    assert sorted(line["conversation_id"] for line in cleanups) == [c["room"] for c in CALLERS]


# --- Record files when a room name repeats ----------------------------------------------------


def test_calls_in_a_reused_room_get_their_own_record_files(tmp_path: Path) -> None:
    """Console mode names every room "console-room": each call still gets its own files."""
    caller = {**CALLERS[0], "room": "console-room"}

    async def two_calls_one_after_another() -> list[dict[str, object]]:
        """Run the same room twice."""
        return [await _one_call(caller, tmp_path), await _one_call(caller, tmp_path)]

    first, second = asyncio.run(two_calls_one_after_another())

    assert first["context"].conversation_id == "console-room"
    assert second["context"].conversation_id == "console-room-2"
    assert first["record"]["conversation_id"] == "console-room"
    assert (
        len(json.loads((tmp_path / "console-room.json").read_text("utf-8"))["conversation_history"])
        == 7
    )
    turn_lines = [
        line
        for line in str(first["jsonl"]).splitlines()
        if json.loads(line)["record_type"] == "turn"
    ]
    assert len(turn_lines) == 7  # greeting + 3 exchanges, nothing from the second call


def test_claiming_a_name_is_exclusive_even_for_concurrent_calls(tmp_path: Path) -> None:
    """Twenty threads claiming the same room name all get different names."""
    claimed: list[str] = []
    lock = threading.Lock()

    def claim() -> None:
        """Claim once."""
        name = claim_conversation_id(tmp_path, "console-room")
        with lock:
            claimed.append(name)

    threads = [threading.Thread(target=claim) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(set(claimed)) == 20
    assert "console-room" in claimed


# --- Closing at the end of a call -------------------------------------------------------------


def test_close_call_resources_closes_every_service_and_logs_the_counts(
    json_log: list[dict[str, object]],
) -> None:
    """Each service is closed; one that fails to close is logged and the rest still close."""

    class Broken:
        """A service whose close fails."""

        async def aclose(self) -> None:
            """Fail."""
            raise RuntimeError("close failed")

    services = {"stt": ClosableService(), "tts": Broken(), "llm": QuietLLM()}
    context = ConversationContext(conversation_id="cleanup")

    counts = asyncio.run(
        close_call_resources(context, services, None, logging.getLogger("callsathi"))
    )

    assert services["stt"].closed and services["llm"].closed
    assert counts == {
        "services_closed": 2,
        "tasks_remaining": 0,
        "connections_remaining": 0,
        "connections_opened": 0,
    }
    messages = [str(line["message"]) for line in json_log]
    assert any(m.startswith("call_cleanup_close_failed service=tts") for m in messages)
    assert any(m.startswith("call_cleanup services_closed=2 tasks_remaining=0") for m in messages)


def test_a_task_still_running_is_counted() -> None:
    """tasks_remaining counts the call's own unfinished tasks."""

    async def scenario() -> int:
        """Leave a silence task running while counting."""
        context = ConversationContext(conversation_id="leftover")
        context.runtime_state().silence_task = asyncio.create_task(asyncio.sleep(10))
        counts = await close_call_resources(context, {}, None, None)
        context.runtime_state().silence_task.cancel()
        return counts["tasks_remaining"]

    assert asyncio.run(scenario()) == 1


def test_the_llm_wrapper_closes_the_models_inside_it() -> None:
    """LiveKit's LLM wrapper leaves its models open; ours closes Sarvam and Gemini too."""
    primary, backup = QuietLLM(), QuietLLM()
    wrapper = FallbackLLM([("sarvam", primary), ("gemini", backup)])

    asyncio.run(wrapper.aclose())

    assert primary.closed and backup.closed


# --- Spacing out Sarvam connections -----------------------------------------------------------


class FakeWebSocket:
    """A WebSocket that only knows whether it is closed."""

    def __init__(self) -> None:
        """Start open."""
        self.closed = False

    async def close(self) -> None:
        """Close."""
        self.closed = True


class FakeHttpSession:
    """The real session under PacedSession: refuses with the given statuses, then connects."""

    def __init__(self, refusals: list[int]) -> None:
        """Queue the handshake statuses to refuse with."""
        self.refusals = list(refusals)
        self.attempts = 0
        self.closed = False
        self.marker = "real-session"

    async def ws_connect(self, url: str, **kwargs: object) -> FakeWebSocket:
        """Refuse while refusals remain, then return a new socket."""
        del url, kwargs
        self.attempts += 1
        if self.refusals:
            status = self.refusals.pop(0)
            raise aiohttp.WSServerHandshakeError(
                request_info=None,  # type: ignore[arg-type]
                history=(),
                status=status,
                message="refused",
            )
        return FakeWebSocket()


def _paced(refusals: list[int]) -> tuple[PacedSession, FakeHttpSession, list[float]]:
    """A PacedSession over a fake session, recording each wait instead of sleeping."""
    real = FakeHttpSession(refusals)
    waits: list[float] = []

    async def record_wait(seconds: float) -> None:
        """Keep the wait."""
        waits.append(seconds)

    paced = PacedSession(
        logging.getLogger("callsathi"),
        spacing_seconds=0.8,
        rate_limit_retry_seconds=2.0,
        session_factory=lambda: (real, False),
        sleep=record_wait,
    )
    return paced, real, waits


def test_each_new_connection_waits_a_short_random_time() -> None:
    """Every new WebSocket waits between 0 and the spacing first; waits differ."""

    async def connect_five() -> list[float]:
        """Open five connections."""
        paced, real, waits = _paced([])
        for _ in range(5):
            await paced.ws_connect("wss://example.invalid/stream")
        assert real.attempts == 5
        return waits

    waits = asyncio.run(connect_five())

    assert len(waits) == 5
    assert all(0 <= wait <= 0.8 for wait in waits)
    assert len(set(waits)) > 1


def test_a_rate_limit_refusal_is_retried_once_after_a_longer_wait(
    json_log: list[dict[str, object]],
) -> None:
    """HTTP 429 on the handshake: wait at least 2 s more, try once more, and connect."""

    async def connect() -> tuple[list[float], int, int]:
        """Connect through one refusal."""
        paced, real, waits = _paced([429])
        await paced.ws_connect("wss://example.invalid/stream")
        return waits, real.attempts, paced.rate_limit_retries

    waits, attempts, retries = asyncio.run(connect())

    assert attempts == 2 and retries == 1
    assert 2.0 <= waits[1] <= 2.8
    assert any("sarvam_connection_rate_limited" in str(line["message"]) for line in json_log)


def test_a_second_rate_limit_refusal_is_not_retried_again() -> None:
    """Only one retry: a second 429 goes to the caller's error handling (Phase 27)."""
    paced, real, _ = _paced([429, 429])

    with pytest.raises(aiohttp.WSServerHandshakeError):
        asyncio.run(paced.ws_connect("wss://example.invalid/stream"))
    assert real.attempts == 2


@pytest.mark.parametrize("status", [401, 403, 500])
def test_other_refusals_are_not_retried(status: int) -> None:
    """A wrong key or a server error is not a rate limit and fails at once."""
    paced, real, _ = _paced([status])

    with pytest.raises(aiohttp.WSServerHandshakeError):
        asyncio.run(paced.ws_connect("wss://example.invalid/stream"))
    assert real.attempts == 1


def test_open_connections_are_counted_and_closed() -> None:
    """The call can tell how many of its WebSockets are open, and closes them at the end."""

    async def scenario() -> tuple[int, int, int]:
        """Open two, close one, count, close the rest."""
        paced, _, _ = _paced([])
        first = await paced.ws_connect("wss://example.invalid/a")
        second = await paced.ws_connect("wss://example.invalid/b")
        await first.close()
        before = paced.open_connections()
        await paced.aclose()
        assert second.closed
        return before, paced.open_connections(), paced.connections_opened

    assert asyncio.run(scenario()) == (1, 0, 2)


def test_everything_else_goes_to_the_real_session() -> None:
    """Attributes the plugins read, such as closed, come from the real session."""
    paced, real, _ = _paced([])

    assert paced.marker == "real-session"
    assert paced.closed is False
    assert bool(paced) is True  # the plugins test `if not self._session`
    assert real.attempts == 0


def test_the_sarvam_plugins_connect_through_the_paced_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_stt and build_tts hand the PacedSession to Sarvam, which connects with it."""
    monkeypatch.setenv("SARVAM_API_KEY", "test-key-not-real")
    paced, _, _ = _paced([])

    stt = build_stt(SCENARIO, http_session=paced)
    voice = build_tts("en", SCENARIO, http_session=paced)

    assert stt._ensure_session() is paced
    assert voice._ensure_session() is paced
    assert stt._owns_session is False  # Sarvam will not close the call's session itself


@pytest.mark.parametrize("scenario_name", ["presale", "sales", "marketing"])
def test_the_spacing_fits_inside_the_speech_timeout(scenario_name: str) -> None:
    """Worst case: spacing, a refusal, the retry wait and its spacing stay under 5 s."""
    reliability = load_scenario(scenario_name).reliability
    worst = reliability.connection_spacing_seconds * 2 + reliability.rate_limit_retry_seconds
    assert worst < reliability.timeouts.stt
    assert worst < reliability.timeouts.tts


# --- SQLite under load ------------------------------------------------------------------------


def test_every_booking_connection_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seeding, looking up and booking open connections and close every one."""
    opened: list[sqlite3.Connection] = []
    closed: list[sqlite3.Connection] = []
    real_connect = sqlite3.connect

    class TrackedConnection(sqlite3.Connection):
        """A connection that reports being closed."""

        def close(self) -> None:
            """Record, then close."""
            closed.append(self)
            super().close()

    def tracked_connect(*args: object, **kwargs: object) -> sqlite3.Connection:
        """Open a tracked connection."""
        connection = real_connect(*args, factory=TrackedConnection, **kwargs)  # type: ignore[misc]
        opened.append(connection)
        return connection

    monkeypatch.setattr(booking.sqlite3, "connect", tracked_connect)
    database = tmp_path / "b.sqlite3"
    booking.seed_weekday_slots(database)
    slot = booking.get_available_slots(database, limit=1)[0]
    booking.create_booking(database, slot.slot_id, confirmed=True)

    assert opened and len(closed) == len(opened)


def test_the_database_uses_wal_and_a_busy_timeout(tmp_path: Path) -> None:
    """WAL lets calls read while another writes; each connection waits 30 s when busy."""
    database = tmp_path / "b.sqlite3"
    booking.initialize_database(database)

    with booking._connect(database) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert connection.execute("PRAGMA busy_timeout").fetchone()[0] == 30000


def test_many_threads_booking_one_slot_get_one_booking_and_no_lock_errors(tmp_path: Path) -> None:
    """Ten callers race for the same slot: one booking, nine "slot taken", no other error."""
    database = tmp_path / "b.sqlite3"
    booking.seed_weekday_slots(database)
    slot_id = booking.get_available_slots(database, limit=1)[0].slot_id
    outcomes: list[str] = []
    lock = threading.Lock()

    def book() -> None:
        """Try to book the shared slot."""
        try:
            booking.create_booking(database, slot_id, confirmed=True)
            outcome = "booked"
        except booking.SlotUnavailableError:
            outcome = "taken"
        except Exception as exc:  # any other error is a failure under load
            outcome = f"error: {exc}"
        with lock:
            outcomes.append(outcome)

    threads = [threading.Thread(target=book) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(outcomes) == ["booked"] + ["taken"] * 9


def test_a_slow_database_does_not_freeze_the_call(tmp_path: Path, monkeypatch) -> None:
    """The lookup runs in a worker thread, so the call's loop keeps running meanwhile."""

    def slow_lookup(*_args: object, **_kwargs: object) -> list[object]:
        """Block like a busy database."""
        time.sleep(0.3)
        return []

    monkeypatch.setattr(llm_processor, "get_available_slots", slow_lookup)
    agent = llm_processor.PresaleAgent(
        ConversationContext(conversation_id="slow-db"),
        SCENARIO,
        QuietLLM(),
        booking_db_path=tmp_path / "b.sqlite3",
    )

    async def scenario() -> int:
        """Count loop ticks while the lookup runs."""
        ticks = 0

        async def ticker() -> None:
            """Tick every 10 ms."""
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0.01)

        ticking = asyncio.create_task(ticker())
        await agent.check_slots("2026-12-21")
        ticking.cancel()
        await asyncio.gather(ticking, return_exceptions=True)
        return ticks

    assert asyncio.run(scenario()) >= 10


# --- Opening real test calls ------------------------------------------------------------------


def test_test_call_tokens_join_their_own_room_and_dispatch_callsathi() -> None:
    """Each tab's token joins only its own room and asks LiveKit to send the agent there."""
    from livekit import api

    from scripts.open_test_calls import call_rooms, caller_token

    secret = "test-secret-of-at-least-32-characters"
    rooms = call_rooms(3)
    tokens = [
        caller_token("test-key", secret, room, f"caller-{number}")
        for number, room in enumerate(rooms, start=1)
    ]
    claims = [api.TokenVerifier("test-key", secret).verify(token) for token in tokens]

    assert len(set(rooms)) == 3
    assert [claim.video.room for claim in claims] == rooms
    assert all(claim.video.room_join for claim in claims)
    assert [claim.identity for claim in claims] == ["caller-1", "caller-2", "caller-3"]
    assert all(
        [agent.agent_name for agent in claim.room_config.agents] == ["callsathi"]
        for claim in claims
    )
