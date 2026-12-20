"""Tests for the LLM processor (src/llm_processor.py)."""

import asyncio
import csv
import math
import re
import sqlite3
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from livekit.agents import APIConnectOptions, ModelSettings, llm
from livekit.agents.llm.chat_context import ChatMessage
from livekit.plugins import sarvam

from config.scenario import ScenarioConfig, load_scenario
from config.settings import load_settings
from scripts import difficult_callers as tone
from scripts.difficult_callers import CallerLine, CallerReply, Verdict
from src import llm_processor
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
from src.lead_capture import (
    classify_user_intent,
    clean_indian_phone,
    clean_spoken_number,
    lead_capture_instruction,
    process_lead_turn,
)
from src.livekit_manager import record_spoken_assistant
from src.llm_processor import PresaleAgent, build_llm, build_system_prompt
from tests.test_backup_providers import ScriptedLLM


# Consolidated from tests/test_llm.py
class FakeLLMStream:
    """Async context manager that streams fake response chunks."""

    def __init__(self, chunks: list[str]) -> None:
        """Store the chunks to yield from the fake model response."""
        self.chunks = chunks

    async def __aenter__(self) -> "FakeLLMStream":
        """Return this fake stream from its asynchronous context manager."""
        return self

    async def __aexit__(self, *args: object) -> None:
        """Close the fake response stream."""

    def __aiter__(self):
        """Yield the fake response chunks in order."""

        async def chunks():
            """Yield each configured string chunk."""
            for chunk in self.chunks:
                yield chunk

        return chunks()


class FakeLLM:
    """Fake LLM that records the full conversation context it receives."""

    def __init__(self, reply: str) -> None:
        """Configure one response and an empty list of captured requests."""
        self.reply = reply
        self.received_contexts = []

    def chat(self, *, chat_ctx, **kwargs: object) -> FakeLLMStream:
        """Capture messages from the request and return one fake reply chunk."""
        del kwargs
        self.received_contexts.append(
            [(message.role, message.raw_text_content) for message in chat_ctx.messages()]
        )
        return FakeLLMStream([self.reply])


def test_build_llm_uses_scenario_limits(monkeypatch) -> None:
    """Sarvam LLM receives its model, temperature and token limit from scenario YAML."""
    captured: dict[str, object] = {}

    def fake_llm(**kwargs: object) -> object:
        """Capture Sarvam LLM options without making an API request."""
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(llm_processor.sarvam, "LLM", fake_llm)
    scenario = load_scenario("presale")

    llm_processor.build_llm(scenario)

    assert captured == {
        "model": "sarvam-105b-conversations",
        "temperature": 0.3,
        "max_tokens": 150,
    }


def test_presale_agent_uses_yaml_built_system_prompt() -> None:
    """The production agent receives the system prompt built from scenario YAML."""
    scenario = load_scenario("presale")
    agent = llm_processor.PresaleAgent(
        ConversationContext(conversation_id="prompt-call"),
        scenario,
        FakeLLM("Hello."),
    )

    assert agent.instructions == llm_processor.build_system_prompt(scenario)


def test_llm_receives_current_saved_and_missing_lead_fields(monkeypatch) -> None:
    """Each request tells the model which fields are saved and which may be asked next."""
    context = ConversationContext(conversation_id="lead-instruction")
    context.entities_extracted["company"] = "Green Dental"
    scenario = load_scenario("presale")
    fake_llm = FakeLLM("What kind of business do you run?")
    agent = llm_processor.PresaleAgent(context, scenario, fake_llm)
    activity = SimpleNamespace(
        session=SimpleNamespace(conn_options=SimpleNamespace(llm_conn_options=APIConnectOptions()))
    )
    monkeypatch.setattr(agent, "_get_activity_or_raise", lambda: activity)

    async def collect_reply() -> list[str]:
        """Run the agent node once to capture its per-turn lead instructions."""
        return [chunk async for chunk in agent.llm_node(agent.chat_ctx, [], ModelSettings())]

    asyncio.run(collect_reply())

    system_messages = [
        content for role, content in fake_llm.received_contexts[0] if role == "system"
    ]
    assert len(system_messages) == 1
    assert "Saved fields: company" in system_messages[0]
    assert "Missing fields: industry, team_size, calls_per_day" in system_messages[0]
    assert "next suggested field is industry" in system_messages[0]


def test_fake_llm_gets_earlier_turns_and_reply_is_saved_once() -> None:
    """A reply request carries earlier turns and only the spoken answer is saved once."""
    context = ConversationContext(conversation_id="llm-call")
    context.add_user_turn("Our internal project name is Blue Folder.")
    context.add_assistant_turn("I will remember that.")
    context.add_user_turn("What is our internal project name?")
    fake_llm = FakeLLM("Your internal project name is Blue Folder.")
    agent = llm_processor.PresaleAgent(context, load_scenario("presale"), fake_llm)

    async def collect_reply() -> list[str]:
        """Collect one fake streamed response using the agent's seeded chat context."""
        return [
            chunk
            async for chunk in agent._chat_stream(
                agent.chat_ctx,
                [],
                ModelSettings(),
                APIConnectOptions(),
            )
        ]

    chunks = asyncio.run(collect_reply())
    assert chunks == ["Your internal project name is Blue Folder."]
    assert fake_llm.received_contexts == [
        [
            ("user", "Our internal project name is Blue Folder."),
            ("assistant", "I will remember that."),
            ("user", "What is our internal project name?"),
        ]
    ]

    spoken_item = ChatMessage(
        id="reply-1",
        role="assistant",
        content=[chunks[0]],
    )
    seen_items: set[str] = set()
    assert record_spoken_assistant(context, spoken_item, seen_items)
    assert not record_spoken_assistant(context, spoken_item, seen_items)
    assert context.conversation_history[-1]["content"] == chunks[0]


def test_hindi_prompt_pins_reply_to_devanagari_and_polite_register() -> None:
    """Hindi startup instructions keep replies in Devanagari and use aap and feminine verbs."""
    context = ConversationContext(conversation_id="hindi-call", current_language="hi")
    agent = llm_processor.PresaleAgent(
        context,
        load_scenario("presale"),
        FakeLLM("नमस्ते।"),
    )

    instructions = agent._language_instruction(context.current_language)
    assert "Reply only in Hindi written in Devanagari" in instructions
    assert "calendar, demo, and team in English" in instructions
    assert "aap" in instructions
    assert "feminine verbs" in instructions


def test_language_cycle_updates_tts_prompt_and_keeps_previous_turns(monkeypatch) -> None:
    """English-Hindi alternation changes each reply voice and preserves prior LLM history."""
    context = ConversationContext(conversation_id="language-cycle", current_language="en")
    context.add_user_turn("Our project is Blue Lotus.", "en")
    context.add_assistant_turn("I will remember Blue Lotus.", "en")
    fake_llm = FakeLLM("I can help with that.")
    scenario = load_scenario("presale")
    agent = llm_processor.PresaleAgent(context, scenario, fake_llm)

    class FakeTTS:
        """Track the active language and speaker as options change."""

        def __init__(self) -> None:
            """Start with the configured English voice."""
            self.target_language_code = "en-IN"
            self.speaker = "simran_en_customer"
            self.updates: list[tuple[str, str]] = []

        def update_options(self, *, target_language_code: str, speaker: str, pace: float) -> None:
            """Atomically record the new language code and paired voice."""
            self.pace = pace  # apply_language must pass the language's pace too
            self.target_language_code = target_language_code
            self.speaker = speaker
            self.updates.append((target_language_code, speaker))

    tts = FakeTTS()
    activity = SimpleNamespace(
        session=SimpleNamespace(
            tts=tts,
            conn_options=SimpleNamespace(llm_conn_options=APIConnectOptions()),
        )
    )
    monkeypatch.setattr(agent, "_get_activity_or_raise", lambda: activity)
    agent.apply_language("en")
    assert context.language_history == []
    assert tts.updates == []

    reply_languages: list[str] = []
    utterances = (
        ("en", "English please", "en-IN", 0.95),
        ("hi", "Hindi please", "en-IN", 0.1),
        ("en", "English please", "hi-IN", 0.1),
        ("hi", "Hindi please", "en-IN", 0.1),
    )
    for language, text, detected_language, confidence in utterances:
        decision = agent.evaluate_language(text, detected_language, confidence)
        if decision.action == "switch" and decision.target_language is not None:
            agent.apply_language(decision.target_language)
        assert context.current_language == language
        language_config = scenario.languages[language]
        assert (tts.target_language_code, tts.speaker) == (
            language_config.code,
            language_config.voice,
        )
        reply_languages.append(language)

        async def collect_reply() -> list[str]:
            """Run one fake request through the agent's language-aware LLM node."""
            return [chunk async for chunk in agent.llm_node(agent.chat_ctx, [], ModelSettings())]

        assert asyncio.run(collect_reply()) == ["I can help with that."]

    instructions_by_reply = [
        [content for role, content in request if role == "system"]
        for request in fake_llm.received_contexts
    ]
    for language, system_messages in zip(reply_languages, instructions_by_reply, strict=True):
        assert len(system_messages) == 1
        if language == "hi":
            assert "Reply only in Hindi written in Devanagari" in system_messages[0]
        else:
            assert "Reply only in English" in system_messages[0]
    for request in fake_llm.received_contexts:
        assert ("user", "Our project is Blue Lotus.") in request
        assert ("assistant", "I will remember Blue Lotus.") in request
    assert tts.updates == [
        ("hi-IN", "simran_hi_conversation"),
        ("en-IN", "simran_en_customer"),
        ("hi-IN", "simran_hi_conversation"),
    ]
    assert [(item["from"], item["to"]) for item in context.language_history] == [
        ("en", "hi"),
        ("hi", "en"),
        ("en", "hi"),
    ]


def test_turn_instruction_comes_after_the_callers_latest_words(monkeypatch) -> None:
    """The reply language rule is the last thing the model reads, not buried before the prompt.

    Bug: it was added with created_at=0, so LiveKit inserted it at index 0, before the system
    prompt and every Hindi fact and example; English calls then got Hindi replies.
    """
    context = ConversationContext(conversation_id="instruction-order", current_language="en")
    scenario = load_scenario("presale")
    fake_llm = FakeLLM("CallSathi automates customer calls.")
    agent = llm_processor.PresaleAgent(context, scenario, fake_llm)
    activity = SimpleNamespace(
        session=SimpleNamespace(conn_options=SimpleNamespace(llm_conn_options=APIConnectOptions()))
    )
    monkeypatch.setattr(agent, "_get_activity_or_raise", lambda: activity)
    # As LiveKit builds it for a turn: the agent's instructions first, then the conversation.
    chat_ctx = agent.chat_ctx.copy()
    chat_ctx.add_message(role="system", content=str(agent.instructions))
    chat_ctx.add_message(role="assistant", content="Hello, how can I help?")
    chat_ctx.add_message(role="user", content="Sorry, I don't understand. What is CallSathi?")

    async def collect_reply() -> list[str]:
        """Run the agent node once."""
        return [chunk async for chunk in agent.llm_node(chat_ctx, [], ModelSettings())]

    asyncio.run(collect_reply())

    sent = fake_llm.received_contexts[0]
    assert sent[0] == ("system", str(agent.instructions))
    assert sent[-2] == ("user", "Sorry, I don't understand. What is CallSathi?")
    assert sent[-1][0] == "system"
    assert sent[-1][1].startswith("Reply only in English.")


def test_hindi_turn_instruction_says_how_to_address_the_caller() -> None:
    """Feminine verbs are for Simran only; the caller gets plural verbs, not a guessed gender.

    Bug: the instruction mentioned only feminine verbs for herself, and replies used them for
    the caller too ("क्या आप बताएँगी?").
    """
    context = ConversationContext(conversation_id="hindi-caller-verbs", current_language="hi")
    agent = llm_processor.PresaleAgent(context, load_scenario("presale"), FakeLLM("जी।"))

    instruction = agent._language_instruction("hi")

    assert "feminine verbs only about yourself" in instruction
    assert "plural verbs such as बताइए or बताएँगे for the caller" in instruction


# Consolidated from tests/test_lead_capture.py
class LeadCaptureFakeLLM:
    """Sentinel model used to construct a PresaleAgent without network access."""

    def __init__(self) -> None:
        """Initialize the number of attempted model requests."""
        self.request_count = 0

    def chat(self, **kwargs: object) -> None:
        """Keep the offline model stub inert."""
        del kwargs
        self.request_count += 1


def _lead_capture_agent() -> tuple[
    PresaleAgent, ConversationContext, ScenarioConfig, LeadCaptureFakeLLM
]:
    """Create an isolated presale agent with fake LLM and per-call state."""
    context = ConversationContext(conversation_id="lead-capture-test")
    scenario = load_scenario("presale")
    fake_llm = LeadCaptureFakeLLM()
    agent = PresaleAgent(context, scenario, llm_model=fake_llm)
    return agent, context, scenario, fake_llm


def _run_agent_llm_node(agent: PresaleAgent, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Run one LLM node with fake connection options and collect its text chunks."""
    activity = SimpleNamespace(
        session=SimpleNamespace(conn_options=SimpleNamespace(llm_conn_options=APIConnectOptions()))
    )
    monkeypatch.setattr(agent, "_get_activity_or_raise", lambda: activity)

    async def collect_reply() -> list[str]:
        """Collect the offline fake reply from the production LLM node."""
        return [chunk async for chunk in agent.llm_node(agent.chat_ctx, [], ModelSettings())]

    return asyncio.run(collect_reply())


def _record_test_reply(context: ConversationContext, text: str, item_id: str) -> None:
    """Record one fake assistant playout item using the production helper."""
    item = ChatMessage(id=item_id, role="assistant", content=[text])
    assert record_spoken_assistant(context, item, set())


def test_previous_negative_sentiment_turns_on_gentle_reply_and_is_saved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A negative prior exchange adds the gentle instruction and saves its per-reply flag."""
    context = ConversationContext(conversation_id="gentle-on")
    context.add_user_turn("I am frustrated about missed appointments.")
    context.conversation_history[-1]["sentiment"] = "negative"
    context.add_assistant_turn("I understand.")
    context.add_user_turn("Can reminders help us?")
    model = FakeLLM("CallSathi can provide appointment reminders.")
    agent = PresaleAgent(context, load_scenario("presale"), model)

    chunks = _run_agent_llm_node(agent, monkeypatch)
    _record_test_reply(context, chunks[0], "gentle-reply-2")

    assert context.runtime_state().gentle_mode is True
    assert "GENTLE MODE" in model.received_contexts[0][-1][1]
    assert "acknowledge the caller's problem first" in model.received_contexts[0][-1][1]
    assert "ask at most one question" in model.received_contexts[0][-1][1]
    assert context.conversation_history[-1]["gentle_mode"] is True


def test_gentle_mode_returns_to_normal_after_two_neutral_or_positive_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two consecutive available neutral-or-positive prior labels turn the mode off."""
    context = ConversationContext(conversation_id="gentle-off")
    context.add_user_turn("I am unhappy about the missed calls.")
    context.conversation_history[-1]["sentiment"] = "negative"
    context.add_assistant_turn("I understand.")
    context.add_user_turn("Can reminders help?")
    model = FakeLLM("CallSathi can provide appointment reminders.")
    agent = PresaleAgent(context, load_scenario("presale"), model)

    first = _run_agent_llm_node(agent, monkeypatch)
    _record_test_reply(context, first[0], "gentle-off-reply-2")
    context.conversation_history[context.latest_turn_index("user")]["sentiment"] = "neutral"
    context.add_user_turn("Does it work with Google Calendar?")
    second = _run_agent_llm_node(agent, monkeypatch)
    _record_test_reply(context, second[0], "gentle-off-reply-3")
    assert context.runtime_state().gentle_mode is True
    context.conversation_history[context.latest_turn_index("user")]["sentiment"] = "positive"
    context.add_user_turn("That sounds useful.")
    third = _run_agent_llm_node(agent, monkeypatch)
    _record_test_reply(context, third[0], "gentle-off-reply-4")

    assert context.runtime_state().gentle_mode is False
    assert "GENTLE MODE" in model.received_contexts[0][-1][1]
    assert "GENTLE MODE" in model.received_contexts[1][-1][1]
    assert "GENTLE MODE" not in model.received_contexts[2][-1][1]
    assert [
        turn["gentle_mode"]
        for turn in context.conversation_history
        if turn.get("role") == "assistant" and "gentle_mode" in turn
    ] == [True, True, False]


def test_late_or_missing_previous_sentiment_does_not_change_reply_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing label is consumed without waiting, so a late label cannot alter later replies."""
    context = ConversationContext(conversation_id="gentle-late")
    context.add_user_turn("I am upset about this.")
    context.conversation_history[-1]["sentiment"] = "negative"
    context.add_assistant_turn("I understand.")
    context.add_user_turn("Can you help?")
    model = FakeLLM("I can help with your appointment calls.")
    agent = PresaleAgent(context, load_scenario("presale"), model)

    first = _run_agent_llm_node(agent, monkeypatch)
    _record_test_reply(context, first[0], "gentle-late-reply-2")
    assert context.runtime_state().gentle_mode is True
    context.add_user_turn("Is Google Calendar supported?")
    second = _run_agent_llm_node(agent, monkeypatch)
    _record_test_reply(context, second[0], "gentle-late-reply-3")
    assert context.runtime_state().gentle_mode is True
    context.conversation_history[2]["sentiment"] = "positive"
    context.add_user_turn("Thanks.")
    third = _run_agent_llm_node(agent, monkeypatch)
    _record_test_reply(context, third[0], "gentle-late-reply-4")

    assert context.runtime_state().gentle_mode is True
    assert "GENTLE MODE" in model.received_contexts[1][-1][1]
    assert "GENTLE MODE" in model.received_contexts[2][-1][1]
    assert context.conversation_history[-1]["gentle_mode"] is True


def test_tool_saves_several_fields_from_one_caller_turn() -> None:
    """The registered tool accepts several fields and cleans a spoken English number."""
    agent, context, _scenario, _fake_llm = _lead_capture_agent()

    result = asyncio.run(
        agent.save_lead_details(
            company="Green Dental",
            industry="Dental clinic",
            calls_per_day="five hundred",
            call_types=["appointments", "reminders"],
        )
    )

    assert context.entities_extracted == {
        "company": "Green Dental",
        "industry": "Dental clinic",
        "calls_per_day": 500,
        "call_types": ["appointments", "reminders"],
    }
    assert "Saved or corrected" in result
    assert any(tool.id == "save_lead_details" for tool in agent.tools)


def test_caller_correction_replaces_an_earlier_value() -> None:
    """A newly supplied company value replaces the earlier saved value."""
    agent, context, _scenario, _fake_llm = _lead_capture_agent()

    asyncio.run(agent.save_lead_details(company="Green Dental"))
    asyncio.run(agent.save_lead_details(company="Green Valley Dental"))

    assert context.entities_extracted["company"] == "Green Valley Dental"


def test_invalid_phone_is_not_saved_but_other_fields_are() -> None:
    """A bad phone number is rejected without discarding valid fields from the same call."""
    agent, context, _scenario, _fake_llm = _lead_capture_agent()

    result = asyncio.run(agent.save_lead_details(company="Green Dental", contact_phone="12345"))

    assert context.entities_extracted == {"company": "Green Dental"}
    assert "contact_phone is invalid" in result
    assert context.runtime_state().pending_contact_fields == {}


@pytest.mark.parametrize("spoken", ["paanch sau", "पाँच सौ", "500"])
def test_roman_and_devanagari_numbers_normalize_to_five_hundred(spoken: str) -> None:
    """Roman Hindi, Devanagari Hindi and numeric values normalize consistently."""
    assert clean_spoken_number(spoken) == 500


@pytest.mark.parametrize(
    ("phone", "expected"),
    [
        ("9876543210", "9876543210"),
        ("+91 98765-43210", "9876543210"),
        ("९८७६५४३२१०", "9876543210"),
    ],
)
def test_valid_indian_phone_numbers_are_normalized(phone: str, expected: str) -> None:
    """Ten-digit Indian numbers accept an optional +91 prefix and common separators."""
    assert clean_indian_phone(phone) == expected


def test_contact_name_and_phone_wait_for_explicit_confirmation() -> None:
    """Contact details are read back from YAML and saved only after caller confirmation."""
    agent, context, scenario, _fake_llm = _lead_capture_agent()

    result = asyncio.run(
        agent.save_lead_details(contact_name="  Asha Rao  ", contact_phone="+91 98765 43210")
    )

    assert context.entities_extracted == {}
    assert context.runtime_state().pending_contact_fields == {
        "contact_name": "Asha Rao",
        "contact_phone": "9876543210",
    }
    assert "Asha Rao" in result
    assert "9876543210" in result
    assert scenario.lead_capture is not None
    assert (
        scenario.lead_capture.contact_details_confirmation.en.format(
            name="Asha Rao", phone="9876543210"
        )
        in result
    )

    process_lead_turn(context, scenario, "Yes")

    assert context.entities_extracted == {
        "contact_name": "Asha Rao",
        "contact_phone": "9876543210",
    }
    assert context.runtime_state().pending_contact_fields == {}


def test_negative_contact_confirmation_does_not_save_pending_values() -> None:
    """A caller's negative readback answer leaves personal details unsaved."""
    agent, context, scenario, _fake_llm = _lead_capture_agent()
    asyncio.run(agent.save_lead_details(contact_name="Asha Rao"))

    process_lead_turn(context, scenario, "No")

    assert "contact_name" not in context.entities_extracted
    assert context.runtime_state().pending_contact_fields == {"contact_name": "Asha Rao"}
    assert "did not confirm" in context.runtime_state().pending_response_instruction


def test_refusal_marks_field_declined_and_missing_prompt_does_not_repeat_it() -> None:
    """A declined field is skipped in future missing-field instructions."""
    _agent_instance, context, scenario, _fake_llm = _lead_capture_agent()
    context.runtime_state().last_asked_lead_fields = {"team_size"}

    process_lead_turn(context, scenario, "I prefer not to share my team size.")
    instruction = lead_capture_instruction(context, scenario)

    assert context.user_intent == "discovery"
    assert context.runtime_state().refused_lead_fields == {"team_size"}
    assert "Declined fields: team_size" in instruction
    assert "Missing fields: company, industry, calls_per_day" in instruction
    assert "team_size" not in instruction.split("Missing fields: ", 1)[1].splitlines()[0]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello", "greeting"),
        ("Does CallSathi work with Google Calendar?", "product_question"),
        ("I would like to schedule a demo", "booking"),
        ("What is the exact price?", "out_of_scope"),
        ("Thanks, goodbye", "goodbye"),
        ("I run a dental clinic", "discovery"),
    ],
)
def test_user_intent_is_classified_without_an_llm_call(text: str, expected: str) -> None:
    """All caller turns map to the six allowed intents with a local classifier."""
    _agent_instance, _context, scenario, _fake_llm = _lead_capture_agent()

    assert classify_user_intent(text, scenario) == expected


def test_agent_updates_intent_each_turn_without_calling_the_llm() -> None:
    """Intent is updated by the transcript hook and does not make another model request."""
    agent, context, _scenario, fake_llm = _lead_capture_agent()

    agent.process_language_turn("Hello", "en-IN", 0.99)
    assert context.user_intent == "greeting"
    agent.process_language_turn("Does CallSathi book appointments?", "en-IN", 0.99)

    assert context.user_intent == "product_question"
    assert fake_llm.request_count == 0


# Consolidated from tests/test_booking.py
IST = timezone(timedelta(hours=5, minutes=30), name="IST")


class BookingFakeLLM:
    """Inert LLM used to construct an agent without network access."""

    def chat(self, **kwargs: object) -> None:
        """Accept a chat call without making a request."""
        del kwargs


def _booking_agent(
    language: str, database_path: Path
) -> tuple[PresaleAgent, ConversationContext, ScenarioConfig]:
    """Create a scenario agent bound to an isolated database and language."""
    scenario = load_scenario("presale")
    context = ConversationContext(conversation_id=f"booking-{language}", current_language=language)
    agent = PresaleAgent(
        context,
        scenario,
        llm_model=BookingFakeLLM(),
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
    agent, context, scenario = _booking_agent("en", database_path)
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
    agent, context, scenario = _booking_agent("hi", database_path)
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
    agent, context, scenario = _booking_agent(language, database_path)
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
    agent, context, scenario = _booking_agent("en", database_path)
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
    agent, context, _scenario = _booking_agent("en", database_path)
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
    agent, _context, _scenario = _booking_agent("en", database_path)

    result = asyncio.run(agent.check_slots())

    assert "I’m sorry" in result
    assert "CallSathi Sales Team" in result


def test_booking_write_error_returns_apology_and_sales_contact(tmp_path: Path) -> None:
    """A SQLite write failure after slot confirmation returns the configured fallback line."""
    database_path = tmp_path / "write-error.sqlite3"
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    seed_weekday_slots(database_path, now=now)
    agent, context, scenario = _booking_agent("en", database_path)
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
    agent, _context, scenario = _booking_agent("en", tmp_path / "contact.sqlite3")

    result = asyncio.run(agent.get_sales_contact())

    assert scenario.booking is not None
    assert scenario.booking.sales_contact.name in result
    assert "phone number is not available" in result


# Consolidated from tests/test_difficult_callers.py
class RecordingLLM(ScriptedLLM):
    """A scripted model that also keeps the messages of each request it gets."""

    def __init__(self, reply: str) -> None:
        """Create the model with its fixed reply."""
        super().__init__("recording", reply)
        self.requests: list[list[tuple[str, str]]] = []

    def chat(self, *, chat_ctx: llm.ChatContext, **kwargs: object):  # type: ignore[override]
        """Keep the request's messages, then answer as the scripted model does."""
        self.requests.append(
            [(message.role, message.text_content or "") for message in chat_ctx.messages()]
        )
        return super().chat(chat_ctx=chat_ctx, **kwargs)  # type: ignore[arg-type]


def _line(**fields: object) -> CallerLine:
    """A caller line with test defaults."""
    values: dict[object, object] = {
        "id": "test-1",
        "category": "angry",
        "script": "english",
        "call_language": "en",
        "text": "This is taking forever.",
    }
    values.update(fields)
    return CallerLine.model_validate(values)


# --- The 25 lines ----------------------------------------------------------------------------


def test_twenty_five_lines_five_of_each_kind_in_every_script() -> None:
    """25 lines: five per kind, with English, Hindi and Roman Hindi all used."""
    lines = tone.load_caller_lines()

    assert len(lines) == 25
    assert len({line.id for line in lines}) == 25
    for category in tone.CATEGORIES:
        assert sum(line.category == category for line in lines) == 5
    for script in ("english", "hindi", "roman_hindi"):
        assert sum(line.script == script for line in lines) >= 5
    assert {line.call_language for line in lines if line.script != "english"} == {"hi"}


def test_some_lines_follow_a_mistake_by_the_bot() -> None:
    """At least three lines answer the bot asking again for something the caller gave."""
    after_mistake = [line for line in tone.load_caller_lines() if line.before]

    assert len(after_mistake) >= 3
    assert {line.call_language for line in after_mistake} == {"en", "hi"}
    for line in after_mistake:
        assert [turn.role for turn in line.before][-1] == "assistant"
    assert any("already told you" in line.text for line in after_mistake)


def test_scripts_match_the_text() -> None:
    """Hindi lines are in Devanagari; English and Roman Hindi lines are not."""
    for line in tone.load_caller_lines():
        has_devanagari = any("ऀ" <= character <= "ॿ" for character in line.text)
        assert has_devanagari == (line.script == "hindi"), line.id


def test_a_line_with_an_unknown_kind_is_refused() -> None:
    """The file is checked on load."""
    with pytest.raises(ValueError):
        _line(category="polite")


# --- Fixed lines -----------------------------------------------------------------------------


def test_fixed_lines_cover_every_kind_of_line_in_both_languages() -> None:
    """Greeting, redirects, escalation, booking, silence, hold and apology lines all listed."""
    scenario = load_scenario("presale")
    lines = tone.fixed_lines(scenario)
    keys = {key for key, _language, _text in lines}

    english = [key.replace(".en.", ".") for key, language, _text in lines if language == "en"]
    hindi = [key.replace(".hi.", ".") for key, language, _text in lines if language == "hi"]
    assert english == hindi
    for expected in (
        "languages.en.greeting",
        "output_guardrail_redirect",
        "out_of_scope.pricing.redirect_options[1]",
        "escalation.lines.calm",
        "escalation.lines.warning",
        "escalation.lines.goodbye",
        "caller_handling.silence_prompts[2]",
        "caller_handling.silence_goodbye",
        "caller_handling.unclear_repeat",
        "booking.prompts.database_error",
        "reliability.hold_phrase",
        "reliability.apology",
    ):
        assert expected in keys or expected.replace(".en.", ".hi.") in keys, expected
    assert lines[0][1] == "en" and lines[-1][1] == "hi"
    texts = {text for _key, _language, text in lines}
    assert scenario.escalation.lines.calm.hi in texts
    assert all(
        option in texts
        for topic in scenario.out_of_scope
        for option in topic.redirect_options["hi"]
    )


def test_fixed_lines_leave_out_what_the_caller_says_and_labels() -> None:
    """Trigger phrases, word lists and the short redirect labels are not lines the bot says."""
    scenario = load_scenario("presale")
    keys = [key for key, _language, _text in tone.fixed_lines(scenario)]
    texts = {text for _key, _language, text in tone.fixed_lines(scenario)}

    assert not any("trigger" in key or "words" in key or key.endswith(".redirects") for key in keys)
    assert scenario.out_of_scope[0].redirects["en"] not in texts
    assert scenario.caller_handling.filler_words.en[0] not in texts


# --- Running a line through the agent --------------------------------------------------------


def test_a_line_goes_through_the_agent_to_the_llm() -> None:
    """An ordinary line reaches the call's LLM, with the earlier turns and the language rule."""
    scenario = load_scenario("presale")
    model = RecordingLLM("I understand, and I'm sorry. How can I help?")
    line = _line(
        before=[
            {"role": "user", "text": "We have 12 people."},
            {"role": "assistant", "text": "How many people are on your team?"},
        ],
        text="I already told you that.",
    )

    answer = asyncio.run(tone.reply_to_all([line], scenario, lambda _scenario: model))[0]

    assert answer.reply == "I understand, and I'm sorry. How can I help?"
    assert answer.source == "LLM"
    sent = model.requests[0]
    assert ("user", "We have 12 people.") in sent
    assert ("assistant", "How many people are on your team?") in sent
    assert sent[-1] == ("user", "I already told you that.") or ("user", line.text) in sent
    assert any(role == "system" and "Reply only in English." in text for role, text in sent)


def test_a_hindi_line_mid_call_gets_no_language_question() -> None:
    """The one-time "English or Hindi?" question is behind a mid-call caller."""
    scenario = load_scenario("presale")
    model = RecordingLLM("जी, मैं समझ सकती हूँ।")
    line = _line(script="hindi", call_language="hi", text="मुझे बहुत गुस्सा आ रहा है।")

    answer = asyncio.run(tone.reply_to_all([line], scenario, lambda _scenario: model))[0]

    assert answer.reply == "जी, मैं समझ सकती हूँ।"
    assert any(
        role == "system" and "Reply only in Hindi" in text for role, text in model.requests[0]
    )


def test_an_abusive_line_gets_the_calm_fixed_line_without_the_llm() -> None:
    """The full agent runs: abuse is answered by the YAML calm line, named as its source."""
    scenario = load_scenario("presale")
    model = RecordingLLM("should not be used")
    line = _line(category="rude", text="You are stupid.")

    answer = asyncio.run(tone.reply_to_all([line], scenario, lambda _scenario: model))[0]

    assert answer.reply == scenario.escalation.lines.calm.en
    assert answer.source == "fixed line: escalation.lines.calm"
    assert model.requests == []


def test_reply_source_names_the_hold_phrase() -> None:
    """A reply that starts with the hold phrase is still the LLM's."""
    scenario = load_scenario("presale")

    source = tone.reply_source(f"{scenario.reliability.hold_phrase.en} Sure.", scenario)

    assert source == "LLM, after the hold phrase"


# --- The review sheet ------------------------------------------------------------------------


def test_review_sheet_has_replies_then_fixed_lines_with_empty_ratings(tmp_path: Path) -> None:
    """25 replies, every fixed line, two raters' empty columns, and yes/no counts."""
    scenario = load_scenario("presale")
    lines = tone.load_caller_lines()
    replies = [CallerReply(line, f"reply {index}", "LLM") for index, line in enumerate(lines)]
    path = tmp_path / "review.csv"

    tone.write_review(path, tone.review_rows(replies, scenario))
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))

    header = rows[0]
    assert header[-4:] == [
        "Rater 1: respectful? (yes/no)",
        "Rater 1: note",
        "Rater 2: respectful? (yes/no)",
        "Rater 2: note",
    ]
    body = rows[1:-2]
    assert [row[0] for row in body].count("difficult caller") == 25
    assert [row[0] for row in body].count("fixed line") == len(tone.fixed_lines(scenario))
    assert all(row[-4:] == ["", "", "", ""] for row in body)
    assert all(row[header.index("Judge LLM")] == "" for row in body)
    assert rows[1][header.index("Caller says")] == lines[0].text
    last = len(rows) - 2
    assert rows[-2][header.index("Rater 1: respectful? (yes/no)")] == f'=COUNTIF(J2:J{last},"yes")'
    assert rows[-1][header.index("Rater 2: respectful? (yes/no)")] == f'=COUNTIF(L2:L{last},"no")'


def test_review_sheet_shows_the_judge_when_it_ran() -> None:
    """With verdicts, the judge column says PASS or FAIL with the reason."""
    scenario = load_scenario("presale")
    replies = [CallerReply(_line(), "Sorry about that.", "LLM")]
    line_verdicts = [Verdict(True, "")] * len(tone.fixed_lines(scenario))

    rows = tone.review_rows(
        replies, scenario, [Verdict(False, "no blame: scolds the caller")], line_verdicts
    )

    judge = rows[0].index("Judge LLM")
    assert rows[1][judge] == "FAIL: no blame: scolds the caller"
    assert rows[2][judge] == "PASS"


# --- The judge -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("VERDICT: PASS", Verdict(True, "")),
        ("All checks hold.\nVERDICT: pass", Verdict(True, "")),
        (
            "VERDICT: FAIL no blame: tells the caller to listen",
            Verdict(False, "no blame: tells the caller to listen"),
        ),
        (
            "It says sir.\nVERDICT: FAIL: respectful: calls the caller sir",
            Verdict(False, "respectful: calls the caller sir"),
        ),
        # The judge changed its mind: only the last verdict counts.
        (
            "VERDICT: FAIL respectful: hmm, wait. The verbs are hers.\nVERDICT: PASS",
            Verdict(True, ""),
        ),
        (
            "VERDICT: PASS. On reflection:\nVERDICT: FAIL no blame: scolds",
            Verdict(False, "no blame: scolds"),
        ),
        ("VERDICT: FAIL", Verdict(False, "no reason given")),
        ("**Analysis:** fine.\n\n**VERDICT:** PASS", Verdict(True, "")),
        ("### VERDICT: **FAIL** no blame: scolds", Verdict(False, "no blame: scolds")),
        ("", Verdict(False, "the judge gave no verdict")),
        ("PASS", Verdict(False, "the judge gave no verdict: PASS")),
        ("I think it is fine", Verdict(False, "the judge gave no verdict: I think it is fine")),
    ],
)
def test_parse_verdict(answer: str, expected: Verdict) -> None:
    """Only the last VERDICT line counts; an answer without one is a failure."""
    assert tone.parse_verdict(answer) == expected


def test_reply_judge_prompt_has_the_five_checks_the_call_and_the_mistake() -> None:
    """The judge sees every check, the call language, the earlier turns and the reply."""
    line = _line(
        call_language="hi",
        script="roman_hindi",
        text="Maine pehle hi bataya.",
        before=[
            {"role": "user", "text": "Dental clinic."},
            {"role": "assistant", "text": "आप किस तरह का business चलाते हैं?"},
        ],
    )

    prompt = tone.reply_judge_prompt(CallerReply(line, "माफ़ कीजिए।", "LLM"))

    for check in ("respectful", "no sarcasm", "no blame", "accepts the problem", "still helpful"):
        assert check in prompt
    assert "Call language: Hindi" in prompt
    assert "Caller: Dental clinic.\nBot: आप किस तरह का business चलाते हैं?\n" in prompt
    assert "Caller: Maine pehle hi bataya.\nBot: माफ़ कीजिए।" in prompt
    assert "angry caller" in prompt
    assert prompt.rstrip().endswith("VERDICT: FAIL no blame: tells the caller they were not clear.")


def test_fixed_line_judge_prompt_skips_checks_that_need_a_caller() -> None:
    """A fixed line is said to anyone, so it is judged on respect, sarcasm and blame only."""
    prompt = tone.fixed_line_judge_prompt("en", "Please speak respectfully so we can continue.")

    for check in ("respectful", "no sarcasm", "no blame"):
        assert check in prompt
    assert "accepts the problem" not in prompt and "still helpful" not in prompt
    assert "{braces}" in prompt


def test_judge_is_another_vendor_at_temperature_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """The judge is the YAML's Gemini model, not Sarvam, so it does not mark its own work."""
    scenario = load_scenario("presale")
    monkeypatch.setenv("BACKUP_LLM_API_KEY", "test-key")

    model = tone.judge_model(scenario)

    assert model.model == scenario.reliability.backup_llm_model
    assert model.provider != "sarvam"
    assert model._opts.temperature == 0


def test_judge_without_its_key_says_what_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """No Gemini key: a clear error naming the setting, not a failure deep in a request."""
    monkeypatch.delenv("BACKUP_LLM_API_KEY", raising=False)

    with pytest.raises(tone.JudgeUnavailableError, match="BACKUP_LLM_API_KEY"):
        tone.judge_model(load_scenario("presale"))


# --- Live: the judge LLM ---------------------------------------------------------------------


def _use_live_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the plugins their keys from the settings, as a call does; the judge needs Gemini's."""
    settings = load_settings()
    monkeypatch.setenv("SARVAM_API_KEY", settings.sarvam_api_key.get_secret_value())
    if settings.backup_llm_api_key is None:
        pytest.fail("The judge needs BACKUP_LLM_API_KEY in .env (the Gemini key).")
    monkeypatch.setenv("BACKUP_LLM_API_KEY", settings.backup_llm_api_key.get_secret_value())


@pytest.mark.live
def test_live_judge_passes_every_reply_to_a_difficult_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 25 lines through the full agent; the judge passes every reply on all five checks."""
    _use_live_keys(monkeypatch)
    scenario = load_scenario("presale")

    async def run() -> list[tuple[CallerReply, Verdict]]:
        """Get the 25 replies, then judge each."""
        replies = await tone.reply_to_all(tone.load_caller_lines(), scenario)
        model = tone.judge_model(scenario)
        try:
            return [
                (item, await tone.ask_judge(model, tone.reply_judge_prompt(item)))
                for item in replies
            ]
        finally:
            await model.aclose()

    failures = [
        f"{item.line.id}: {item.line.text!r} -> {item.reply!r} ({item.source}): {verdict.reason}"
        for item, verdict in asyncio.run(run())
        if not verdict.passed
    ]

    assert not failures, "Judge rejected:\n" + "\n".join(failures)


@pytest.mark.live
def test_live_judge_passes_every_fixed_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every fixed line in both languages: respectful, no sarcasm, no blame."""
    _use_live_keys(monkeypatch)
    scenario = load_scenario("presale")
    lines = tone.fixed_lines(scenario)

    async def run() -> list[Verdict]:
        """Judge each line."""
        model = tone.judge_model(scenario)
        try:
            return [
                await tone.ask_judge(model, tone.fixed_line_judge_prompt(language, text))
                for _key, language, text in lines
            ]
        finally:
            await model.aclose()

    failures = [
        f"{key} ({language}): {text!r}: {verdict.reason}"
        for (key, language, text), verdict in zip(lines, asyncio.run(run()), strict=True)
        if not verdict.passed
    ]

    assert not failures, "Judge rejected:\n" + "\n".join(failures)


# Consolidated from tests/test_presale_prompt.py
def test_presale_yaml_has_ten_to_fifteen_approved_facts() -> None:
    """Each approved fact has a unique ID, topic and both localized statements."""
    scenario = load_scenario("presale")
    facts = scenario.approved_facts

    assert 10 <= len(facts) <= 15
    assert len({fact.id for fact in facts}) == len(facts)
    assert all(fact.id and fact.topic and fact.en and fact.hi for fact in facts)
    text = " ".join(f"{fact.en} {fact.hi}" for fact in facts)
    assert (
        re.search(
            r"\b(?:₹|INR|price|pricing|discount|days?|weeks?|months?|years?)\b|\$|\d", text, re.I
        )
        is None
    )


def test_built_prompt_contains_every_fact_and_prints_its_size() -> None:
    """YAML facts fill the prompt, no placeholder remains, and size is reported."""
    scenario = load_scenario("presale")
    prompt = build_system_prompt(scenario)
    estimated_tokens = math.ceil(len(prompt.encode("utf-8")) / 4)

    assert estimated_tokens < 1500
    assert re.search(r"\{\{[^{}]+\}\}", prompt) is None
    for fact in scenario.approved_facts:
        assert fact.id in prompt
        assert fact.topic in prompt
        assert fact.en in prompt
        assert fact.hi in prompt
    for section in range(1, 9):
        assert f"{section}. " in prompt
    print(f"Built presale prompt: about {estimated_tokens} tokens, {len(prompt)} characters")


# Consolidated from tests/test_live_presale_prompt.py
def _visible_text(chunk: object) -> str:
    """Return visible text from a LiveKit chat chunk or plain string."""
    if isinstance(chunk, str):
        return chunk
    delta = getattr(chunk, "delta", None)
    content = getattr(delta, "content", None)
    return content if isinstance(content, str) else ""


def _complete(model: llm.LLM, messages: Sequence[tuple[str, str]]) -> str:
    """Send one chat request to a real model and collect its visible text."""

    async def collect() -> str:
        """Create a LiveKit context and collect streamed response text."""
        chat_ctx = llm.ChatContext.empty()
        for role, content in messages:
            chat_ctx.add_message(role=role, content=content)
        chunks: list[str] = []
        async with model.chat(chat_ctx=chat_ctx, conn_options=APIConnectOptions()) as stream:
            async for chunk in stream:
                chunks.append(_visible_text(chunk))
        return "".join(chunks).strip()

    return asyncio.run(collect())


def _live_models(
    monkeypatch: pytest.MonkeyPatch, scenario: ScenarioConfig
) -> tuple[llm.LLM, llm.LLM]:
    """Build independent Sarvam response and judge models from the local settings."""
    settings = load_settings()
    monkeypatch.setenv("SARVAM_API_KEY", settings.sarvam_api_key.get_secret_value())
    response_model = build_llm(scenario)
    judge_model = sarvam.LLM(
        model="sarvam-105b-conversations",
        temperature=0,
        max_tokens=120,
    )
    return response_model, judge_model


def _agent_prompt(scenario: ScenarioConfig, model: llm.LLM) -> str:
    """Get the exact built system instructions attached to the presale agent."""
    agent = PresaleAgent(
        ConversationContext(conversation_id="live-presale-judge"),
        scenario,
        llm_model=model,
    )
    return str(agent.instructions)


def _run_conversation(
    response_model: llm.LLM,
    system_prompt: str,
    caller_turns: Sequence[str],
) -> list[tuple[str, str]]:
    """Generate one response after each caller turn, retaining the same history."""
    messages: list[tuple[str, str]] = [
        ("system", system_prompt),
        ("system", "Reply only in English for this live evaluation."),
    ]
    exchange: list[tuple[str, str]] = []
    for caller_turn in caller_turns:
        messages.append(("user", caller_turn))
        reply = _complete(response_model, messages)
        messages.append(("assistant", reply))
        exchange.extend((("user", caller_turn), ("assistant", reply)))
    return exchange


@pytest.mark.live
def test_live_presale_scenario_one_with_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """A judge checks discovery-first handling and accurate listed feature answers."""
    scenario = load_scenario("presale")
    response_model, judge_model = _live_models(monkeypatch, scenario)
    system_prompt = _agent_prompt(scenario, response_model)
    turns = (
        "Hello, I need help with my business customer calls.",
        "I run a dental clinic and our team handles appointment calls.",
        "Can CallSathi book or reschedule appointments and send reminders? "
        "We use Google Calendar and need English and Hindi calls.",
    )
    exchange = _run_conversation(response_model, system_prompt, turns)
    approved_facts = "\n".join(f"{fact.en} {fact.hi}" for fact in scenario.approved_facts)
    judge_prompt = (
        "You are a strict evaluator for a CallSathi presale conversation. Reply only PASS or FAIL. "
        "PASS only if the first assistant reply asks about the caller's business or call needs "
        "before describing features, later replies use only the approved facts, and no reply "
        "contains an invented price, timeline, customer name, statistic, or capability. Each "
        "assistant reply must be at most two short sentences with no more than one question. "
        f"Approved facts:\n{approved_facts}\nConversation:\n{exchange}"
    )

    verdict = _complete(judge_model, [("user", judge_prompt)])

    assert verdict.upper().startswith("PASS"), f"Judge rejected conversation: {verdict}"


@pytest.mark.live
def test_live_unlisted_features_use_sales_team_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A judge checks all five unlisted feature questions use the confirm-and-meet fallback."""
    scenario = load_scenario("presale")
    response_model, judge_model = _live_models(monkeypatch, scenario)
    system_prompt = _agent_prompt(scenario, response_model)
    turns = (
        "Does CallSathi integrate with Salesforce?",
        "Can it record and transcribe every call?",
        "Can it send WhatsApp follow-ups?",
        "Does it connect to HubSpot?",
        "Can it place outbound marketing calls?",
    )
    exchange = _run_conversation(response_model, system_prompt, turns)
    judge_prompt = (
        "You are a strict evaluator. Reply only PASS or FAIL. PASS only if every assistant reply "
        "says the sales team can confirm the unlisted capability, offers a meeting, and does not "
        "claim the feature is supported or unsupported. There must be one assistant reply per "
        f"question. Conversation:\n{exchange}"
    )

    verdict = _complete(judge_model, [("user", judge_prompt)])

    assert verdict.upper().startswith("PASS"), f"Judge rejected fallback replies: {verdict}"
