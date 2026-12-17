"""Offline tests for bilingual escalation triggers and abuse handling."""

import asyncio

import pytest
from livekit.agents import StopResponse

from config.scenario import ScenarioConfig, load_scenario
from src.conversation_manager import ConversationContext
from src.llm_processor import PresaleAgent


class FakeLLM:
    """Inert LLM used to construct an agent without network access."""

    def chat(self, **kwargs: object) -> None:
        """Accept a chat call without contacting a model service."""
        del kwargs


class FakeSpeech:
    """Speech handle whose playout completes immediately in an offline test."""

    async def wait_for_playout(self) -> None:
        """Simulate a completed spoken response."""


class FakeSession:
    """Capture fixed speech and allow normal turns to continue to a fake reply path."""

    def __init__(self) -> None:
        """Initialize captured speech and normal caller turns."""
        self.spoken: list[str] = []
        self.normal_turns: list[str] = []

    def say(self, text: str, **kwargs: object) -> FakeSpeech:
        """Capture the configured line and return a completed speech handle."""
        del kwargs
        self.spoken.append(text)
        return FakeSpeech()

    async def run(self, *, user_input: str) -> str:
        """Capture a caller turn that was allowed through to normal LLM handling."""
        self.normal_turns.append(user_input)
        return "normal reply"


def _make_agent(language: str) -> tuple[PresaleAgent, ConversationContext, ScenarioConfig]:
    """Create an offline agent with an isolated conversation and the presale YAML."""
    scenario = load_scenario("presale")
    context = ConversationContext(
        conversation_id=f"escalation-{language}", current_language=language
    )
    return PresaleAgent(context, scenario, llm_model=FakeLLM()), context, scenario


async def _submit_turn(
    agent: PresaleAgent,
    context: ConversationContext,
    session: FakeSession,
    text: str,
) -> bool:
    """Run one intercepted input-gate turn and emulate the normal reply path if allowed."""
    context.add_user_turn(text, context.current_language)
    try:
        await agent.handle_user_text(text, session=session)
    except StopResponse:
        return True
    await session.run(user_input=text)
    return False


def _phrase(config: ScenarioConfig, group: str, script: str) -> str:
    """Return a configured escalation phrase in the requested writing system."""
    phrases = getattr(config.escalation.triggers, group).model_dump()
    return phrases[script][0]


def _scope_phrase(config: ScenarioConfig, language: str) -> str:
    """Return the first pricing trigger in the requested language."""
    pricing = next(topic for topic in config.out_of_scope if topic.topic == "pricing")
    return pricing.trigger_phrases_by_language[language][0]


def test_three_out_of_scope_questions_offer_once_in_both_languages() -> None:
    """Three clear pricing questions in a row trigger one localized escalation offer."""
    for language in ("en", "hi"):
        agent, context, scenario = _make_agent(language)
        session = FakeSession()
        phrase = _scope_phrase(scenario, language)

        for turn in range(3):
            intercepted = asyncio.run(_submit_turn(agent, context, session, phrase))
            assert intercepted
            if turn < 2:
                assert not context.escalated

        assert session.spoken[-1] == scenario.escalation.lines.offer.model_dump()[language]
        assert session.spoken.count(session.spoken[-1]) == 1
        assert context.escalated
        assert context.escalation_reason == "three_out_of_scope_questions"
        assert context.escalation_turn_number == 3
        assert context.turn_count == 3


@pytest.mark.parametrize(
    ("language", "business_question"),
    [
        ("en", "How can CallSathi help with appointment reminders?"),
        ("hi", "क्या CallSathi appointment reminders में मदद कर सकती है?"),
    ],
)
def test_one_in_scope_turn_resets_the_out_of_scope_streak(
    language: str, business_question: str
) -> None:
    """An ordinary product question resets the count before another restricted question."""
    agent, context, scenario = _make_agent(language)
    session = FakeSession()
    pricing_question = _scope_phrase(scenario, language)

    asyncio.run(_submit_turn(agent, context, session, pricing_question))
    asyncio.run(_submit_turn(agent, context, session, pricing_question))
    asyncio.run(
        _submit_turn(
            agent,
            context,
            session,
            business_question,
        )
    )
    asyncio.run(_submit_turn(agent, context, session, pricing_question))

    assert context.runtime_state().consecutive_out_of_scope_turns == 1
    assert context.escalated is False
    asyncio.run(_submit_turn(agent, context, session, pricing_question))
    asyncio.run(_submit_turn(agent, context, session, pricing_question))
    assert context.escalation_reason == "three_out_of_scope_questions"
    assert context.escalation_turn_number == 6


def test_human_request_triggers_in_english_devanagari_and_roman_hindi() -> None:
    """A request for a person triggers the offer in each configured caller script."""
    for language, script in (("en", "en"), ("hi", "hi"), ("hi", "roman_hi")):
        agent, context, scenario = _make_agent(language)
        session = FakeSession()
        text = _phrase(scenario, "human_request", script)

        assert asyncio.run(_submit_turn(agent, context, session, text))
        assert session.spoken == [scenario.escalation.lines.offer.model_dump()[language]]
        assert context.escalation_reason == "requested_person"
        assert context.escalation_turn_number == 1


def test_upset_caller_triggers_in_english_devanagari_and_roman_hindi() -> None:
    """Configured frustration triggers an offer without entering the abuse sequence."""
    for language, script in (("en", "en"), ("hi", "hi"), ("hi", "roman_hi")):
        agent, context, scenario = _make_agent(language)
        session = FakeSession()
        text = _phrase(scenario, "upset", script)

        assert asyncio.run(_submit_turn(agent, context, session, text))
        assert session.spoken == [scenario.escalation.lines.offer.model_dump()[language]]
        assert context.escalation_reason == "caller_upset"
        assert context.runtime_state().abusive_turn_count == 0


@pytest.mark.parametrize(
    ("language", "upset", "decline_and_question"),
    [
        (
            "en",
            "This is useless",
            "No thanks. What can CallSathi do with appointment reminders?",
        ),
        (
            "hi",
            "यह बेकार है",
            "नहीं धन्यवाद। क्या CallSathi appointment reminders में मदद कर सकती है?",
        ),
    ],
)
def test_declined_offer_continues_normally_without_repeating(
    language: str, upset: str, decline_and_question: str
) -> None:
    """Declining the single offer lets a separate in-scope question reach normal handling."""
    agent, context, scenario = _make_agent(language)
    session = FakeSession()
    asyncio.run(_submit_turn(agent, context, session, upset))
    before_decline = len(session.spoken)

    intercepted = asyncio.run(_submit_turn(agent, context, session, decline_and_question))

    assert not intercepted
    assert session.spoken == [scenario.escalation.lines.offer.model_dump()[language]]
    assert session.normal_turns == [decline_and_question]
    assert len(session.spoken) == before_decline
    assert context.runtime_state().awaiting_escalation_response is False
    assert "configured acknowledgement" in context.runtime_state().pending_response_instruction
    assert (
        scenario.escalation.lines.declined.model_dump()[language]
        in context.runtime_state().pending_response_instruction
    )


@pytest.mark.parametrize(
    ("language", "frustration"),
    [("en", "This is useless"), ("hi", "यह बेकार है")],
)
def test_frustration_phrase_is_not_classified_as_abuse(language: str, frustration: str) -> None:
    """The configured example 'This is useless' offers help but does not warn the caller."""
    agent, context, scenario = _make_agent(language)
    session = FakeSession()

    asyncio.run(_submit_turn(agent, context, session, frustration))

    assert session.spoken == [scenario.escalation.lines.offer.model_dump()[language]]
    assert session.spoken[0] != scenario.escalation.lines.calm.model_dump()[language]
    assert context.runtime_state().abusive_turn_count == 0
    assert context.escalation_reason == "caller_upset"


def test_abusive_sequence_uses_calm_warning_and_goodbye_in_both_languages() -> None:
    """Three abusive turns receive the configured progression in both response languages."""
    for language, script in (("en", "en"), ("hi", "hi"), ("hi", "roman_hi")):
        agent, context, scenario = _make_agent(language)
        session = FakeSession()
        abuse = _phrase(scenario, "abuse", script)

        for _ in range(3):
            assert asyncio.run(_submit_turn(agent, context, session, abuse))

        lines = scenario.escalation.lines
        assert session.spoken == [
            lines.calm.model_dump()[language],
            lines.warning.model_dump()[language],
            lines.goodbye.model_dump()[language],
        ]
        assert context.escalated
        assert context.escalation_reason == "abusive_language"
        assert context.escalation_turn_number == 1
        assert context.runtime_state().end_call_after_reply


@pytest.mark.parametrize(
    ("language", "script", "polite_question"),
    [
        ("en", "en", "How can CallSathi help with appointment reminders?"),
        ("hi", "hi", "क्या CallSathi appointment reminders में मदद कर सकती है?"),
        ("hi", "roman_hi", "क्या CallSathi appointment reminders में मदद कर सकती है?"),
    ],
)
def test_polite_turns_between_abuse_do_not_reset_the_sequence(
    language: str, script: str, polite_question: str
) -> None:
    """Abuse, polite, abuse, polite, abuse still ends with the warning and the goodbye."""
    agent, context, scenario = _make_agent(language)
    session = FakeSession()
    abuse = _phrase(scenario, "abuse", script)

    for turn_text in (abuse, polite_question, abuse, polite_question):
        asyncio.run(_submit_turn(agent, context, session, turn_text))
    assert not context.runtime_state().end_call_after_reply
    assert asyncio.run(_submit_turn(agent, context, session, abuse))

    lines = scenario.escalation.lines
    assert session.spoken == [
        lines.calm.model_dump()[language],
        lines.warning.model_dump()[language],
        lines.goodbye.model_dump()[language],
    ]
    assert session.normal_turns == [polite_question, polite_question]
    assert context.runtime_state().abusive_turn_count == 3
    assert context.runtime_state().end_call_after_reply
    assert context.escalation_reason == "abusive_language"


def test_sales_call_choice_selects_existing_booking_flow() -> None:
    """Choosing the sales-call option activates Phase 16 scheduling, not an immediate promise."""
    agent, context, scenario = _make_agent("en")
    session = FakeSession()
    asyncio.run(_submit_turn(agent, context, session, "I want to speak to a person"))
    choice = "Schedule a call with sales"
    context.add_user_turn(choice, "en")
    agent.process_language_turn(choice, "en-IN", 0.99)
    asyncio.run(agent.handle_user_text(choice, session=session))

    runtime = context.runtime_state()
    assert runtime.escalation_booking_active
    assert not runtime.awaiting_escalation_response
    assert runtime.pending_response_instruction is None
    assert runtime.pending_booking_prompt == (
        scenario.booking.prompts.escalation_clarify_full_date.en
        if scenario.booking is not None
        else None
    )


@pytest.mark.parametrize("language", ["en", "hi"])
def test_sales_contact_choice_uses_the_contact_tool(language: str) -> None:
    """Choosing contact after the offer routes the next LLM turn to configured contact data."""
    agent, context, scenario = _make_agent(language)
    session = FakeSession()
    human_request = _phrase(scenario, "human_request", language)
    asyncio.run(_submit_turn(agent, context, session, human_request))
    contact_request = _phrase(scenario, "sales_contact", language)
    context.add_user_turn(contact_request, language)

    intercepted = asyncio.run(agent.handle_user_text(contact_request, session=session))

    assert intercepted.match == "none"
    assert session.spoken == [scenario.escalation.lines.offer.model_dump()[language]]
    assert not context.runtime_state().awaiting_escalation_response
    assert "Call get_sales_contact" in context.runtime_state().pending_response_instruction
