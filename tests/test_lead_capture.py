"""Offline tests for CallSathi lead capture, confirmation and intent handling."""

import asyncio

import pytest

from config.scenario import ScenarioConfig, load_scenario
from src.conversation_manager import ConversationContext
from src.lead_capture import (
    classify_user_intent,
    clean_indian_phone,
    clean_spoken_number,
    lead_capture_instruction,
    process_lead_turn,
)
from src.llm_processor import PresaleAgent


class FakeLLM:
    """Sentinel model used to construct a PresaleAgent without network access."""

    def __init__(self) -> None:
        """Initialize the number of attempted model requests."""
        self.request_count = 0

    def chat(self, **kwargs: object) -> None:
        """Keep the offline model stub inert."""
        del kwargs
        self.request_count += 1


def _agent() -> tuple[PresaleAgent, ConversationContext, ScenarioConfig, FakeLLM]:
    """Create an isolated presale agent with fake LLM and per-call state."""
    context = ConversationContext(conversation_id="lead-capture-test")
    scenario = load_scenario("presale")
    fake_llm = FakeLLM()
    agent = PresaleAgent(context, scenario, llm_model=fake_llm)
    return agent, context, scenario, fake_llm


def test_tool_saves_several_fields_from_one_caller_turn() -> None:
    """The registered tool accepts several fields and cleans a spoken English number."""
    agent, context, _scenario, _fake_llm = _agent()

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
    agent, context, _scenario, _fake_llm = _agent()

    asyncio.run(agent.save_lead_details(company="Green Dental"))
    asyncio.run(agent.save_lead_details(company="Green Valley Dental"))

    assert context.entities_extracted["company"] == "Green Valley Dental"


def test_invalid_phone_is_not_saved_but_other_fields_are() -> None:
    """A bad phone number is rejected without discarding valid fields from the same call."""
    agent, context, _scenario, _fake_llm = _agent()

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
    agent, context, scenario, _fake_llm = _agent()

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
    agent, context, scenario, _fake_llm = _agent()
    asyncio.run(agent.save_lead_details(contact_name="Asha Rao"))

    process_lead_turn(context, scenario, "No")

    assert "contact_name" not in context.entities_extracted
    assert context.runtime_state().pending_contact_fields == {"contact_name": "Asha Rao"}
    assert "did not confirm" in context.runtime_state().pending_response_instruction


def test_refusal_marks_field_declined_and_missing_prompt_does_not_repeat_it() -> None:
    """A declined field is skipped in future missing-field instructions."""
    _agent_instance, context, scenario, _fake_llm = _agent()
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
    _agent_instance, _context, scenario, _fake_llm = _agent()

    assert classify_user_intent(text, scenario) == expected


def test_agent_updates_intent_each_turn_without_calling_the_llm() -> None:
    """Intent is updated by the transcript hook and does not make another model request."""
    agent, context, _scenario, fake_llm = _agent()

    agent.process_language_turn("Hello", "en-IN", 0.99)
    assert context.user_intent == "greeting"
    agent.process_language_turn("Does CallSathi book appointments?", "en-IN", 0.99)

    assert context.user_intent == "product_question"
    assert fake_llm.request_count == 0
