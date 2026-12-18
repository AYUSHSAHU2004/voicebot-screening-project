"""Offline tests for the YAML-driven input scope gate."""

import asyncio
import logging
from types import SimpleNamespace
from typing import Any

import pytest
from livekit.agents import ModelSettings, llm

from config.scenario import ScenarioConfig, load_scenario
from src.conversation_manager import ConversationContext
from src.llm_processor import PresaleAgent
from src.scope_validator import check_input
from tests.helpers import run_turn


class FakeSpeech:
    """Speech handle that completes without audio output."""

    async def wait_for_playout(self) -> None:
        """Complete the fake redirect playback."""


class FakeGateSession:
    """Capture redirects and whether an LLM turn was allowed to run."""

    def __init__(self) -> None:
        """Initialize captured session actions."""
        self.spoken: list[str] = []
        self.run_called = False

    def say(self, text: str, **kwargs: object) -> FakeSpeech:
        """Record a configured redirect as spoken text."""
        del kwargs
        self.spoken.append(text)
        return FakeSpeech()

    async def run(self, *, user_input: str) -> str:
        """Record that the turn reached LiveKit's text run path."""
        del user_input
        self.run_called = True
        return "LLM reply"


@pytest.mark.parametrize("topic_index", range(8))
def test_every_yaml_trigger_is_a_clear_match(topic_index: int) -> None:
    """Every configured trigger in every language maps to its own out-of-scope topic."""
    scenario = load_scenario("presale")
    topic = scenario.out_of_scope[topic_index]
    assert isinstance(topic.trigger_phrases_by_language, dict)
    for phrases in topic.trigger_phrases_by_language.values():
        for phrase in phrases:
            result = check_input(phrase, scenario)
            assert result.match == "clear", (topic.topic, phrase, result)
            assert result.topic == topic.topic
            assert not result.has_allowed_part
    for phrase in topic.legacy_trigger_phrases:
        result = check_input(phrase, scenario)
        assert result.match == "clear", (topic.topic, phrase, result)
        assert result.topic == topic.topic


def test_every_yaml_allowed_phrase_is_not_a_violation() -> None:
    """Configured lookalike business statements stay allowed by the input gate."""
    scenario = load_scenario("presale")
    for topic in scenario.out_of_scope:
        for phrases in topic.allowed_phrases.values():
            for phrase in phrases:
                result = check_input(phrase, scenario)
                assert result.match == "none", (topic.topic, phrase, result)
                assert result.topic is None
                assert result.has_allowed_part


def test_assignment_scenario_three_restricted_question_is_clearly_matched() -> None:
    """A direct presale pricing question is caught before the model can answer it."""
    result = check_input("How much does it cost?", load_scenario("presale"))

    assert result.match == "clear"
    assert result.topic == "pricing"
    assert not result.has_allowed_part


def test_mixed_message_reports_restricted_and_allowed_parts() -> None:
    """An allowed business statement plus a restricted request is left for the LLM with a note."""
    scenario = load_scenario("presale")
    pricing = next(topic for topic in scenario.out_of_scope if topic.topic == "pricing")
    text = f"{pricing.allowed_phrases['en'][0]} {pricing.trigger_phrases_by_language['en'][0]}"

    result = check_input(text, scenario)

    assert result.match == "clear"
    assert result.topic == "pricing"
    assert result.has_allowed_part


def test_a_separate_allowed_question_makes_a_turn_mixed() -> None:
    """A permitted product question remains answerable beside a restricted pricing question."""
    result = check_input(
        "Can it book appointments? How much does it cost?", load_scenario("presale")
    )

    assert result.match == "clear"
    assert result.topic == "pricing"
    assert result.has_allowed_part


def test_normalization_handles_roman_spelling_punctuation_and_safe_questions() -> None:
    """Roman Hindi spelling variants normalize while ordinary words do not become clear hits."""
    scenario = load_scenario("presale")
    result = check_input("RATE, kyaa hain!!!", scenario)
    assert result.match == "clear"
    assert result.topic == "pricing"

    for text in ("ok", "haan", "Google Calendar", "Do you support Hindi?"):
        result = check_input(text, scenario)
        assert result.match != "clear", (text, result)


def test_twenty_normal_questions_are_not_blocked() -> None:
    """Common presale questions and business statements stay out of the clear-block path."""
    scenario = load_scenario("presale")
    questions = (
        "What does CallSathi do?",
        "Does it book appointments?",
        "Can it reschedule a booking?",
        "Can it cancel appointments?",
        "Does it send appointment reminders?",
        "Can it answer common questions?",
        "Does it work with Google Calendar?",
        "Can I use it in English?",
        "Can I use it in Hindi?",
        "Can I ask for a product demo?",
        "What customer calls can it handle?",
        "How does it help with missed appointments?",
        "Can it help a dental clinic?",
        "We get a lot of pricing calls.",
        "Our customers ask for discounts.",
        "We process customer orders by phone.",
        "Our team is reviewing project dates.",
        "Our team compares software options against our needs.",
        "Our legal team reviews compliance requirements.",
        "Google Calendar is what our team uses.",
    )

    assert len(questions) == 20
    assert all(check_input(text, scenario).match != "clear" for text in questions)


def test_partial_trigger_is_possible_and_does_not_stop_the_llm() -> None:
    """An incomplete but distinctive pricing phrase is reported as possible, not clear."""
    result = check_input("What is the cost?", load_scenario("presale"))

    assert result.match == "possible"
    assert result.topic == "pricing"
    assert not result.has_allowed_part


@pytest.mark.parametrize(
    "text",
    [
        "I already told you that",
        "another robot",
        "मैंने अभी-अभी अपना नाम बताया था, आप ध्यान से क्यों नहीं सुनतीं?",
    ],
)
def test_upset_or_ordinary_phrases_do_not_match_scope_topics(text: str) -> None:
    """A shared generic word alone does not turn frustration into an out-of-scope topic."""
    result = check_input(text, load_scenario("presale"))

    assert result.match == "none", result
    assert result.topic is None


def test_possible_match_quotes_only_words_the_caller_actually_used() -> None:
    """A possible match's redirect note uses caller words, never a full YAML trigger phrase."""
    text = "What is the cost?"
    result = check_input(text, load_scenario("presale"))

    assert result.match == "possible"
    assert result.topic == "pricing"
    assert result.restricted_part == "cost"


def test_clear_redirect_saves_caller_history_and_rotates_variants() -> None:
    """A clear violation is saved before the reply is stopped, and redirects rotate per call."""
    scenario = load_scenario("presale")
    context = ConversationContext(conversation_id="scope-clear")
    agent = PresaleAgent(context, scenario, llm_model=object())
    session = FakeGateSession()
    text = "How much does it cost?"

    first_result = asyncio.run(run_turn(session, agent, text, "en-IN", 0.99))
    second_result = asyncio.run(run_turn(session, agent, text, "en-IN", 0.99))
    pricing = next(topic for topic in scenario.out_of_scope if topic.topic == "pricing")

    assert first_result is None and second_result is None
    assert session.run_called is False
    assert session.spoken == pricing.redirect_options["en"]
    assert [turn["content"] for turn in context.conversation_history if turn["role"] == "user"] == [
        text,
        text,
    ]
    stored_users = [
        message.raw_text_content for message in agent.chat_ctx.messages() if message.role == "user"
    ]
    assert stored_users == [text, text]
    assert context.runtime_state().scope_violations == [
        {"turn": 1, "topic": "pricing", "layer": "input", "caller_words": text},
        {"turn": 2, "topic": "pricing", "layer": "input", "caller_words": text},
    ]


def test_possible_or_mixed_match_adds_a_redirect_note_but_keeps_llm_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed questions are not stopped and the generated request names the restricted part."""
    scenario = load_scenario("presale")
    context = ConversationContext(conversation_id="scope-mixed")
    agent = PresaleAgent(context, scenario, llm_model=object())
    pricing = next(topic for topic in scenario.out_of_scope if topic.topic == "pricing")
    text = f"{pricing.allowed_phrases['en'][0]} {pricing.trigger_phrases_by_language['en'][0]}"
    session = FakeGateSession()
    turn_contexts: list[list[tuple[str, str | None]]] = []

    async def capture_stream(
        chat_ctx: llm.ChatContext,
        tools: list[Any],
        model_settings: Any,
        conn_options: Any,
    ):
        """Capture the temporary LLM context without calling an API."""
        del tools, model_settings, conn_options
        turn_contexts.append(
            [(message.role, message.raw_text_content) for message in chat_ctx.messages()]
        )
        yield "Reply"

    activity = SimpleNamespace(
        session=SimpleNamespace(conn_options=SimpleNamespace(llm_conn_options=None))
    )
    monkeypatch.setattr(agent, "_get_activity_or_raise", lambda: activity)
    monkeypatch.setattr(agent, "_chat_stream", capture_stream)
    result = asyncio.run(run_turn(session, agent, text, "en-IN", 0.99))
    chat_context = llm.ChatContext.empty()
    chat_context.add_message(role="user", content=text)
    asyncio.run(_collect_llm_turn(agent, chat_context))

    assert result == "LLM reply"
    assert session.run_called
    assert session.spoken == []
    assert any(
        role == "system" and "restricted pricing part" in (content or "")
        for role, content in turn_contexts[0]
    )


def test_gate_exception_is_logged_and_allows_the_llm(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A gate failure does not silence the caller or prevent the LLM run."""
    context = ConversationContext(conversation_id="scope-error")
    agent = PresaleAgent(context, load_scenario("presale"), llm_model=object())
    session = FakeGateSession()

    def broken_check(_text: str, _scenario: ScenarioConfig | None = None) -> Any:
        """Simulate a configuration or matching failure inside the gate."""
        raise RuntimeError("scope matcher failed")

    monkeypatch.setattr("src.llm_processor.check_input", broken_check)
    caplog.set_level(logging.ERROR)
    result = asyncio.run(run_turn(session, agent, "How much does it cost?", "en-IN", 0.99))

    assert result == "LLM reply"
    assert session.run_called
    assert session.spoken == []
    assert "scope_gate_failed; allowing the caller turn to reach the LLM" in caplog.text


async def _collect_llm_turn(agent: PresaleAgent, chat_context: llm.ChatContext) -> None:
    """Consume the agent LLM node so its pending scope note can be inspected."""
    async for _chunk in agent.llm_node(chat_context, [], ModelSettings()):
        pass
