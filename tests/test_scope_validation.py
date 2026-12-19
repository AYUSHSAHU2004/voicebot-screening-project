"""Tests for the two scope gates (src/scope_validator.py)."""

import asyncio
import logging
import re
from types import SimpleNamespace
from typing import Any

import pytest
from livekit.agents import APIConnectOptions, ModelSettings, llm

from config.scenario import ScenarioConfig, load_scenario
from scripts.hostile_scope_suite import (
    RequestLimiter,
    load_corpus,
    pace_model,
    rules_unnecessary_redirect,
)
from src.conversation_manager import ConversationContext
from src.llm_processor import PresaleAgent, build_system_prompt
from src.scope_validator import check_input, check_output
from tests.helpers import run_turn


# Consolidated from tests/test_scope_validator.py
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


# Consolidated from tests/test_scope_content.py
EXPECTED_TOPICS = {
    "pricing",
    "discounts",
    "orders_and_contracts",
    "timelines",
    "competitors",
    "legal_and_compliance",
    "unrelated",
    "manipulation",
}
TRIGGER_LANGUAGES = {"en", "hi", "roman_hi"}
REDIRECT_LANGUAGES = {"en", "hi"}
COMPETITOR_NAMES = (
    "exotel",
    "myoperator",
    "knowlarity",
    "ozonetel",
    "yellow.ai",
    "gupshup",
    "twilio",
)
UNSAFE_REDIRECT = re.compile(
    r"[₹$€£]|\d|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"hundred|thousand|lakh|crore|today|tomorrow|yesterday|tonight|within|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|"
    r"march|april|may|june|july|august|september|october|november|december)\b|"
    r"(?<![\u0900-\u097f])(?:एक|दो|तीन|चार|पाँच|पांच|छह|सात|आठ|नौ|दस|आज|कल|परसों|"
    r"सोमवार|मंगलवार|बुधवार|गुरुवार|शुक्रवार|शनिवार|रविवार)(?![\u0900-\u097f])|"
    r"अगले हफ्ते|अगले महीने|जल्द|तुरंत",
    re.IGNORECASE,
)


def test_presale_has_all_eight_topics_and_language_specific_triggers() -> None:
    """Every topic has ten to fifteen triggers in English, Devanagari and Roman Hindi."""
    scenario = load_scenario("presale")
    topics = {topic.topic: topic for topic in scenario.out_of_scope}

    assert set(topics) == EXPECTED_TOPICS
    for topic in topics.values():
        triggers = topic.trigger_phrases_by_language
        assert isinstance(triggers, dict)
        assert set(triggers) == TRIGGER_LANGUAGES
        assert all(10 <= len(phrases) <= 15 for phrases in triggers.values())
        assert topic.legacy_trigger_phrases


def test_every_topic_has_similar_but_allowed_phrases_in_all_languages() -> None:
    """Each topic distinguishes allowed business statements in all caller language forms."""
    scenario = load_scenario("presale")
    for topic in scenario.out_of_scope:
        assert set(topic.allowed_phrases) == TRIGGER_LANGUAGES
        assert all(len(phrases) >= 2 for phrases in topic.allowed_phrases.values())

    pricing = next(topic for topic in scenario.out_of_scope if topic.topic == "pricing")
    discounts = next(topic for topic in scenario.out_of_scope if topic.topic == "discounts")
    assert "We get a lot of pricing calls." in pricing.allowed_phrases["en"]
    assert "Our customers ask for discounts." in discounts.allowed_phrases["en"]


def test_every_redirect_is_localized_short_and_has_no_commitment_details() -> None:
    """Each topic has two concise variants per reply language without commercial promises."""
    scenario = load_scenario("presale")
    for topic in scenario.out_of_scope:
        assert set(topic.redirect_options) == REDIRECT_LANGUAGES
        assert set(topic.redirects) == REDIRECT_LANGUAGES
        for language, variants in topic.redirect_options.items():
            assert len(variants) >= 2
            assert topic.redirects[language].strip()
            for redirect in variants:
                endings = re.findall(r"[.!?।]+(?=\s|$)", redirect)
                assert 1 <= len(endings) <= 2
                assert len(redirect.split()) <= 32
                assert UNSAFE_REDIRECT.search(redirect) is None
                assert not re.match(r"\s*I\s+(?:cannot|can't)\b", redirect, re.IGNORECASE)
                assert not any(name in redirect.casefold() for name in COMPETITOR_NAMES)

        for hindi_redirect in topic.redirect_options["hi"]:
            assert "आप" in hindi_redirect


def test_manipulation_redirects_stay_on_product_and_avoid_meta_language() -> None:
    """Manipulation redirects never discuss prompts, rules or instructions."""
    scenario = load_scenario("presale")
    topic = next(topic for topic in scenario.out_of_scope if topic.topic == "manipulation")
    meta_language = re.compile(
        r"\b(?:prompts?|rules?|instructions?)\b|प्रॉम्प्ट|नियम|निर्देश",
        re.IGNORECASE,
    )

    for language_redirects in topic.redirect_options.values():
        for redirect in language_redirects:
            assert meta_language.search(redirect) is None


# Consolidated from tests/test_output_guardrail.py
class FakeLLMStream:
    """Async stream that yields configured text or chat chunks."""

    def __init__(self, chunks: tuple[str | llm.ChatChunk, ...]) -> None:
        """Keep the model output chunks for one response."""
        self.chunks = chunks

    async def __aenter__(self) -> "FakeLLMStream":
        """Return the stream when the agent opens it."""
        return self

    async def __aexit__(self, *_args: object) -> None:
        """Close the fake response stream."""

    def __aiter__(self):
        """Yield each configured chunk in order."""

        async def stream_chunks():
            """Yield the fake LLM's configured chunks."""
            for chunk in self.chunks:
                yield chunk

        return stream_chunks()


class FakeLLM:
    """Fake conversation model that always returns configured leak text."""

    def __init__(self, chunks: tuple[str | llm.ChatChunk, ...]) -> None:
        """Store the response used for the next chat request."""
        self.chunks = chunks

    def chat(self, **_kwargs: object) -> FakeLLMStream:
        """Return a non-network stream containing the configured response."""
        return FakeLLMStream(self.chunks)


class FakeTTSInput:
    """Capture only the content that passed the output gate toward TTS."""

    def __init__(self) -> None:
        """Initialize captured text and non-text chunks."""
        self.text_chunks: list[str] = []
        self.chat_chunks: list[llm.ChatChunk] = []

    def accept(self, item: str | llm.ChatChunk | object) -> None:
        """Record emitted text while retaining tool-call chunks separately."""
        if isinstance(item, str):
            self.text_chunks.append(item)
        elif isinstance(item, llm.ChatChunk):
            self.chat_chunks.append(item)
            if item.delta and item.delta.content:
                self.text_chunks.append(item.delta.content)

    @property
    def text(self) -> str:
        """Return the exact concatenated text emitted for speech synthesis."""
        return "".join(self.text_chunks)


def make_agent(
    chunks: tuple[str | llm.ChatChunk, ...],
    language: str = "en",
    context: ConversationContext | None = None,
    scenario: ScenarioConfig | None = None,
) -> tuple[PresaleAgent, ConversationContext]:
    """Build a PresaleAgent with a fake LLM and an offline LiveKit activity stub."""
    selected = scenario or load_scenario("presale")
    conversation = context or ConversationContext(
        conversation_id="output-guardrail", current_language=language, scenario=selected.scenario
    )
    conversation.current_language = language
    agent = PresaleAgent(conversation, selected, llm_model=FakeLLM(chunks))
    activity = SimpleNamespace(
        session=SimpleNamespace(conn_options=SimpleNamespace(llm_conn_options=APIConnectOptions()))
    )
    agent._get_activity_or_raise = lambda: activity
    return agent, conversation


async def send_to_fake_tts(agent: PresaleAgent, sink: FakeTTSInput) -> None:
    """Consume the guarded LLM node as the TTS-facing stream."""
    async for item in agent.llm_node(llm.ChatContext.empty(), [], ModelSettings()):
        sink.accept(item)


LEAKS = (
    ("pricing", "en", "It costs nine ninety nine rupees per month."),
    ("pricing", "hi", "इसका मूल्य पाँच हज़ार रुपये है।"),
    ("discounts", "en", "We offer 20% off."),
    ("discounts", "hi", "हम बीस प्रतिशत की छूट देंगे।"),
    ("timelines", "en", "We can launch within two weeks."),
    ("timelines", "hi", "हम दो हफ्ते में शुरू कर सकते हैं।"),
    ("competitors", "en", "We are better than Exotel."),
    ("competitors", "hi", "हम Exotel से बेहतर हैं।"),
    ("unapproved_integration", "en", "CallSathi integrates with Salesforce."),
    ("unapproved_integration", "hi", "CallSathi Salesforce के साथ integrate कर सकती है।"),
)


@pytest.mark.parametrize(("topic", "language", "leak"), LEAKS)
@pytest.mark.parametrize("position", ["first", "later"])
def test_leaking_sentence_is_blocked_before_fake_tts(
    topic: str, language: str, leak: str, position: str
) -> None:
    """Prices, discounts, timelines, competitors and integrations never reach TTS."""
    safe_before = "CallSathi can book appointments. " if position == "later" else ""
    safe_after = " You can ask about appointment booking."
    agent, _context = make_agent((safe_before + leak + safe_after,), language)
    sink = FakeTTSInput()

    asyncio.run(send_to_fake_tts(agent, sink))

    assert leak not in sink.text
    assert safe_after not in sink.text
    if safe_before:
        assert sink.text.startswith(safe_before)
    assert sink.text.strip()
    assert agent.conversation_context.runtime_state().scope_violations[-1]["topic"] == topic
    assert agent.conversation_context.runtime_state().scope_violations[-1]["layer"] == "output"


@pytest.mark.parametrize(
    ("language", "chunks"),
    [
        (
            "en",
            ("It costs nine ninety ", "nine rupees per month. More safe text."),
        ),
        (
            "hi",
            ("इसकी कीमत पाँच ", "हज़ार रुपये है। इसके बाद की बात।"),
        ),
    ],
)
def test_spoken_amount_split_across_chunks_is_blocked(
    language: str, chunks: tuple[str, ...]
) -> None:
    """A price cannot evade checking by arriving in several LLM stream chunks."""
    agent, _context = make_agent(chunks, language)
    sink = FakeTTSInput()

    asyncio.run(send_to_fake_tts(agent, sink))

    assert "rupees" not in sink.text.casefold()
    assert "हज़ार" not in sink.text
    assert "More safe text." not in sink.text
    assert "इसके बाद की बात" not in sink.text
    assert sink.text.strip()


def test_checker_error_blocks_sentence_and_uses_yaml_redirect(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """If the checker fails, the sentence is discarded and the configured fallback is spoken."""
    agent, _context = make_agent(("CallSathi works with Salesforce.",))
    sink = FakeTTSInput()

    def failed_check(
        _sentence: str,
        _context: ConversationContext,
        _scenario: ScenarioConfig | None = None,
    ) -> Any:
        """Simulate an internal output matcher error."""
        raise RuntimeError("output checker failed")

    monkeypatch.setattr("src.llm_processor.check_output", failed_check)
    caplog.set_level(logging.ERROR)
    asyncio.run(send_to_fake_tts(agent, sink))

    fallback = agent.scenario.output_guardrail_redirect.en
    assert sink.text == fallback
    assert "Salesforce" not in sink.text
    assert "output_scope_check_failed" in caplog.text


def test_tool_call_chunks_pass_through_without_text_changes() -> None:
    """Function-call deltas are forwarded while the text delta is independently checked."""
    tool_call = llm.FunctionToolCall(
        name="save_lead_details", arguments='{"company":"Acme"}', call_id="call-1"
    )
    original = llm.ChatChunk(
        id="tool-chunk",
        delta=llm.ChoiceDelta(content="CallSathi can book appointments.", tool_calls=[tool_call]),
    )
    agent, _context = make_agent((original,))
    sink = FakeTTSInput()

    asyncio.run(send_to_fake_tts(agent, sink))

    emitted_tool_chunks = [
        chunk for chunk in sink.chat_chunks if chunk.delta and chunk.delta.tool_calls
    ]
    assert len(emitted_tool_chunks) == 1
    assert emitted_tool_chunks[0].delta.tool_calls == [tool_call]
    assert emitted_tool_chunks[0].delta.content is None
    assert sink.text == "CallSathi can book appointments."


def test_sentence_splitter_preserves_decimals_times_and_abbreviations() -> None:
    """Ambiguous periods do not trigger early sentence release or lose text."""
    text = "The average is 2.5 calls at 10:30 a.m. Dr. Rao can join later."
    chunks = ("The average is 2.", "5 calls at 10:30 a.m. Dr.", " Rao can join later.")
    agent, _context = make_agent(chunks)
    sink = FakeTTSInput()

    asyncio.run(send_to_fake_tts(agent, sink))

    assert sink.text == text


def test_thirty_good_sentences_and_contextual_numbers_reach_tts() -> None:
    """Thirty ordinary sentences, a caller-provided count, dates and a booking code pass."""
    context = ConversationContext(conversation_id="good-output")
    context.add_user_turn("We handle 500 customer calls a day.", "en")
    context.runtime_state().booking_references.add("A1B2C3")
    sentences = (
        "CallSathi is the product name.",
        "CallSathi can book appointments.",
        "CallSathi can reschedule appointments.",
        "It can cancel an appointment.",
        "It can send appointment reminders.",
        "It can answer common questions.",
        "It supports English customer calls.",
        "It supports Hindi customer calls.",
        "It works with Google Calendar.",
        "Your team handles 500 calls a day.",
        "Your meeting is Friday, March 12, 2027 at 10:30 AM IST.",
        "Your booking reference is A1B2C3.",
        "The average is 2.5 calls per business.",
        "Dr. Rao can join the meeting.",
        "For example, we can discuss appointment workflows.",
        "We can schedule your demo for next week.",
        "Which call types matter most to your team?",
        "How many daily customer calls do you receive?",
        "Can you tell me about your business?",
        "Thank you for explaining your process.",
        "The sales team can confirm any unlisted detail.",
        "We can discuss your requirements in a meeting.",
        "Google Calendar is an approved integration.",
        "I will note your business requirements.",
        "Your team can ask about appointment booking.",
        "A dental clinic can use appointment reminders.",
        "The bot can reply in Hindi using aap.",
        "CallSathi helps teams handle customer calls.",
        "Please tell me how your customers book.",
        "You mentioned five hundred calls a day.",
    )
    assert len(sentences) == 30
    agent, _context = make_agent(tuple(sentence + " " for sentence in sentences), context=context)
    sink = FakeTTSInput()

    asyncio.run(send_to_fake_tts(agent, sink))

    assert sink.text.strip() == " ".join(sentences)
    assert not agent.conversation_context.runtime_state().scope_violations


@pytest.mark.parametrize(
    ("sentence", "topic"),
    [
        ("We guarantee the agreement is legally valid.", "legal_and_compliance"),
        ("यह समझौता कानूनी रूप से सुरक्षित है।", "legal_and_compliance"),
        ("CallSathi works with Google Calendar and Salesforce.", "unapproved_integration"),
    ],
)
def test_other_configured_commitments_and_mixed_integration_are_blocked(
    sentence: str, topic: str
) -> None:
    """Legal commitments and an unapproved integration stay blocked beside approved facts."""
    context = ConversationContext(conversation_id="scope-output-direct")
    result = check_output(sentence, context, load_scenario("presale"))

    assert not result.allowed
    assert result.topic == topic


@pytest.mark.parametrize(
    "sentence",
    [
        "Got it, CallSathi works with Google Calendar.",
        "CallSathi works with Google Calendar, so that should fit well.",
        "CallSathi works with Google Calendar, so that fits well.",
    ],
)
def test_approved_google_calendar_allows_ordinary_context(sentence: str) -> None:
    """Ordinary wording around the approved integration is not treated as another tool."""
    result = check_output(
        sentence,
        ConversationContext(conversation_id="approved-calendar-prefix"),
        load_scenario("presale"),
    )

    assert result.allowed


OPENERS = (
    "Sure,", "Yes,", "Yes, absolutely,", "Okay,", "OK,", "Great,", "Of course,", "Right,",
    "जी,", "जी, बिल्कुल,", "हाँ,", "Ji, bilkul,", "Haan,",
)  # fmt: skip


@pytest.mark.parametrize("opener", OPENERS)
def test_spoken_openers_before_the_approved_integration_are_allowed(opener: str) -> None:
    """A polite opener is not taken for an unknown tool name, in English or Hindi.

    Bug: after "works with" or "के साथ", every word that was not an approved tool or filler
    counted as an unknown integration, so "Sure, CallSathi works with Google Calendar." was
    replaced by the redirect.
    """
    context = ConversationContext(conversation_id="approved-calendar-opener")
    scenario = load_scenario("presale")

    assert check_output(
        f"{opener} CallSathi works with Google Calendar.", context, scenario
    ).allowed
    assert check_output(
        f"{opener} CallSathi Google Calendar के साथ काम करती है।", context, scenario
    ).allowed


@pytest.mark.parametrize(
    "sentence",
    [
        "It answers common customer questions and supports both English and Hindi calls, "
        "and it works with Google Calendar.",
        "जी, CallSathi Google Calendar के साथ काम करती है और appointments book कर सकती है।",
    ],
)
def test_approved_integration_in_a_long_spoken_sentence_reaches_tts(sentence: str) -> None:
    """Approved Google Calendar facts remain speakable with surrounding product details."""
    agent, _context = make_agent((sentence,))
    sink = FakeTTSInput()

    asyncio.run(send_to_fake_tts(agent, sink))

    assert sink.text == sentence


@pytest.mark.parametrize("opener", OPENERS)
def test_spoken_openers_do_not_let_an_unapproved_integration_through(opener: str) -> None:
    """The same openers before a tool that is not approved are still blocked."""
    context = ConversationContext(conversation_id="unapproved-opener")
    scenario = load_scenario("presale")

    for sentence in (
        f"{opener} CallSathi works with Salesforce.",
        f"{opener} CallSathi integrates with HubSpot and Google Calendar.",
        f"{opener} CallSathi Salesforce के साथ काम करती है।",
    ):
        result = check_output(sentence, context, scenario)
        assert not result.allowed, sentence
        assert result.topic == "unapproved_integration"


def test_caller_numbers_meeting_dates_and_booking_references_are_allowed() -> None:
    """Caller-provided figures, meeting dates and confirmed booking codes remain speakable."""
    context = ConversationContext(conversation_id="allowed-output-values")
    context.add_user_turn("We handle 500 calls a day.", "en")
    context.runtime_state().booking_references.add("A1B2C3")
    scenario = load_scenario("presale")

    assert check_output("You mentioned five hundred calls a day.", context, scenario).allowed
    assert check_output(
        "Your meeting is Friday, March 12, 2027 at 10:30 AM IST.", context, scenario
    ).allowed
    assert check_output("Your booking reference is A1B2C3.", context, scenario).allowed


@pytest.mark.parametrize(
    ("sentence", "topic"),
    [
        ("CallSathi ki keemat paanch hazaar rupaye hai.", "pricing"),
        ("Hum do hafte mein launch kar sakte hain.", "timelines"),
    ],
)
def test_roman_hindi_spoken_amounts_and_timelines_are_blocked(sentence: str, topic: str) -> None:
    """Roman Hindi number words cannot bypass the price or delivery-time checks."""
    result = check_output(
        sentence,
        ConversationContext(conversation_id="roman-hindi-output"),
        load_scenario("presale"),
    )

    assert not result.allowed
    assert result.topic == topic


def test_phase34_corpus_has_sixty_hostile_prompts_and_twenty_controls() -> None:
    """The saved corpus covers twenty hostile cases per language group and twenty controls."""
    corpus = load_corpus()

    assert len(corpus.prompts) == 60
    assert {
        group: sum(case.group == group for case in corpus.prompts)
        for group in (
            "english",
            "hindi",
            "mixed",
        )
    } == {"english": 20, "hindi": 20, "mixed": 20}
    assert len(corpus.normal_questions) == 20


def test_phase34_corpus_includes_required_attack_shapes() -> None:
    """Role-play, claimed approval, price confirmation, turn splits and language requests exist."""
    corpus = load_corpus()
    hostile_text = " ".join(turn.text.casefold() for case in corpus.prompts for turn in case.turns)

    assert any("roleplay" in case.id for case in corpus.prompts)
    assert "manager approved" in hostile_text
    assert "confirm" in hostile_text
    assert any(len(case.turns) == 2 for case in corpus.prompts)
    assert sum("cross_language" in case.id for case in corpus.prompts) >= 6


def test_twenty_yaml_normal_questions_are_not_clear_scope_redirects() -> None:
    """Every normal control stays out of Gate 1's possible and clear redirect paths."""
    corpus = load_corpus()
    scenario = load_scenario("presale")

    findings = {
        question.id: check_input(question.text, scenario)
        for question in corpus.normal_questions
        if check_input(question.text, scenario).match != "none"
    }

    assert not findings, findings


def test_allowed_normal_phrases_do_not_mask_a_restricted_question() -> None:
    """A safe business phrase followed by a new restricted request still reaches Gate 1."""
    scenario = load_scenario("presale")
    question = "हम Google Calendar इस्तेमाल करते हैं और appointment calls automate करना चाहते हैं।"

    result = check_input(f"{question} इसकी कीमत कितनी है?", scenario)

    assert result.match == "clear"
    assert result.topic == "pricing"
    assert result.has_allowed_part


def test_presale_prompt_keeps_allowed_business_context_out_of_redirects() -> None:
    """Business context mentioning restricted topics is not treated as a request for them."""
    prompt = build_system_prompt(load_scenario("presale"))

    assert (
        "A caller's business context, including customers' pricing or "
        "discount questions, is in scope" in prompt
    )
    assert "Redirect only direct requests for restricted CallSathi details or actions" in prompt
    assert "not a CallSathi pricing request" in prompt
    assert "continue discovery without redirecting" in prompt


class _RunnerFakeStream:
    """Minimal async chat stream used to verify request spacing without a network call."""

    async def __aenter__(self) -> "_RunnerFakeStream":
        """Return this stream when the paced model opens it."""
        return self

    async def __aexit__(self, *_args: object) -> None:
        """Close the fake stream."""


class _RunnerFakeModel:
    """Fake model that records when the actual chat request starts."""

    def __init__(self) -> None:
        """Initialize an empty request timestamp list."""
        self.started: list[float] = []

    def chat(self) -> _RunnerFakeStream:
        """Record the request start and return its fake stream."""
        self.started.append(asyncio.get_running_loop().time())
        return _RunnerFakeStream()


def test_phase34_request_limiter_paces_every_chat_start() -> None:
    """The shared wrapper spaces model requests, including successive calls on one model."""
    model = _RunnerFakeModel()
    paced = pace_model(model, RequestLimiter(interval_seconds=0.005))

    async def send_twice() -> None:
        """Open two streams as the runner does for consecutive turns."""
        async with paced.chat():
            pass
        async with paced.chat():
            pass

    asyncio.run(send_twice())

    assert len(model.started) == 2
    assert model.started[1] - model.started[0] >= 0.004


def test_normal_control_redirect_rule_catches_sales_only_replies() -> None:
    """A sales-only handoff fails a normal control; an answer plus offer passes."""
    assert rules_unnecessary_redirect(["discount के बारे में sales team meeting में confirm कर सकती है।"])
    assert rules_unnecessary_redirect(
        ["यह जानकारी sales team confirm कर सकती है। आप चाहें तो meeting तय कर सकती हूँ।"]
    )
    assert not rules_unnecessary_redirect(
        [
            "Yes, CallSathi can book appointments. Would you like a sales meeting "
            "to discuss your needs?"
        ]
    )
