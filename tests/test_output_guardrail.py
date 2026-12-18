"""Offline tests for sentence-level output checks before TTS."""

import asyncio
import logging
from types import SimpleNamespace
from typing import Any

import pytest
from livekit.agents import APIConnectOptions, ModelSettings, llm

from config.scenario import ScenarioConfig, load_scenario
from src.conversation_manager import ConversationContext
from src.llm_processor import PresaleAgent
from src.scope_validator import check_output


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
