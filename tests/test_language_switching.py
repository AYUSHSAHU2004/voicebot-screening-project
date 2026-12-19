"""Tests for per-utterance language decisions and their call integration."""

import asyncio
import logging
from types import SimpleNamespace

import pytest
from livekit.agents import APIConnectOptions, ModelSettings, stt

from config.scenario import load_scenario
from config.settings import load_settings
from src import llm_processor
from src.conversation_manager import ConversationContext
from src.language_detector import LanguageDecision, decide_language
from src.llm_processor import PresaleAgent, build_llm
from tests.helpers import run_turn


# Consolidated from tests/test_language_switching.py
@pytest.mark.parametrize(
    ("text", "current", "target"),
    [
        ("Hindi please", "en", "hi"),
        ("Please speak Hindi", "en", "hi"),
        ("Speak in Hindi", "en", "hi"),
        ("Hindi mein baat kijiye", "en", "hi"),
        ("Hindi me boliye", "en", "hi"),
        ("हिंदी में बात कीजिए", "en", "hi"),
        ("कृपया हिंदी में बात करें", "en", "hi"),
        ("English please", "hi", "en"),
        ("Please speak English", "hi", "en"),
        ("English mein baat kijiye", "hi", "en"),
        ("अंग्रेज़ी में बात कीजिए", "hi", "en"),
        ("हिंदी में बात कीजिए", "hi", None),
    ],
)
def test_explicit_language_requests_switch_immediately(
    text: str, current: str, target: str | None
) -> None:
    """Explicit requests work in English, Roman Hindi and Devanagari regardless of STT."""
    decision = decide_language(text, "en-IN", 0.1, current)
    if target is None:
        assert decision == LanguageDecision("stay", None, "explicit_request_already_current")
    else:
        assert decision == LanguageDecision("switch", target, "explicit_language_request")


def test_hindi_product_question_is_not_a_language_request() -> None:
    """A question about Hindi support stays in the detected language."""
    decision = decide_language("Do you support Hindi?", "en-IN", 0.98, "en")
    assert decision == LanguageDecision("stay", None, "confident_language_matches_current")


@pytest.mark.parametrize(
    ("text", "detected", "confidence", "current", "expected"),
    [
        ("Could you schedule a demo for tomorrow?", "en-IN", 0.99, "hi", "en"),
        ("क्या आप demo तय कर सकती हैं?", "hi-IN", 0.92, "en", "hi"),
        ("नमस्ते, मैं आपकी मदद कर सकती हूँ।", "ur-IN", 0.91, "en", "hi"),
        ("Can you help our team?", "en-IN", 0.8, "hi", "en"),
        ("Can you help our team?", "en-IN", 0.99, "en", None),
    ],
)
def test_confident_full_sentences_use_the_detected_language(
    text: str, detected: str, confidence: float, current: str, expected: str | None
) -> None:
    """Full sentences at or above the configured threshold switch or stay as appropriate."""
    decision = decide_language(text, detected, confidence, current)
    if expected is None:
        assert decision.action == "stay"
    else:
        assert decision.action == "switch"
        assert decision.target_language == expected


@pytest.mark.parametrize(
    ("text", "detected"),
    [("ok", "hi-IN"), ("haan", "en-IN"), ("Google Calendar", "hi-IN")],
)
def test_short_or_shared_words_stay(text: str, detected: str) -> None:
    """Acknowledgements and a shared product phrase never trigger a language change."""
    decision = decide_language(text, detected, 0.99, "en")
    assert decision == LanguageDecision("stay", None, "short_or_shared_phrase")


@pytest.mark.parametrize(
    ("text", "current", "action", "target"),
    [
        ("मेरे clinic में appointments चाहिए", "en", "switch", "hi"),
        ("Need a demo, क्योंकि calls बहुत हैं", "en", "switch", "hi"),
        ("Mujhe appointment book karni hai", "en", "switch", "hi"),
        ("Hamari team ko demo ke liye details chahiye", "hi", "stay", "hi"),
    ],
)
def test_mixed_sentences_are_assigned_to_hindi(
    text: str, current: str, action: str, target: str
) -> None:
    """Hindi-English mixed sentences choose Hindi even when STT is confident in English."""
    decision = decide_language(text, "en-IN", 0.99, current)
    assert decision.action == action
    assert decision.target_language == target
    assert decision.reason == "mixed_sentence_reply_in_hindi"


@pytest.mark.parametrize("detected", ["en-IN", "hi-IN", "ur-IN"])
def test_full_sentence_with_low_confidence_asks(detected: str) -> None:
    """A full sentence below the confidence threshold asks the caller to choose."""
    decision = decide_language("Please help me with this call", detected, 0.79, "en")
    assert decision == LanguageDecision("ask", None, "full_sentence_low_confidence")


@pytest.mark.parametrize(
    ("text", "detected", "current", "action", "target"),
    [
        ("क्या आप demo तय कर सकती हैं?", "en-IN", "en", "switch", "hi"),
        ("Mujhe appointment book karni hai", "en-IN", "en", "switch", "hi"),
        ("Could you schedule a demo tomorrow?", "hi-IN", "hi", "switch", "en"),
        ("nice one there", "hi-IN", "hi", "stay", None),
    ],
)
def test_missing_confidence_uses_only_clear_text_evidence(
    text: str, detected: str, current: str, action: str, target: str | None
) -> None:
    """Missing confidence allows clear script or word evidence but otherwise stays."""
    decision = decide_language(text, detected, None, current)
    assert decision.action == action
    assert decision.target_language == target


def test_unsupported_language_is_reported_on_its_second_consecutive_sentence() -> None:
    """Two consecutive confident unsupported detections produce an ask decision."""
    text = "Hola buenos días, necesito ayuda por favor"
    first = decide_language(text, "es-ES", 0.95, "en")
    second = decide_language(text, "es-ES", 0.95, "en", unsupported_language_streak=1)
    assert first == LanguageDecision("stay", None, "unsupported_language_first_occurrence")
    assert second == LanguageDecision("ask", None, "unsupported_language_repeated")


def test_unsupported_detection_with_low_confidence_does_not_count() -> None:
    """A full low-confidence sentence asks before the repeated unsupported-language warning."""
    decision = decide_language("Hola buenos días, necesito ayuda", "es-ES", 0.5, "en")
    assert decision == LanguageDecision("ask", None, "full_sentence_low_confidence")


def test_custom_word_count_controls_full_sentence_checks() -> None:
    """Scenario-provided minimum word count is honored by the pure detector."""
    decision = decide_language("Need demo now", "hi-IN", 0.99, "hi", minimum_word_count=4)
    assert decision == LanguageDecision("stay", None, "short_or_shared_phrase")


def test_agent_logs_decision_and_does_not_apply_it(caplog: pytest.LogCaptureFixture) -> None:
    """The LiveKit agent logs the target while leaving the active call language unchanged."""
    context = ConversationContext(conversation_id="language-log-call", current_language="en")
    logger = logging.getLogger("test.language_decision")
    agent = PresaleAgent(
        context,
        load_scenario("presale"),
        llm_model=object(),
        transcript_logger=logger,
    )
    with caplog.at_level(logging.INFO, logger=logger.name):
        decision = agent.evaluate_language("हिंदी में बात कीजिए", "en-IN", 0.1)
    assert decision.target_language == "hi"
    assert context.current_language == "en"
    assert "language_decision action=switch target=hi" in caplog.text


def test_stt_node_reads_language_confidence_from_final_metadata(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The first Hindi final uses metadata and queues the preference prompt before forwarding."""
    event = stt.SpeechEvent(
        type=stt.SpeechEventType.FINAL_TRANSCRIPT,
        request_id="metadata-test",
        alternatives=[
            stt.SpeechData(
                language="hi-IN",
                text="नमस्ते, मैं आपकी मदद कर सकती हूँ।",
                metadata={"utterance_idx": 1, "language_confidence": 0.93},
            )
        ],
    )

    async def fake_stt_node(agent: object, audio: object, settings: ModelSettings):
        """Yield one prepared final event instead of opening a realtime stream."""
        del agent, audio, settings
        yield event

    monkeypatch.setattr(llm_processor.Agent.default, "stt_node", staticmethod(fake_stt_node))
    context = ConversationContext(conversation_id="metadata-call", current_language="en")
    logger = logging.getLogger("test.stt_metadata")
    tts_updates: list[dict[str, str]] = []

    class FakeTTS:
        """Capture both TTS settings from an atomic language update."""

        def update_options(self, *, target_language_code: str, speaker: str, pace: float) -> None:
            """Record the language code and its matching voice."""
            self.pace = pace  # apply_language must pass the language's pace too
            tts_updates.append({"target_language_code": target_language_code, "speaker": speaker})

    agent = PresaleAgent(
        context,
        load_scenario("presale"),
        llm_model=object(),
        transcript_logger=logger,
    )
    activity = SimpleNamespace(session=SimpleNamespace(tts=FakeTTS()))
    monkeypatch.setattr(agent, "_get_activity_or_raise", lambda: activity)

    async def collect_events() -> list[stt.SpeechEvent]:
        """Consume the overridden STT hook and return its forwarded events."""
        forwarded: list[stt.SpeechEvent] = []
        languages_at_yield: list[str] = []
        async for item in agent.stt_node([], ModelSettings()):
            forwarded.append(item)
            languages_at_yield.append(context.current_language)
        assert languages_at_yield == ["en"]
        return forwarded

    with caplog.at_level(logging.INFO, logger=logger.name):
        forwarded = asyncio.run(collect_events())
    assert forwarded == [event]
    assert context.turn_count == 1
    assert "confidence=0.93" in caplog.text
    assert "action=switch target=hi" in caplog.text
    assert context.current_language == "en"
    assert context.conversation_history[0]["language"] == "hi"
    assert context.language_history == []
    assert tts_updates == []
    assert (
        context.runtime_state().pending_language_prompt
        == load_scenario("presale").languages["en"].language_preference_question
    )


def test_agent_resets_unsupported_streak_after_a_supported_turn() -> None:
    """Per-call unsupported counts reset when the next sentence uses a supported language."""
    context = ConversationContext(conversation_id="unsupported-call")
    agent = PresaleAgent(context, load_scenario("presale"), llm_model=object())
    first = agent.evaluate_language("Hola buenos días necesito ayuda", "es-ES", 0.95)
    supported = agent.evaluate_language("Can you help me today?", "en-IN", 0.95)
    again = agent.evaluate_language("Hola buenos días necesito ayuda", "es-ES", 0.95)
    assert first.reason == "unsupported_language_first_occurrence"
    assert supported.reason == "confident_language_matches_current"
    assert again.reason == "unsupported_language_first_occurrence"
    assert context.export_json().count("unsupported_language_streak") == 0


def test_run_turn_calls_the_language_hook_before_session_run() -> None:
    """The shared helper invokes the same language method used by stt_node before run()."""
    calls: list[tuple[object, ...]] = []

    class FakeAgent:
        """Capture the transcript hook input for one simulated turn."""

        def __init__(self) -> None:
            """Give the helper the same per-call context as a real agent."""
            self.conversation_context = ConversationContext(conversation_id="run-turn-helper")

        def process_language_turn(self, text: str, language: str, confidence: float | None) -> None:
            """Record the language decision request."""
            calls.append(("language", text, language, confidence))

        async def handle_user_text(self, text: str, *, session: object | None = None) -> None:
            """Record the scope gate before the text session handles the turn."""
            del session
            calls.append(("scope", text))

    class FakeSession:
        """Capture a submitted LiveKit session run."""

        async def run(self, *, user_input: str) -> str:
            """Record text input after the agent language hook."""
            calls.append(("run", user_input))
            return "completed"

    fake_agent = FakeAgent()
    result = asyncio.run(run_turn(FakeSession(), fake_agent, "hello there friend", "en", 0.9))
    assert result == "completed"
    assert calls == [
        ("language", "hello there friend", "en", 0.9),
        ("scope", "hello there friend"),
        ("run", "hello there friend"),
    ]
    assert fake_agent.conversation_context.turn_count == 1


# Consolidated from tests/test_language_preference.py
class FakeLLMStream:
    """Async context manager that yields one configured reply."""

    def __init__(self, reply: str) -> None:
        """Save the text returned by the fake model."""
        self.reply = reply

    async def __aenter__(self) -> "FakeLLMStream":
        """Return this fake stream when opened."""
        return self

    async def __aexit__(self, *args: object) -> None:
        """Close the fake response stream."""

    def __aiter__(self):
        """Yield the configured response once."""

        async def chunks():
            """Yield one response string."""
            yield self.reply

        return chunks()


class PreferenceLLM:
    """Fake model that captures prompts and answers the saved caller question."""

    def __init__(self) -> None:
        """Initialize captured request history."""
        self.requests: list[list[tuple[str, str]]] = []

    def chat(self, *, chat_ctx, **kwargs: object) -> FakeLLMStream:
        """Capture request messages and return a language-appropriate response."""
        del kwargs
        messages = [(message.role, message.raw_text_content) for message in chat_ctx.messages()]
        self.requests.append(messages)
        system_text = " ".join(content for role, content in messages if role == "system")
        if "Reply only in Hindi" in system_text:
            reply = "हाँ, CallSathi appointment reminders में मदद कर सकती है।"
        else:
            reply = "Yes, CallSathi can help with appointment reminders."
        return FakeLLMStream(reply)


class FakeTTS:
    """Capture the active language and speaker selected by the agent."""

    def __init__(self) -> None:
        """Start with the English CallSathi voice."""
        self.options = {"target_language_code": "en-IN", "speaker": "simran_en_customer"}
        self.updates: list[dict[str, str]] = []

    def update_options(self, *, target_language_code: str, speaker: str, pace: float) -> None:
        """Update the language and speaker in the same call."""
        self.pace = pace  # apply_language must pass the language's pace too
        update = {"target_language_code": target_language_code, "speaker": speaker}
        self.options = update
        self.updates.append(update)


class FakeTextSession:
    """Text session that runs the agent's actual LLM node without audio or network."""

    def __init__(self, agent: PresaleAgent, context: ConversationContext) -> None:
        """Connect the fake text session to the agent and per-call history."""
        self.agent = agent
        self.context = context
        self.chat_ctx = agent.chat_ctx.copy()
        self.replies: list[str] = []

    async def run(self, *, user_input: str) -> str:
        """Submit one text turn, collect the agent reply, and save both sides."""
        self.chat_ctx.add_message(role="user", content=user_input)
        chunks = [
            chunk
            async for chunk in self.agent.llm_node(
                self.chat_ctx,
                [],
                ModelSettings(),
            )
        ]
        reply = "".join(str(chunk) for chunk in chunks)
        self.context.add_assistant_turn(reply, self.context.current_language)
        self.chat_ctx.add_message(role="assistant", content=reply)
        self.replies.append(reply)
        return reply


def make_text_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[PresaleAgent, ConversationContext, PreferenceLLM, FakeTTS]:
    """Build an offline text agent with a fake TTS handle for language changes."""
    context = ConversationContext(conversation_id="preference-call", current_language="en")
    fake_llm = PreferenceLLM()
    fake_tts = FakeTTS()
    agent = PresaleAgent(context, load_scenario("presale"), fake_llm)
    activity = SimpleNamespace(
        session=SimpleNamespace(
            tts=fake_tts,
            conn_options=SimpleNamespace(llm_conn_options=APIConnectOptions()),
        )
    )
    monkeypatch.setattr(agent, "_get_activity_or_raise", lambda: activity)
    return agent, context, fake_llm, fake_tts


def test_first_hindi_question_asks_once_then_answers_after_preference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The text scenario asks once, switches after the answer, then answers the held question."""
    agent, context, fake_llm, fake_tts = make_text_agent(monkeypatch)
    session = FakeTextSession(agent, context)
    question = "क्या CallSathi appointment reminders में मदद कर सकती है?"
    english_prompt = agent.scenario.languages["en"].language_preference_question

    first_reply = asyncio.run(run_turn(session, agent, question, "hi-IN", 0.96))

    assert first_reply == english_prompt
    assert context.current_language == "en"
    assert context.runtime_state().awaiting_language_preference
    assert context.runtime_state().language_preference_asked
    assert context.conversation_history[0]["language"] == "hi"

    answer_reply = asyncio.run(run_turn(session, agent, "Hindi", "en-IN", 0.95))
    assert answer_reply == "हाँ, CallSathi appointment reminders में मदद कर सकती है।"
    assert context.current_language == "hi"
    assert fake_tts.options == {
        "target_language_code": "hi-IN",
        "speaker": "simran_hi_conversation",
    }
    assert fake_tts.updates == [fake_tts.options]
    follow_up_instruction = next(
        content for role, content in fake_llm.requests[0] if role == "system"
    )
    assert question in follow_up_instruction

    asyncio.run(run_turn(session, agent, "आज हमारी team व्यस्त है।", "hi-IN", 0.97))
    assert session.replies.count(english_prompt) == 1
    assert context.runtime_state().awaiting_language_preference is False
    assert [(turn["role"], turn["language"]) for turn in context.conversation_history] == [
        ("user", "hi"),
        ("assistant", "en"),
        ("user", "en"),
        ("assistant", "hi"),
        ("user", "hi"),
        ("assistant", "hi"),
    ]


def test_unclear_preference_answer_falls_back_without_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unclear answer continues in English and does not repeat the YAML question."""
    agent, context, _fake_llm, _fake_tts = make_text_agent(monkeypatch)
    session = FakeTextSession(agent, context)
    question = "क्या CallSathi appointment reminders में मदद कर सकती है?"
    english_prompt = agent.scenario.languages["en"].language_preference_question

    first_reply = asyncio.run(run_turn(session, agent, question, "hi-IN", 0.96))
    second_reply = asyncio.run(run_turn(session, agent, "maybe later", "en-IN", 0.94))

    assert first_reply == english_prompt
    assert second_reply != english_prompt
    assert session.replies.count(english_prompt) == 1
    assert context.current_language == "en"
    assert context.runtime_state().awaiting_language_preference is False
    assert context.runtime_state().pending_response_instruction is None


@pytest.mark.parametrize("current", ["en", "hi"])
def test_uncertain_detection_speaks_the_current_language_yaml_line(
    monkeypatch: pytest.MonkeyPatch, current: str
) -> None:
    """An ask decision streams the exact preference line configured for the active language."""
    agent, context, _fake_llm, _fake_tts = make_text_agent(monkeypatch)
    if current == "hi":
        agent.apply_language("hi")
    session = FakeTextSession(agent, context)

    reply = asyncio.run(run_turn(session, agent, "Could you help our clinic?", "en-IN", 0.2))

    assert reply == agent.scenario.languages[current].language_preference_question


@pytest.mark.parametrize(
    ("current", "answer", "expected"),
    [
        ("hi", "English", "en"),
        ("en", "Hindi", "hi"),
        ("en", "हिंदी", "hi"),
        ("hi", "अंग्रेज़ी", "en"),
        ("hi", "koi bhi", "hi"),
        ("en", "whichever", "en"),
        ("hi", "maybe", "hi"),
    ],
)
def test_preference_answers_are_accepted_in_either_language(
    monkeypatch: pytest.MonkeyPatch, current: str, answer: str, expected: str
) -> None:
    """English, Hindi, either-language and unclear answers settle without a prompt loop."""
    agent, context, _fake_llm, fake_tts = make_text_agent(monkeypatch)
    if current == "hi":
        agent.apply_language("hi")
    runtime = context.runtime_state()
    runtime.awaiting_language_preference = True
    runtime.language_preference_asked = True

    agent.process_language_turn(answer, "en-IN", 0.99)

    assert context.current_language == expected
    assert runtime.awaiting_language_preference is False
    assert runtime.pending_language_prompt is None
    if expected != current:
        expected_settings = agent.scenario.languages[expected]
        assert fake_tts.options == {
            "target_language_code": expected_settings.code,
            "speaker": expected_settings.voice,
        }


# Consolidated from tests/test_live_language_memory.py
def _visible_text(chunk: object) -> str:
    """Extract caller-visible text from a LiveKit string or chat chunk."""
    if isinstance(chunk, str):
        return chunk
    delta = getattr(chunk, "delta", None)
    content = getattr(delta, "content", None)
    return content if isinstance(content, str) else ""


@pytest.mark.live
def test_five_english_facts_are_recalled_in_hindi(monkeypatch: pytest.MonkeyPatch) -> None:
    """State five facts in English, switch the reply language, and recall each in Hindi."""
    settings = load_settings()
    monkeypatch.setenv("SARVAM_API_KEY", settings.sarvam_api_key.get_secret_value())
    scenario = load_scenario("presale")
    context = ConversationContext(
        conversation_id="live-cross-language-memory", current_language="en"
    )
    facts = (
        "The internal project name is Blue Lotus.",
        "The clinic receives exactly 500 customer calls per day.",
        "The demo is scheduled for Tuesday.",
        "The follow-up contact is Asha.",
        "The clinic is located in Jaipur.",
    )
    for fact in facts:
        context.add_user_turn(fact, "en")
        context.add_assistant_turn("Understood.", "en")
    context.record_language_switch("hi")

    agent = PresaleAgent(context, scenario, llm_model=build_llm(scenario))
    chat_ctx = agent.chat_ctx.copy()
    chat_ctx.add_message(
        role="system",
        content="Preserve the exact names, number, and weekday from the caller's earlier facts.",
        created_at=0,
    )
    activity = SimpleNamespace(
        session=SimpleNamespace(conn_options=SimpleNamespace(llm_conn_options=APIConnectOptions()))
    )
    monkeypatch.setattr(agent, "_get_activity_or_raise", lambda: activity)
    questions = (
        ("हमारे project का नाम क्या है?", "Blue Lotus"),
        ("क्लिनिक में रोज़ कितनी customer calls आती हैं?", "500"),
        ("demo किस दिन तय है?", "Tuesday"),
        ("follow-up contact का नाम क्या है?", "Asha"),
        ("क्लिनिक किस शहर में है?", "Jaipur"),
    )

    async def ask_all_five() -> list[str]:
        """Ask each Hindi question through the live model and preserve one shared history."""
        replies: list[str] = []
        for question, _expected in questions:
            context.add_user_turn(question, "hi")
            chat_ctx.add_message(role="user", content=question)
            chunks = [chunk async for chunk in agent.llm_node(chat_ctx, [], ModelSettings())]
            reply = "".join(_visible_text(chunk) for chunk in chunks)
            replies.append(reply)
            context.add_assistant_turn(reply, "hi")
            chat_ctx.add_message(role="assistant", content=reply)
        return replies

    replies = asyncio.run(ask_all_five())
    assert len(replies) == len(questions)
    for reply, (_question, expected) in zip(replies, questions, strict=True):
        assert expected.casefold() in reply.casefold()
