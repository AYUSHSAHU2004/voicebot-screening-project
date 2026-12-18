"""Tests for per-utterance language decisions and their call integration."""

import asyncio
import logging
from types import SimpleNamespace

import pytest
from livekit.agents import ModelSettings, stt

from config.scenario import load_scenario
from src import llm_processor
from src.conversation_manager import ConversationContext
from src.language_detector import LanguageDecision, decide_language
from src.llm_processor import PresaleAgent
from tests.helpers import run_turn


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
