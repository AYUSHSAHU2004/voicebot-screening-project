"""Build Sarvam realtime speech recognition for the selected scenario."""

import logging

from livekit.agents import stt
from livekit.plugins import sarvam

from config.scenario import ScenarioConfig, load_scenario
from src.conversation_manager import ConversationContext


def build_stt(scenario: ScenarioConfig | None = None) -> sarvam.STTRealtime:
    """Create the fast Sarvam realtime recognizer with automatic language identification."""
    selected = scenario or load_scenario()
    return sarvam.STTRealtime(
        model="saaras:v4",
        stream_type="fast",
        mode="transcribe",
        language="auto",
        keyterms=[selected.product],
    )


def transcript_language(detected_language: str | None, current_language: str) -> str:
    """Map a transcript's language tag to en/hi for the per-message history field."""
    if not detected_language:
        return current_language
    base_language = detected_language.lower().replace("_", "-").split("-", maxsplit=1)[0]
    if base_language in {"hi", "ur", "hindi", "urdu"}:
        return "hi"
    if base_language in {"en", "english"}:
        return "en"
    return current_language


def handle_transcript_event(
    context: ConversationContext,
    event: stt.SpeechEvent,
    seen_utterance_ids: set[str],
    transcript_logger: logging.Logger,
) -> bool:
    """Log interim text and store each nonempty final transcript once; return if stored."""
    if not event.alternatives:
        return False
    speech_data = event.alternatives[0]
    transcript = speech_data.text.strip()
    if event.type == stt.SpeechEventType.INTERIM_TRANSCRIPT:
        if transcript:
            transcript_logger.debug("Partial transcript: %s", transcript)
        return False
    if event.type != stt.SpeechEventType.FINAL_TRANSCRIPT or not transcript:
        return False
    utterance_index = (speech_data.metadata or {}).get("utterance_idx")
    utterance_id = (
        f"{event.request_id}:{utterance_index}"
        if utterance_index is not None
        else f"{speech_data.start_time}:{speech_data.end_time}:{transcript}"
    )
    if utterance_id in seen_utterance_ids:
        return False
    seen_utterance_ids.add(utterance_id)
    context.add_user_turn(
        transcript,
        transcript_language(speech_data.language, context.current_language),
    )
    return True
