"""Build Sarvam realtime speech recognition for the selected scenario."""

import logging

from livekit.agents import stt
from livekit.plugins import sarvam

from config.scenario import ScenarioConfig, load_scenario
from src.conversation_manager import ConversationContext


def build_stt(scenario: ScenarioConfig | None = None, language: str = "en") -> sarvam.STTRealtime:
    """Create the fast Sarvam realtime recognizer for the configured language."""
    selected = scenario or load_scenario()
    if language not in selected.languages:
        raise ValueError(f"Scenario {selected.scenario!r} has no {language!r} language")
    return sarvam.STTRealtime(
        model="saaras:v4",
        stream_type="fast",
        mode="transcribe",
        language=selected.languages[language].code,
        keyterms=[selected.product],
    )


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
    context.add_user_turn(transcript, context.current_language)
    return True
