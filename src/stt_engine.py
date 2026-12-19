"""Build Sarvam realtime speech recognition for the selected scenario."""

import logging
import re
import unicodedata
from typing import Any

from livekit import rtc
from livekit.agents import stt
from livekit.plugins import sarvam

from config.scenario import LocalizedPhrases, ScenarioConfig, load_scenario
from src.conversation_manager import ConversationContext

_REPEATED_CHARACTER = re.compile(r"(.)\1{2,}")


def _speech_tokens(text: str) -> list[str]:
    """Split text into case-folded words of letters, marks and digits; drop punctuation.

    Runs of three or more of the same character shrink to two, so "hmmmm" matches "hmm".
    """
    normalized = unicodedata.normalize("NFKC", text).casefold()
    kept = "".join(
        character if unicodedata.category(character)[0] in {"L", "M", "N"} else " "
        for character in normalized
    )
    return [_REPEATED_CHARACTER.sub(r"\1\1", token) for token in kept.split()]


def is_unclear_transcript(text: str, filler_words: LocalizedPhrases) -> bool:
    """Return whether a caller turn holds nothing understandable.

    Unclear means: no words at all (only punctuation or spaces), a single letter, or only
    filler words from the scenario YAML. A single digit is a real answer ("5" staff), and
    short words such as "ok", "haan", "yes", "no" and "nahi" are real answers too.
    """
    tokens = _speech_tokens(text)
    if not tokens:
        return True
    joined = "".join(tokens)
    if len(joined) == 1 and not joined.isdecimal():
        return True
    fillers = {
        token
        for phrase in (*filler_words.en, *filler_words.hi, *filler_words.roman_hi)
        for token in _speech_tokens(phrase)
    }
    return all(token in fillers for token in tokens)


def build_stt(
    scenario: ScenarioConfig | None = None,
    *,
    http_session: Any | None = None,
    api_key: str | None = None,
) -> sarvam.STTRealtime:
    """Create the fast Sarvam realtime recognizer with automatic language identification.

    http_session, when given, is what the plugin opens its WebSockets with (a PacedSession).
    api_key, when given, is passed directly to Sarvam without changing process environment.
    """
    selected = scenario or load_scenario()
    client_options = {}
    if http_session is not None:
        client_options["http_session"] = http_session
    if api_key is not None:
        client_options["api_key"] = api_key
    return sarvam.STTRealtime(
        model="saaras:v4",
        stream_type="fast",
        mode="transcribe",
        language="auto",
        keyterms=[selected.product],
        vad_sot_threshold=selected.noise_handling.vad_sot_threshold,
        vad_min_speech_ms=selected.noise_handling.vad_min_speech_ms,
        vad_min_silence_ms=selected.noise_handling.vad_min_silence_ms,
        **client_options,
    )


def build_noise_filter(
    scenario: ScenarioConfig, logger: logging.Logger | None = None
) -> rtc.FrameProcessor[rtc.AudioFrame] | None:
    """Return Krisp voice isolation for the caller's audio, or None to run without it.

    None when noise_handling.noise_filter is false, or when Krisp cannot load: that is logged
    as a warning and the call goes on unfiltered. Krisp is imported here, not at module load,
    so a broken install cannot stop the agent from starting.
    """
    log = logger or logging.getLogger("callsathi.noise")
    settings = scenario.noise_handling
    if not settings.noise_filter:
        log.info("noise_filter disabled in the scenario config")
        return None
    try:
        from livekit.plugins import krisp

        return krisp.voice_isolation(noise_suppression_level=settings.noise_suppression_level)
    except Exception as exc:
        log.warning(
            "noise_filter_unavailable error=%s; continuing without noise filtering",
            type(exc).__name__,
        )
        return None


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
