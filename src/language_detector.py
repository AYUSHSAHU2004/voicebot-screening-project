"""Pure per-utterance language decisions for English and Hindi conversations."""

import re
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class LanguageDecision:
    """Describe whether the call should stay, switch languages, or ask the caller."""

    action: Literal["stay", "switch", "ask"]
    target_language: Literal["en", "hi"] | None
    reason: str


def decide_language(
    text: str,
    detected_language: str | None,
    confidence: float | None,
    current_language: str,
    *,
    confidence_threshold: float = 0.8,
    minimum_word_count: int = 3,
    unsupported_language_streak: int = 0,
) -> LanguageDecision:
    """Return a language decision from one transcript and its optional STT confidence."""
    if current_language not in {"en", "hi"}:
        raise ValueError("current_language must be 'en' or 'hi'")

    normalized_text = text.strip().lower()
    if not normalized_text:
        return LanguageDecision("stay", None, "empty_utterance")

    requested_language = _explicit_request(normalized_text)
    if requested_language is not None:
        if requested_language == current_language:
            return LanguageDecision("stay", None, "explicit_request_already_current")
        return LanguageDecision("switch", requested_language, "explicit_language_request")

    words = re.findall(r"[a-z]+|[\u0900-\u097f]+", normalized_text)
    confidence_value = _valid_confidence(confidence)
    detected = _normalize_language(detected_language)
    mixed_sentence = _is_mixed_hindi_english(normalized_text)
    full_sentence = len(words) >= minimum_word_count

    if (
        full_sentence
        and not mixed_sentence
        and confidence_value is not None
        and confidence_value >= confidence_threshold
        and detected in {"en", "hi"}
        and detected != current_language
    ):
        return LanguageDecision("switch", detected, "confident_full_sentence_other_language")

    if len(words) < minimum_word_count or _is_shared_phrase(normalized_text):
        return LanguageDecision("stay", None, "short_or_shared_phrase")

    if mixed_sentence:
        if current_language == "hi":
            return LanguageDecision("stay", "hi", "mixed_sentence_reply_in_hindi")
        return LanguageDecision("switch", "hi", "mixed_sentence_reply_in_hindi")

    if confidence_value is not None and confidence_value < confidence_threshold:
        return LanguageDecision("ask", None, "full_sentence_low_confidence")

    if detected == "unsupported":
        confident_detection = (
            confidence_value is not None and confidence_value >= confidence_threshold
        )
        if confident_detection:
            if unsupported_language_streak >= 1:
                return LanguageDecision("ask", None, "unsupported_language_repeated")
            return LanguageDecision("stay", None, "unsupported_language_first_occurrence")
        return LanguageDecision("stay", None, "unsupported_language_low_confidence")

    if confidence_value is None:
        text_language = _clear_text_language(normalized_text)
        if text_language is None:
            return LanguageDecision("stay", None, "missing_confidence_unclear_language")
        if text_language == current_language:
            return LanguageDecision("stay", None, "missing_confidence_text_matches_current")
        return LanguageDecision("switch", text_language, "missing_confidence_clear_text_language")

    if detected is None:
        return LanguageDecision("ask", None, "full_sentence_language_unavailable")
    if detected == current_language:
        return LanguageDecision("stay", None, "confident_language_matches_current")
    return LanguageDecision("stay", None, "no_language_change_needed")


def _explicit_request(text: str) -> Literal["en", "hi"] | None:
    """Return the requested language only for clear, imperative language requests."""
    english_patterns = (
        r"\b(?:english please|please speak (?:in )?english|please talk (?:in )?english)\b",
        r"\b(?:speak|talk|reply|respond) (?:to me )?(?:in )?english(?: please)?\b",
        r"\b(?:switch|change) (?:to )?english\b",
        r"\benglish (?:mein|me) (?:baat|bol)(?: kijiye| kariye|iye|en)?\b",
        r"(?:अंग्रेज़ी|अंग्रेजी|इंग्लिश)(?: भाषा)? में (?:बात|बोल|जवाब)(?: कीजिए| कीजिये| करें| बोलिए| दीजिए| दें)",
    )
    hindi_patterns = (
        r"\b(?:hindi please|please speak (?:in )?hindi|please talk (?:in )?hindi)\b",
        r"\b(?:speak|talk|reply|respond) (?:to me )?(?:in )?hindi(?: please)?\b",
        r"\b(?:switch|change) (?:to )?hindi\b",
        r"\bhindi (?:mein|me) (?:baat|bol)(?: kijiye| kariye|iye|en)?\b",
        r"हिंदी में (?:बात कीजिए|बात कीजिये|बात करें|बोलिए|बोलिये|जवाब दीजिए|जवाब दीजिये|बोलें)",
        r"कृपया हिंदी में (?:बात करें|बोलें|जवाब दें)",
    )
    if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in english_patterns):
        return "en"
    if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in hindi_patterns):
        return "hi"
    return None


def _is_shared_phrase(text: str) -> bool:
    """Identify short acknowledgements and the named shared business phrase."""
    compact = re.sub(r"[^a-z\u0900-\u097f ]", "", text).strip()
    return compact in {"ok", "okay", "haan", "han", "हाँ", "हां", "google calendar"}


def _is_mixed_hindi_english(text: str) -> bool:
    """Recognize Hindi-English code switching without treating topic questions as requests."""
    has_devanagari = bool(re.search(r"[\u0900-\u097f]", text))
    has_latin = bool(re.search(r"[a-z]", text))
    if has_devanagari and has_latin:
        return True

    words = set(re.findall(r"[a-z]+", text))
    hindi_markers = {
        "aap",
        "ap",
        "baat",
        "chahiye",
        "hai",
        "hain",
        "ka",
        "ki",
        "ke",
        "kijiye",
        "kar",
        "karna",
        "karni",
        "karein",
        "kariye",
        "mein",
        "mera",
        "meri",
        "mujhe",
        "nahi",
        "nahin",
        "par",
        "sakti",
        "sakate",
        "theek",
        "yeh",
        "kya",
        "aur",
        "hum",
        "hamare",
        "aaj",
        "roz",
        "liye",
    }
    english_markers = {
        "appointment",
        "appointments",
        "business",
        "calendar",
        "call",
        "calls",
        "customer",
        "customers",
        "clinic",
        "demo",
        "integration",
        "meeting",
        "project",
        "reminder",
        "reminders",
        "schedule",
        "team",
        "google",
        "callSathi".lower(),
    }
    return bool(words & hindi_markers) and bool(words & english_markers)


def _valid_confidence(confidence: float | None) -> float | None:
    """Accept only finite confidence scores in the inclusive zero-to-one range."""
    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not 0 <= confidence <= 1
    ):
        return None
    return float(confidence)


def _normalize_language(language: str | None) -> Literal["en", "hi"] | str | None:
    """Map BCP-47 tags and Urdu to the supported conversation language set."""
    if not language:
        return None
    base = language.lower().replace("_", "-").split("-", maxsplit=1)[0]
    if base == "ur" or base == "urdu":
        return "hi"
    if base in {"en", "hi"}:
        return base
    return "unsupported"


def _clear_text_language(text: str) -> Literal["en", "hi"] | None:
    """Infer a language only from a clear script or a set of distinguishing words."""
    if re.search(r"[\u0900-\u097f]", text):
        return "hi"
    words = set(re.findall(r"[a-z]+", text))
    hindi_markers = {
        "aap",
        "aapka",
        "aapki",
        "aapke",
        "baat",
        "chahiye",
        "hai",
        "hain",
        "hoon",
        "ka",
        "ki",
        "ke",
        "kijiye",
        "kar",
        "karna",
        "karni",
        "karein",
        "kariye",
        "mein",
        "mera",
        "meri",
        "mujhe",
        "nahi",
        "nahin",
        "sakti",
        "sakte",
        "tha",
        "the",
        "kya",
        "kyon",
        "kyunki",
        "hamara",
        "hamare",
        "hamari",
        "hum",
        "mujh",
    }
    english_markers = {
        "a",
        "an",
        "and",
        "are",
        "can",
        "could",
        "do",
        "does",
        "for",
        "from",
        "have",
        "hello",
        "how",
        "i",
        "in",
        "is",
        "it",
        "need",
        "of",
        "please",
        "the",
        "this",
        "to",
        "we",
        "what",
        "when",
        "where",
        "would",
        "you",
        "your",
        "my",
        "want",
        "with",
        "call",
        "calls",
        "calendar",
        "clinic",
        "customer",
        "customers",
        "demo",
        "meeting",
        "project",
        "team",
        "tomorrow",
        "today",
        "business",
        "appointment",
        "appointments",
    }
    if words & hindi_markers:
        return "hi"
    if words & english_markers:
        return "en"
    return None
