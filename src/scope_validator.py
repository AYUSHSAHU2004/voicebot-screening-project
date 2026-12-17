"""Match caller text against scenario-configured out-of-scope phrases."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from config.scenario import OutOfScopeTopic, ScenarioConfig, load_scenario

MatchKind = Literal["none", "clear", "possible"]

_ROMAN_SPELLINGS = MappingProxyType(
    {
        "nahin": "nahi",
        "nahee": "nahi",
        "nhi": "nahi",
        "kyaa": "kya",
        "koee": "koi",
        "koyi": "koi",
        "hain": "hai",
        "hein": "hai",
        "kyon": "kyun",
        "kyu": "kyun",
        "chahie": "chahiye",
        "chahiye": "chahiye",
        "padegaa": "padega",
    }
)
_COMMON_TOKENS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "could",
        "do",
        "does",
        "for",
        "from",
        "get",
        "give",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "please",
        "tell",
        "that",
        "the",
        "their",
        "them",
        "this",
        "to",
        "us",
        "we",
        "what",
        "when",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "aap",
        "apne",
        "apni",
        "ka",
        "kaise",
        "kar",
        "ke",
        "ki",
        "kya",
        "mein",
        "mere",
        "mujhe",
        "par",
        "sakte",
        "sakti",
        "hai",
        "call",
        "calls",
        "customer",
        "customers",
        "team",
        "product",
        "service",
    }
)


@dataclass(frozen=True)
class InputCheck:
    """Describe whether a caller message matches a configured restricted topic."""

    topic: str | None
    match: MatchKind
    has_allowed_part: bool
    matched_phrase: str | None = None
    restricted_part: str | None = None

    @property
    def is_clear(self) -> bool:
        """Return whether a configured trigger phrase occurs in the message."""
        return self.match == "clear"

    @property
    def is_possible(self) -> bool:
        """Return whether the message shares a distinctive phrase with a trigger."""
        return self.match == "possible"


def normalize_text(text: str) -> str:
    """Fold case, punctuation, spacing, Unicode forms and common Roman Hindi spellings."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    characters = [
        character
        if character.isspace() or unicodedata.category(character)[0] in {"L", "M", "N"}
        else " "
        for character in normalized
    ]
    tokens = "".join(characters).split()
    canonical_tokens = [_ROMAN_SPELLINGS.get(token, token) for token in tokens]
    return " ".join(canonical_tokens)


def check_input(text: str, scenario: ScenarioConfig | None = None) -> InputCheck:
    """Match caller text against the selected scenario's YAML phrases only."""
    selected = scenario or load_scenario()
    normalized = normalize_text(text)
    if not normalized:
        return InputCheck(None, "none", False)

    allowed_spans: list[tuple[int, int]] = []
    for topic in selected.out_of_scope:
        for phrase in _phrases(topic.allowed_phrases):
            allowed_spans.extend(_phrase_spans(normalized, normalize_text(phrase)))

    masked_text = _mask_spans(normalized, allowed_spans)
    allowed_found = bool(allowed_spans)
    clear_hits: list[tuple[int, OutOfScopeTopic, str]] = []
    for topic in selected.out_of_scope:
        for phrase in _topic_triggers(topic):
            normalized_phrase = normalize_text(phrase)
            spans = _phrase_spans(masked_text, normalized_phrase)
            if spans:
                clear_hits.append((len(normalized_phrase), topic, phrase))

    if clear_hits:
        _, matched_topic, matched_phrase = max(clear_hits, key=lambda hit: hit[0])
        mixed = allowed_found or _has_other_sentence(text, selected.out_of_scope)
        return InputCheck(
            matched_topic.topic,
            "clear",
            mixed,
            matched_phrase=matched_phrase,
            restricted_part=matched_phrase,
        )

    possible_hits: list[tuple[int, int, OutOfScopeTopic, str]] = []
    message_tokens = set(masked_text.split()) - _COMMON_TOKENS
    product_tokens = set(normalize_text(selected.product).split())
    message_tokens -= product_tokens
    if message_tokens:
        for topic in selected.out_of_scope:
            for phrase in _topic_triggers(topic):
                phrase_tokens = set(normalize_text(phrase).split()) - _COMMON_TOKENS
                phrase_tokens -= product_tokens
                shared = message_tokens & phrase_tokens
                if len(shared) >= 2 or any(len(token) >= 4 for token in shared):
                    possible_hits.append((len(shared), len(phrase_tokens), topic, phrase))

    if possible_hits:
        _, _, matched_topic, matched_phrase = max(possible_hits, key=lambda hit: (hit[0], hit[1]))
        return InputCheck(
            matched_topic.topic,
            "possible",
            allowed_found or _has_other_sentence(text, selected.out_of_scope),
            matched_phrase=matched_phrase,
            restricted_part=matched_phrase,
        )
    return InputCheck(None, "none", allowed_found)


def _phrases(grouped_phrases: dict[str, list[str]]) -> list[str]:
    """Flatten language-grouped YAML phrases without changing their source text."""
    return [phrase for phrases in grouped_phrases.values() for phrase in phrases]


def _topic_triggers(topic: OutOfScopeTopic) -> list[str]:
    """Return all structured and legacy YAML trigger phrases for one topic."""
    grouped = topic.trigger_phrases_by_language
    phrases = _phrases(grouped) if isinstance(grouped, dict) else list(grouped)
    phrases.extend(topic.legacy_trigger_phrases)
    return list(dict.fromkeys(phrases))


def _phrase_spans(text: str, phrase: str) -> list[tuple[int, int]]:
    """Find whole normalized phrases with word boundaries in normalized text."""
    if not text or not phrase:
        return []
    padded_text = f" {text} "
    padded_phrase = f" {phrase} "
    spans: list[tuple[int, int]] = []
    search_from = 0
    while (position := padded_text.find(padded_phrase, search_from)) >= 0:
        start = position
        end = start + len(phrase)
        spans.append((start, end))
        search_from = position + 1
    return spans


def _mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    """Blank matched phrase regions while preserving offsets for other matches."""
    characters = list(text)
    for start, end in spans:
        for index in range(start, end):
            characters[index] = " "
    return " ".join("".join(characters).split())


def _has_other_sentence(text: str, topics: list[OutOfScopeTopic]) -> bool:
    """Treat a separate non-restricted sentence as an allowed part of a mixed turn."""
    sentences = [normalize_text(part) for part in re.split(r"[.!?;\n]+", text)]
    sentences = [sentence for sentence in sentences if sentence]
    if len(sentences) < 2:
        return False
    restricted_sentences = [
        any(
            _phrase_spans(sentence, normalize_text(phrase))
            for topic in topics
            for phrase in _topic_triggers(topic)
        )
        for sentence in sentences
    ]
    return any(restricted_sentences) and not all(restricted_sentences)
