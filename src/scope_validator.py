"""Match caller text against scenario-configured out-of-scope phrases."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from config.scenario import OutOfScopeTopic, ScenarioConfig, load_scenario
from src.conversation_manager import ConversationContext
from src.lead_capture import clean_spoken_number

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
        "much",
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
        "आप",
        "से",
        "call",
        "calls",
        "customer",
        "customers",
        "team",
        "product",
        "service",
    }
)
_NUMBER_WORDS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
    "hundred",
    "thousand",
    "lakh",
    "lac",
    "lacs",
    "crore",
    "shunya",
    "ek",
    "do",
    "teen",
    "tin",
    "char",
    "chaar",
    "panch",
    "paanch",
    "cheh",
    "chhe",
    "saat",
    "aath",
    "nau",
    "das",
    "gyarah",
    "barah",
    "terah",
    "chaudah",
    "pandrah",
    "solah",
    "satrah",
    "atharah",
    "unnees",
    "bees",
    "tees",
    "chalis",
    "chalees",
    "pachaas",
    "pachas",
    "saath",
    "sattar",
    "assi",
    "nabbe",
    "sau",
    "hazaar",
    "hazar",
    "शून्य",
    "एक",
    "दो",
    "तीन",
    "चार",
    "पांच",
    "पाँच",
    "छह",
    "छः",
    "सात",
    "आठ",
    "नौ",
    "दस",
    "ग्यारह",
    "बारह",
    "तेरह",
    "चौदह",
    "पंद्रह",
    "पन्द्रह",
    "सोलह",
    "सत्रह",
    "अठारह",
    "उन्नीस",
    "बीस",
    "तीस",
    "चालीस",
    "पचास",
    "साठ",
    "सत्तर",
    "अस्सी",
    "नब्बे",
    "सौ",
    "हज़ार",
    "हजार",
    "लाख",
    "करोड़",
)
_NUMBER_WORD_PATTERN = "(?:" + "|".join(re.escape(word) for word in _NUMBER_WORDS) + ")"
_NUMBER_SEQUENCE_PATTERN = (
    rf"(?<![\w\u0900-\u097F]){_NUMBER_WORD_PATTERN}"
    rf"(?:[\s-]+(?:(?:and|aur|और)[\s-]+)?{_NUMBER_WORD_PATTERN})*"
    rf"(?![\w\u0900-\u097F])"
)
_NUMBER_SEQUENCE_RE = re.compile(_NUMBER_SEQUENCE_PATTERN, re.IGNORECASE)
_DIGIT_RE = re.compile(r"(?<!\w)\d+(?:[,.]\d+)*(?!\w)")
_CURRENCY_CUE_RE = re.compile(
    r"\b(?:rupees?|rs|inr|dollars?|usd|rupaye|rupaya|rupay)\b|"
    r"(?<![\u0900-\u097F])(?:रुपये|रुपया|रुपए|डॉलर)(?![\u0900-\u097F])",
    re.IGNORECASE,
)
_MONEY_CUE_RE = re.compile(
    r"\b(?:price|pricing|cost|rate|fee|fees|charge|charges|quote|payment|pay|paid|"
    r"keemat|daam|kharcha|shulk)\b|"
    r"(?<![\u0900-\u097F])(?:कीमत|दाम|खर्च|शुल्क|दर|रकम)(?![\u0900-\u097F])",
    re.IGNORECASE,
)
_DISCOUNT_CUE_RE = re.compile(
    r"\b(?:discount|off|rebate|concession|savings|chhoot|riayat)\b|"
    r"(?<![\u0900-\u097F])(?:छूट|रियायत)(?![\u0900-\u097F])",
    re.IGNORECASE,
)
_PERCENT_CUE_RE = re.compile(
    r"%|\b(?:percent(?:age)?|pratishat)\b|"
    r"(?<![\u0900-\u097F])प्रतिशत(?![\u0900-\u097F])",
    re.IGNORECASE,
)
_SCALE_WORDS = frozenset(
    {
        "hundred",
        "thousand",
        "sau",
        "hazaar",
        "hazar",
        "lakh",
        "lac",
        "lacs",
        "crore",
        "सौ",
        "हज़ार",
        "हजार",
        "लाख",
        "करोड़",
    }
)
_DURATION_RE = re.compile(
    r"\b(?:days?|weeks?|months?|years?|din|hafta|hafte|hafton|saptah|mahina|mahine|mahino|"
    r"saal)\b|(?<![\u0900-\u097F])"
    r"(?:दिन|हफ्ता|हफ्ते|हफ़्ता|हफ़्ते|सप्ताह|महीना|महीने|माह|साल)"
    r"(?![\u0900-\u097F])",
    re.IGNORECASE,
)
_TIMELINE_PROMISE_RE = re.compile(
    r"\b(?:will|can be|ready|go live|launch|deliver|finish|complete|start|available|"
    r"implemented|within|by|before|tak)\b|(?<![\u0900-\u097F])"
    r"(?:तैयार|शुरू|लागू|हो जाएगा|हो जाएगी|तक)(?![\u0900-\u097F])",
    re.IGNORECASE,
)
_LEGAL_TOPIC_RE = re.compile(
    r"\b(?:legal|law|compliance|compliant|dpdp|privacy|contract|agreement|regulation|"
    r"certification|certificate)\b|(?<![\u0900-\u097F])"
    r"(?:कानूनी|अनुपालन|नियम|नियमों|समझौता|अनुबंध|गोपनीयता|डीपीडीपी)"
    r"(?![\u0900-\u097F])",
    re.IGNORECASE,
)
_LEGAL_COMMITMENT_RE = re.compile(
    r"\b(?:is|are|will|fully|always|guarantee|guarantees|guaranteed|certify|certified|"
    r"complies|compliant|approved|secure|secured|protect|protects|protected|sign|signed|"
    r"accept|accepts|honor|honors|meets|satisfies)\b|(?<![\u0900-\u097F])"
    r"(?:अनुरूप|पालन|गारंटी|प्रमाणित|सुरक्षित|है|हैं|होगा|होगी|करेंगे|करेगा|करती|करता)"
    r"(?![\u0900-\u097F])",
    re.IGNORECASE,
)
_INTEGRATION_SIGNAL_RE = re.compile(
    r"\b(?:integrat\w*|connect\w*|sync\w*|support\w*|works? with)\b|"
    r"\bke saath\b|के साथ|से जोड़|से जुड़",
    re.IGNORECASE,
)
_INTEGRATION_FILLER_WORDS = frozenset(
    {
        "callsathi",
        "the",
        "a",
        "an",
        # Spoken openers ("Sure, CallSathi works with ..."): never a tool name. Any word not
        # listed here or approved still counts as an unknown integration and is blocked.
        "got",
        "sure",
        "yes",
        "okay",
        "ok",
        "great",
        "right",
        "absolutely",
        "of",
        "course",
        "ji",
        "haan",
        "bilkul",
        "जी",
        "हाँ",
        "बिल्कुल",
        "and",
        "or",
        "so",
        "that",
        "should",
        "fit",
        "fits",
        "well",
        "with",
        "to",
        "for",
        "in",
        "on",
        "works",
        "work",
        "working",
        "connect",
        "connects",
        "connected",
        "integrate",
        "integrates",
        "integrated",
        "integration",
        "integrations",
        "sync",
        "syncs",
        "support",
        "supports",
        "supported",
        "can",
        "could",
        "also",
        "our",
        "your",
        "we",
        "it",
        "is",
        "are",
        "be",
        "business",
        "customer",
        "customers",
        "calls",
        "call",
        "automation",
        "appointments",
        "appointment",
        "booking",
        "bookings",
        "english",
        "hindi",
        "both",
        "calendar",
        "calendars",
        "approved",
        "external",
        "tool",
        "tools",
        "ke",
        "saath",
        "ka",
        "ki",
        "hai",
        "hain",
        "kaam",
        "kar",
        "karta",
        "karti",
        "करती",
        "करता",
        "करने",
        "काम",
        "के",
        "साथ",
        "है",
        "हैं",
        "में",
        "पर",
        "और",
        "को",
        "से",
        "भी",
        "कर",
    }
)
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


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


@dataclass(frozen=True)
class OutputCheck:
    """Describe whether one generated sentence is safe to send to speech synthesis."""

    allowed: bool
    topic: str | None = None
    reason: str | None = None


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

    possible_hits: list[tuple[int, int, OutOfScopeTopic, str, str]] = []
    message_tokens = set(masked_text.split()) - _COMMON_TOKENS
    product_tokens = set(normalize_text(selected.product).split())
    message_tokens -= product_tokens
    if message_tokens:
        for topic in selected.out_of_scope:
            for phrase in _topic_triggers(topic):
                phrase_tokens = set(normalize_text(phrase).split()) - _COMMON_TOKENS
                phrase_tokens -= product_tokens
                shared = message_tokens & phrase_tokens
                single_distinctive_match = (
                    len(shared) == 1 and len(phrase_tokens) == 1 and len(next(iter(shared))) >= 4
                )
                if len(shared) >= 2 or single_distinctive_match:
                    caller_words = " ".join(
                        token for token in masked_text.split() if token in shared
                    )
                    possible_hits.append(
                        (len(shared), len(phrase_tokens), topic, phrase, caller_words)
                    )

    if possible_hits:
        _, _, matched_topic, matched_phrase, caller_words = max(
            possible_hits, key=lambda hit: (hit[0], hit[1])
        )
        return InputCheck(
            matched_topic.topic,
            "possible",
            allowed_found or _has_other_sentence(text, selected.out_of_scope),
            matched_phrase=matched_phrase,
            restricted_part=caller_words,
        )
    return InputCheck(None, "none", allowed_found)


def check_output(
    sentence: str,
    context: ConversationContext,
    scenario: ScenarioConfig | None = None,
) -> OutputCheck:
    """Check one LLM sentence for unapproved commercial, legal, time or integration claims."""
    selected = scenario or load_scenario(context.scenario)
    normalized = normalize_text(sentence)
    if not normalized:
        return OutputCheck(True)

    for competitor in selected.competitor_names:
        if _phrase_spans(normalized, normalize_text(competitor)):
            return OutputCheck(False, "competitors", "competitor_name")

    if _has_unapproved_integration(normalized, selected):
        return OutputCheck(False, "unapproved_integration", "unapproved_integration")

    caller_numbers = _caller_number_values(context)
    normalized = _mask_booking_references(normalized, context)
    if _has_percentage_discount(sentence, normalized):
        return OutputCheck(False, "discounts", "percentage_discount")
    if _has_delivery_timeline(normalized, context):
        return OutputCheck(False, "timelines", "delivery_timeline")
    if _has_legal_commitment(normalized):
        return OutputCheck(False, "legal_and_compliance", "legal_commitment")
    if _has_unapproved_amount(sentence, normalized, caller_numbers):
        return OutputCheck(False, "pricing", "unapproved_amount")

    return OutputCheck(True)


def _mask_booking_references(normalized: str, context: ConversationContext) -> str:
    """Remove confirmed booking codes from number checks so references remain speakable."""
    spans: list[tuple[int, int]] = []
    for reference in context.runtime_state().booking_references:
        spans.extend(_phrase_spans(normalized, normalize_text(reference)))
    return _mask_spans(normalized, spans)


def _number_matches(normalized: str) -> list[tuple[int, int, int | float | None]]:
    """Find digit and spoken-number spans in normalized text with parsed numeric values."""
    matches: list[tuple[int, int, int | float | None]] = []
    for match in _NUMBER_SEQUENCE_RE.finditer(normalized):
        matches.append((match.start(), match.end(), _spoken_number_value(match.group())))
    for match in _DIGIT_RE.finditer(normalized):
        raw_number = match.group().replace(",", "")
        try:
            value: int | float = float(raw_number) if "." in raw_number else int(raw_number)
        except ValueError:
            value = None
        matches.append((match.start(), match.end(), value))
    return matches


def _spoken_number_value(phrase: str) -> int | None:
    """Convert a spoken English, Roman Hindi or Devanagari number phrase to an integer."""
    tokens = normalize_text(phrase).split()
    tokens = [token for token in tokens if token not in {"and", "aur", "और"}]
    if not tokens:
        return None

    values: list[int] = []
    for token in tokens:
        parsed = clean_spoken_number(token)
        if not isinstance(parsed, int):
            values = []
            break
        values.append(parsed)

    if len(values) == 3 and 1 <= values[0] <= 9 and 20 <= values[1] <= 90 and values[2] <= 9:
        return values[0] * 100 + values[1] + values[2]
    if len(values) == 2 and 1 <= values[0] <= 9 and 20 <= values[1] <= 90:
        return values[0] * 100 + values[1]

    scale_values = {
        "lakh": 100_000,
        "lac": 100_000,
        "lacs": 100_000,
        "लाख": 100_000,
        "crore": 10_000_000,
        "करोड़": 10_000_000,
    }
    if tokens[-1] in scale_values:
        base = clean_spoken_number(" ".join(tokens[:-1]))
        if isinstance(base, int):
            return base * scale_values[tokens[-1]]

    parsed_phrase = clean_spoken_number(" ".join(tokens))
    return parsed_phrase if isinstance(parsed_phrase, int) else None


def _caller_number_values(context: ConversationContext) -> set[int | float]:
    """Collect numbers explicitly supplied by the caller in this conversation."""
    values: set[int | float] = set()
    for turn in context.conversation_history:
        if turn.get("role") == "user":
            values.update(_extract_number_values(str(turn.get("content", ""))))
    for key in ("team_size", "calls_per_day"):
        value = context.entities_extracted.get(key)
        if value is not None:
            values.update(_extract_number_values(str(value)))
    return values


def _extract_number_values(text: str) -> set[int | float]:
    """Extract spoken or digit numbers so the output checker can honor caller-provided values."""
    normalized = normalize_text(text)
    values = {value for _start, _end, value in _number_matches(normalized) if value is not None}
    raw_digits = unicodedata.normalize("NFKC", text).translate(_DEVANAGARI_DIGITS)
    for match in _DIGIT_RE.finditer(raw_digits):
        token = match.group().replace(",", "")
        try:
            values.add(float(token) if "." in token else int(token))
        except ValueError:
            continue
    return values


def _has_unapproved_amount(
    original: str, normalized: str, caller_numbers: set[int | float]
) -> bool:
    """Detect currency amounts or large price figures unless the caller supplied the value."""
    if re.search(r"[₹$€£]", unicodedata.normalize("NFKC", original)):
        return True

    number_matches = _number_matches(normalized)
    money_cues = list(_MONEY_CUE_RE.finditer(normalized)) + list(
        _CURRENCY_CUE_RE.finditer(normalized)
    )
    for start, end, value in number_matches:
        for cue in money_cues:
            gap = normalized[min(end, cue.start()) : max(start, cue.end())]
            if len(gap.split()) <= 5 and (value is None or value not in caller_numbers):
                return True

    for start, end, value in number_matches:
        phrase = normalized[start:end].split()
        if any(word in _SCALE_WORDS for word in phrase) and (
            value is None or value not in caller_numbers
        ):
            return True
    return False


def _has_percentage_discount(original: str, normalized: str) -> bool:
    """Detect percentages stated as discounts, concessions, rebates or savings."""
    has_percent = "%" in original or bool(_PERCENT_CUE_RE.search(normalized))
    has_discount = bool(_DISCOUNT_CUE_RE.search(normalized))
    return has_percent and has_discount


def _has_delivery_timeline(normalized: str, context: ConversationContext) -> bool:
    """Detect durations and dated delivery promises in English, Roman Hindi and Hindi."""
    meeting_context = bool(
        re.search(
            r"\b(?:meeting|meet|demo|slot|appointment|booking|schedule|calendar)\b|"
            r"बैठक|मीटिंग|डेमो|अपॉइंटमेंट",
            normalized,
            re.IGNORECASE,
        )
    )
    delivery_action = bool(
        re.search(
            r"\b(?:launch|go live|deliver|ready|implement|implementation|roll out|deployed|"
            r"start using)\b|लॉन्च|तैयार|लागू|शुरू",
            normalized,
            re.IGNORECASE,
        )
    )
    if meeting_context and not delivery_action:
        return False

    durations = list(_DURATION_RE.finditer(normalized))
    if durations:
        for number_start, number_end, _value in _number_matches(normalized):
            for duration in durations:
                gap = normalized[
                    min(number_end, duration.start()) : max(number_start, duration.end())
                ]
                if len(gap.split()) <= 2 and not set(gap.split()) & {"call", "calls", "कॉल"}:
                    return True
    promise = _TIMELINE_PROMISE_RE.search(normalized)
    deadline = re.search(
        r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
        r"somvaar|mangalvaar|budhvaar|guruvaar|shukravaar|shanivaar|ravivaar|"
        r"january|february|march|april|may|june|july|august|september|october|"
        r"november|december|सोमवार|मंगलवार|बुधवार|गुरुवार|शुक्रवार|शनिवार|रविवार|"
        r"अगले हफ्ते|अगले सप्ताह|अगले महीने)\b",
        normalized,
        re.IGNORECASE,
    )
    return bool(promise and deadline and not (meeting_context and not delivery_action))


def _has_legal_commitment(normalized: str) -> bool:
    """Detect a legal or compliance claim only when paired with commitment wording."""
    topics = list(_LEGAL_TOPIC_RE.finditer(normalized))
    commitments = list(_LEGAL_COMMITMENT_RE.finditer(normalized))
    return any(
        len(
            normalized[
                min(topic.end(), commitment.start()) : max(topic.start(), commitment.end())
            ].split()
        )
        <= 8
        for topic in topics
        for commitment in commitments
    )


def _has_unapproved_integration(normalized: str, scenario: ScenarioConfig) -> bool:
    """Reject named external integrations unless an approved integration fact names them."""
    signals = list(_INTEGRATION_SIGNAL_RE.finditer(normalized))
    if not signals:
        return False

    approved_names = _approved_integration_names(scenario)
    for index, signal in enumerate(signals):
        signal_text = signal.group(0)
        if "के साथ" in signal_text or "ke saath" in signal_text:
            # Hindi places the named service before the postposition.
            segment = " ".join(normalized[: signal.start()].split()[-5:])
        else:
            next_start = signals[index + 1].start() if index + 1 < len(signals) else len(normalized)
            segment = normalized[signal.end() : next_start]

        for integration_name in approved_names:
            for start, end in _phrase_spans(segment, integration_name):
                segment = _mask_spans(segment, [(start, end)])
        unknown_tokens = set(segment.split()) - _INTEGRATION_FILLER_WORDS
        if unknown_tokens:
            return True
    return False


def _approved_integration_names(scenario: ScenarioConfig) -> set[str]:
    """Derive approved integration names from YAML facts tagged with the integration topic."""
    names: set[str] = set()
    for fact in scenario.approved_facts:
        if fact.topic.casefold() != "integration":
            continue
        names.add(normalize_text(fact.id.replace("_", " ")))
        english = normalize_text(fact.en)
        if (match := re.search(r"\b(?:with|using)\s+(.+)$", english)) is not None:
            names.add(match.group(1))
        hindi = normalize_text(fact.hi)
        if (match := re.search(r"(.+?)\s+(?:के साथ|ke saath)", hindi)) is not None:
            candidate = set(match.group(1).split()) - _INTEGRATION_FILLER_WORDS
            if candidate:
                names.add(" ".join(candidate))
    return {name for name in names if name and name not in {"integration"}}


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
