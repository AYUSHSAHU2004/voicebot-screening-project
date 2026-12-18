"""Prepare the bot's text just before it is spoken (Phase 30).

The LLM and the YAML lines write text the way it reads: "500 calls", "3:30 PM", "98765 43210",
"**Pro plan**". A voice reads that literally, or guesses. This module rewrites it the way an
Indian speaker says it in the call's current language, and removes what should not be spoken:

- markdown, emoji and symbols are removed or said as words ("&" is "and" / "और");
- phone numbers and booking references are read one character at a time, in groups;
- numbers use the Indian system (lakh, crore): "five hundred calls", "पाँच सौ calls";
- times as people say them: "three thirty PM", "दोपहर साढ़े तीन बजे";
- dates day first: "eighteenth December twenty twenty-six", "अठारह दिसंबर दो हज़ार छब्बीस".

Only the text sent to the voice changes. LiveKit applies `speech_text_transform` to the TTS input
only, so the history, the transcript and the call record keep the text as it was written.
Text that needs none of this comes back exactly as it was.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterable, AsyncIterator, Callable, Collection

# --- Number words ---------------------------------------------------------------------------

EN_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen",
)  # fmt: skip
EN_TENS = (
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
)  # fmt: skip
EN_ORDINAL_ENDINGS = {
    "one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
    "nine": "ninth", "twelve": "twelfth",
}  # fmt: skip

# Hindi has a separate word for every number from 0 to 99.
HI_0_TO_99 = (
    "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ",
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
    "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
    "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चवालीस", "पैंतालीस", "छियालीस", "सैंतालीस",
    "अड़तालीस", "उनचास",
    "पचास", "इक्यावन", "बावन", "तिरेपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
    "साठ", "इकसठ", "बासठ", "तिरेसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर",
    "सत्तर", "इकहत्तर", "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर",
    "उन्यासी",
    "अस्सी", "इक्यासी", "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी",
    "नब्बे", "इक्यानबे", "बानबे", "तिरानबे", "चौरानबे", "पचानबे", "छियानबे", "सत्तानबे", "अट्ठानबे",
    "निन्यानबे",
)  # fmt: skip
HI_ORDINALS = {1: "पहला", 2: "दूसरा", 3: "तीसरा", 4: "चौथा", 6: "छठा"}

# Digits read one at a time (phone numbers, references). Callers say "zero" in Hindi too.
EN_DIGITS = EN_ONES[:10]
HI_DIGITS = ("ज़ीरो", *HI_0_TO_99[1:10])
HI_HEX_LETTERS = {"A": "ए", "B": "बी", "C": "सी", "D": "डी", "E": "ई", "F": "एफ़"}

EN_MONTHS = (
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December",
)  # fmt: skip
HI_MONTHS = (
    "जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर",
    "नवंबर", "दिसंबर",
)  # fmt: skip
# Every written form of a month the text may contain, mapped to its number.
MONTH_NUMBERS = {
    **{name.lower(): number for number, name in enumerate(EN_MONTHS, start=1)},
    **{name[:3].lower(): number for number, name in enumerate(EN_MONTHS, start=1)},
    "sept": 9,
    **{name: number for number, name in enumerate(HI_MONTHS, start=1)},
    "फरवरी": 2, "सितम्बर": 9, "अक्तूबर": 10, "नवम्बर": 11, "दिसम्बर": 12,
}  # fmt: skip
_MONTH_ALTERNATION = "|".join(
    sorted((re.escape(name) for name in MONTH_NUMBERS), key=len, reverse=True)
)

DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# --- Patterns ---------------------------------------------------------------------------------

# A character that may sit right next to a word in either script.
_WORD = r"[\wऀ-ॿ]"
_NOT_BEFORE = rf"(?<!{_WORD})"
_NOT_AFTER = rf"(?!{_WORD})"

_CODE_FENCE = re.compile(r"```[^\n`]*\n?")
_LINK = re.compile(r"!?\[([^\]\n]*)\]\([^)\n]*\)")
_HEADING = re.compile(r"^[ \t]*#{1,6}[ \t]+", re.MULTILINE)
_BLOCKQUOTE = re.compile(r"^[ \t]*>[ \t]?", re.MULTILINE)
_LIST_MARKER = re.compile(r"^[ \t]*(?:[-*+•▪●◦]|\d{1,2}[.)])[ \t]+", re.MULTILINE)
_RULE_LINE = re.compile(r"^[ \t]*(?:[-*_=][ \t]*){3,}$", re.MULTILINE)
_EMPHASIS = re.compile(r"\*{1,3}|~~|`+")
_UNDERSCORE_EMPHASIS = re.compile(rf"{_NOT_BEFORE}_{{1,2}}([^_\n]+?)_{{1,2}}{_NOT_AFTER}")
_TABLE_PIPE = re.compile(r"[ \t]*\|[ \t]*")

_EMOJI_CHAR = (
    r"\U0001F000-\U0001FAFF☀-➿⬀-⯿⌀-⏿←-⇿"
    r"〰〽㊗㊙"
)
_EMOJI = re.compile(
    rf"[{_EMOJI_CHAR}](?:[︎️⃣\U0001F3FB-\U0001F3FF]|‍[{_EMOJI_CHAR}])*"
    r"|[︎️]"
)

_EMAIL = re.compile(r"(?<![\w.])([A-Za-z0-9._%+-]+)@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)(?![\w])")
_URL_SCHEME = re.compile(r"\bhttps?://", re.IGNORECASE)

# A phone number: optional +91 or leading 0, then 10 digits in any grouping of spaces or hyphens.
_PHONE = re.compile(
    rf"{_NOT_BEFORE}(?<![+\d,.:/])(?P<prefix>\+\s?91[\s-]?|0(?=[6-9]))?"
    r"(?P<number>[6-9]\d(?:[\s-]?\d){8})(?![\d:/]|[.,]\d)" + _NOT_AFTER
)
# A booking-reference-like code: six letters A-F and digits, with at least one of each.
_REFERENCE_LIKE = re.compile(
    rf"{_NOT_BEFORE}(?=[0-9A-F]*[A-F])(?=[0-9A-F]*\d)[0-9A-F]{{6}}{_NOT_AFTER}"
)

_NUMBER = r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_CURRENCY = re.compile(
    rf"(?:₹|\bRs\.?|\bINR)\s?(?P<amount>{_NUMBER})(?:\s?/-)?{_NOT_AFTER}", re.IGNORECASE
)
_PERCENT = re.compile(rf"{_NOT_BEFORE}(?P<amount>{_NUMBER})\s?%")
_TWENTY_FOUR_SEVEN = re.compile(rf"{_NOT_BEFORE}24\s?[/x×]\s?7{_NOT_AFTER}")

_DATE_ISO = re.compile(
    rf"{_NOT_BEFORE}(?P<y>(?:19|20)\d\d)-(?P<m>[01]\d)-(?P<d>[0-3]\d){_NOT_AFTER}"
)
_DATE_NUMERIC = re.compile(
    rf"{_NOT_BEFORE}(?<![/.-])(?P<d>[0-3]?\d)(?P<sep>[/.-])(?P<m>[01]?\d)(?P=sep)"
    rf"(?P<y>(?:19|20)?\d\d){_NOT_AFTER}(?![/.-]\d)"
)
_DATE_DAY_MONTH = re.compile(
    rf"{_NOT_BEFORE}(?P<d>[0-3]?\d)(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<mon>{_MONTH_ALTERNATION})"
    rf"\.?{_NOT_AFTER}(?:,?\s+(?P<y>(?:19|20)\d\d){_NOT_AFTER})?",
    re.IGNORECASE,
)
_DATE_MONTH_DAY = re.compile(
    rf"{_NOT_BEFORE}(?P<mon>{_MONTH_ALTERNATION})\.?\s+(?P<d>[0-3]?\d)(?:st|nd|rd|th)?{_NOT_AFTER}"
    rf"(?:,?\s+(?P<y>(?:19|20)\d\d){_NOT_AFTER})?",
    re.IGNORECASE,
)

_AM_PM = r"(?P<ampm>[AaPp]\.\s?[Mm]\.|[AaPp]\s?[Mm])(?![A-Za-z])"
# After "p.m." the dot may also end the sentence: a capital letter or nothing follows.
_SENTENCE_GOES_ON = re.compile(r"\s+[a-z\d]|[,;:]")
_TIME_EN = re.compile(
    rf"{_NOT_BEFORE}(?<![\d:.])(?P<h>[01]?\d|2[0-3])(?:(?P<sep>[:.])(?P<m>[0-5]\d))?"
    rf"(?:\s*{_AM_PM})?(?![\d:])"
)
_TIME_HI = re.compile(
    r"(?:(?P<period>सुबह|दोपहर|शाम|रात)\s+)?"
    rf"{_NOT_BEFORE}(?<![\d:.])(?P<h>[01]?\d|2[0-3])(?:(?P<sep>[:.])(?P<m>[0-5]\d))?"
    rf"(?:\s*{_AM_PM})?(?:\s*(?P<baje>बजे))?(?![\d:])"
)
_YEAR_AFTER_WORD = re.compile(
    rf"\b(?P<word>in|since|year|of|by|until|till|{_MONTH_ALTERNATION})\s+"
    rf"(?P<y>(?:19|20)\d\d){_NOT_AFTER}",
    re.IGNORECASE,
)
_ORDINAL = re.compile(rf"{_NOT_BEFORE}(?P<n>\d+)(?:st|nd|rd|th){_NOT_AFTER}", re.IGNORECASE)
_PLAIN_NUMBER = re.compile(rf"{_NOT_BEFORE}(?<![.,])(?P<n>{_NUMBER}){_NOT_AFTER}(?![.,]\d)")

_SLASH_BETWEEN_WORDS = re.compile(r"(?<=[A-Za-zऀ-ॿ])\s?/\s?(?=[A-Za-zऀ-ॿ])")
_RANGE = re.compile(r"(?<=\d)\s?[-–—]\s?(?=\d)")
_DASH_PAUSE = re.compile(r"\s+[-–—]+\s+|[–—]+")
_BRACKETS = re.compile(r"\s*[(\[{]\s*|\s*[)\]}]\s*")
_HASH_NUMBER = re.compile(r"#\s?(?=\d)")
_PLUS = re.compile(r"\s?\+(?=\s|$)|(?<=\s)\+\s?")
_DROPPED_SYMBOLS = re.compile(r"[#*_~^=<>|\\{}\[\]@$€£¥°©®™§¶•·▪●◦]")

_SPACES = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT = re.compile(r"[ \t]+([,.?!।;:])")
_REPEATED_COMMA = re.compile(r",(?:\s*,)+")
_COMMA_BEFORE_STOP = re.compile(r",\s*([.?!।])")
_LEADING_COMMA = re.compile(r"^[\s,]+")
_BLANK_LINES = re.compile(r"\n\s*\n+")

# Where a sentence can be handed to the voice: end punctuation and a space, or a new line.
_SENTENCE_END = re.compile(r"[.?!।][\"'”’)\]]*\s+|\n+")
_ABBREVIATION_END = re.compile(
    r"(?:^|[\s(.])(?:[A-Za-z]|Mr|Mrs|Ms|Dr|Rs|No|St|vs|etc|Jr|Sr|Prof|approx)\.$"
    r"|(?:^|\s)\d{1,2}\.$"
)


# --- Number words --------------------------------------------------------------------------


def _en_below_100(number: int) -> str:
    """English words for 0 to 99."""
    if number < 20:
        return EN_ONES[number]
    tens, ones = divmod(number, 10)
    return EN_TENS[tens] + (f"-{EN_ONES[ones]}" if ones else "")


def _en_below_1000(number: int) -> str:
    """English words for 1 to 999, with "and" after the hundreds as Indian English has it."""
    hundreds, rest = divmod(number, 100)
    if not hundreds:
        return _en_below_100(rest)
    words = f"{EN_ONES[hundreds]} hundred"
    return f"{words} and {_en_below_100(rest)}" if rest else words


def en_number(number: int) -> str:
    """English words for a whole number in the Indian system (thousand, lakh, crore)."""
    if number == 0:
        return "zero"
    parts: list[str] = []
    crore, rest = divmod(number, 10_000_000)
    if crore:
        parts.append(f"{en_number(crore)} crore")
    lakh, rest = divmod(rest, 100_000)
    if lakh:
        parts.append(f"{_en_below_100(lakh)} lakh")
    thousand, rest = divmod(rest, 1000)
    if thousand:
        parts.append(f"{_en_below_100(thousand)} thousand")
    if rest:
        parts.append(_en_below_1000(rest))
    return " ".join(parts)


def hi_number(number: int) -> str:
    """Hindi words for a whole number in the Indian system (हज़ार, लाख, करोड़)."""
    if number < 100:
        return HI_0_TO_99[number]
    parts: list[str] = []
    crore, rest = divmod(number, 10_000_000)
    if crore:
        parts.append(f"{hi_number(crore)} करोड़")
    lakh, rest = divmod(rest, 100_000)
    if lakh:
        parts.append(f"{HI_0_TO_99[lakh]} लाख")
    thousand, rest = divmod(rest, 1000)
    if thousand:
        parts.append(f"{HI_0_TO_99[thousand]} हज़ार")
    hundreds, rest = divmod(rest, 100)
    if hundreds:
        parts.append(f"{HI_0_TO_99[hundreds]} सौ")
    if rest:
        parts.append(HI_0_TO_99[rest])
    return " ".join(parts)


def number_words(number: int, language: str) -> str:
    """Words for a whole number in the given language."""
    return hi_number(number) if language == "hi" else en_number(number)


def en_ordinal(number: int) -> str:
    """English ordinal words: first, second, twenty-first, one hundredth."""
    words = en_number(number)
    head, separator, last = words.rpartition(" ") if " " in words else ("", "", words)
    stem, hyphen, unit = last.rpartition("-")
    if unit in EN_ORDINAL_ENDINGS:
        unit = EN_ORDINAL_ENDINGS[unit]
    elif unit.endswith("y"):
        unit = unit[:-1] + "ieth"
    else:
        unit += "th"
    return f"{head}{separator}{stem}{hyphen}{unit}"


def hi_ordinal(number: int) -> str:
    """Hindi ordinal words: पहला, दूसरा, पाँचवाँ."""
    return HI_ORDINALS.get(number, f"{hi_number(number)}वाँ")


def en_year(year: int) -> str:
    """A year as spoken in English: twenty twenty-six, two thousand nine, nineteen ninety."""
    century, rest = divmod(year, 100)
    if 2000 <= year <= 2009:
        return en_number(year)
    if rest == 0:
        return f"{_en_below_100(century)} hundred"
    if rest < 10:
        return f"{_en_below_100(century)} oh {EN_ONES[rest]}"
    return f"{_en_below_100(century)} {_en_below_100(rest)}"


def decimal_words(text: str, language: str) -> str:
    """Words for a number as written, with commas and an optional decimal part."""
    whole, _, fraction = text.replace(",", "").partition(".")
    words = number_words(int(whole), language)
    if not fraction:
        return words
    digits = HI_0_TO_99[:10] if language == "hi" else EN_DIGITS
    return f"{words} point {' '.join(digits[int(digit)] for digit in fraction)}"


def spell_characters(code: str, language: str) -> str:
    """Read a code one character at a time, in groups of three, digits in the call's language."""
    digits = HI_DIGITS if language == "hi" else EN_DIGITS
    spoken = []
    for character in code:
        if character.isdigit():
            spoken.append(digits[int(character)])
        elif language == "hi":
            spoken.append(HI_HEX_LETTERS.get(character.upper(), character.upper()))
        else:
            spoken.append(character.upper())
    groups = [" ".join(spoken[index : index + 3]) for index in range(0, len(spoken), 3)]
    return ", ".join(groups)


# --- Rewriting rules ---------------------------------------------------------------------------


def _remove_markdown(text: str) -> str:
    """Drop markdown syntax and keep the words it decorates."""
    text = _CODE_FENCE.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _RULE_LINE.sub("", text)
    text = _HEADING.sub("", text)
    text = _BLOCKQUOTE.sub("", text)
    text = _LIST_MARKER.sub("", text)
    text = _UNDERSCORE_EMPHASIS.sub(r"\1", text)
    text = _EMPHASIS.sub("", text)
    return _TABLE_PIPE.sub(", ", text)


def _say_phone(match: re.Match[str], language: str) -> str:
    """A phone number digit by digit: the groups as written, or five and five."""
    digits = HI_DIGITS if language == "hi" else EN_DIGITS
    groups = re.split(r"[\s-]+", match["number"])
    if len(groups) == 1:
        groups = [groups[0][:5], groups[0][5:]]
    spoken = [" ".join(digits[int(digit)] for digit in group) for group in groups]
    prefix = match["prefix"] or ""
    if "+" in prefix:
        spoken.insert(0, f"plus {digits[9]} {digits[1]}" if language == "en" else "प्लस नौ एक")
    elif prefix:
        spoken.insert(0, digits[0])
    return ", ".join(spoken)


def _say_email(match: re.Match[str]) -> str:
    """An email address as people read it out: name at domain dot com."""
    name = match[1].replace(".", " dot ").replace("_", " underscore ").replace("-", " dash ")
    return f"{name} at {match[2].replace('.', ' dot ')}"


def _month_number(name: str) -> int:
    """The month number for any written form of a month."""
    return MONTH_NUMBERS[name.lower()] if name.lower() in MONTH_NUMBERS else MONTH_NUMBERS[name]


def _say_date(day: int, month: int, year: int | None, language: str, written: str | None) -> str:
    """A date day first. English keeps its month word; numeric dates get a month name."""
    if language == "hi":
        if written is None:
            month_name = HI_MONTHS[month - 1]
        elif written[0].isascii():
            month_name = EN_MONTHS[month - 1]  # an English month inside Hindi text stays English
        else:
            month_name = written
        spoken = f"{hi_number(day)} {month_name}"
        return f"{spoken} {hi_number(year)}" if year else spoken
    spoken = f"{en_ordinal(day)} {EN_MONTHS[month - 1]}"
    return f"{spoken} {en_year(year)}" if year else spoken


def _full_year(year_text: str | None) -> int | None:
    """A four-digit year from two or four digits."""
    if not year_text:
        return None
    year = int(year_text)
    return year + 2000 if year < 100 else year


def _replace_dates(text: str, language: str) -> str:
    """Rewrite ISO, numeric (day first) and written dates."""

    def numeric(match: re.Match[str]) -> str:
        """A date written in digits only."""
        day, month = int(match["d"]), int(match["m"])
        if not (1 <= day <= 31 and 1 <= month <= 12):
            return match[0]
        return _say_date(day, month, _full_year(match["y"]), language, None)

    def written(match: re.Match[str]) -> str:
        """A date with a month word."""
        day = int(match["d"])
        if not 1 <= day <= 31:
            return match[0]
        month_word = match["mon"]
        return _say_date(
            day, _month_number(month_word), _full_year(match["y"]), language, month_word
        )

    text = _DATE_ISO.sub(numeric, text)
    text = _DATE_NUMERIC.sub(numeric, text)
    text = _DATE_DAY_MONTH.sub(written, text)
    return _DATE_MONTH_DAY.sub(written, text)


def _twenty_four_hour(hour: int, ampm: str | None) -> int | None:
    """The hour on a 24-hour clock, or None when the text does not say morning or evening."""
    if ampm:
        is_pm = ampm.strip().lower().startswith("p")
        if hour > 12:
            return hour
        return (hour % 12) + (12 if is_pm else 0)
    if hour > 12 or hour == 0:
        return hour
    return None


def _closing_stop(match: re.Match[str]) -> str:
    """Keep the full stop of "p.m." when it also ended the sentence."""
    ampm = match["ampm"] or ""
    if not ampm.endswith("."):
        return ""
    return "" if _SENTENCE_GOES_ON.match(match.string, match.end()) else "."


def _say_time_en(match: re.Match[str]) -> str:
    """An English time: three thirty PM, ten o'clock, three oh five PM."""
    if match["sep"] == "." and not match["ampm"]:
        return match[0]
    if match["m"] is None and not match["ampm"]:
        return match[0]
    hour, minutes = int(match["h"]), int(match["m"] or 0)
    full_hour = _twenty_four_hour(hour, match["ampm"])
    spoken_hour = (full_hour % 12 or 12) if full_hour is not None else hour
    words = EN_ONES[spoken_hour] if spoken_hour < 20 else _en_below_100(spoken_hour)
    if minutes:
        minute_words = f"oh {EN_ONES[minutes]}" if minutes < 10 else _en_below_100(minutes)
        words = f"{words} {minute_words}"
    if full_hour is not None:
        return f"{words} {'PM' if full_hour >= 12 else 'AM'}{_closing_stop(match)}"
    return words if minutes else f"{words} o'clock"


def _hindi_period(full_hour: int) -> str:
    """The part of the day a Hindi speaker names before a time."""
    if full_hour < 4:
        return "रात"
    if full_hour < 12:
        return "सुबह"
    if full_hour < 16:
        return "दोपहर"
    if full_hour < 19:
        return "शाम"
    return "रात"


def _say_time_hi(match: re.Match[str]) -> str:
    """A Hindi time: सवा तीन, साढ़े तीन, पौने चार, डेढ़, ढाई, or तीन बजकर दस मिनट."""
    if match["sep"] == "." and not (match["ampm"] or match["baje"]):
        return match[0]
    if match["m"] is None and not (match["ampm"] or match["baje"]):
        return match[0]
    hour, minutes = int(match["h"]), int(match["m"] or 0)
    full_hour = _twenty_four_hour(hour, match["ampm"])
    spoken_hour = (full_hour % 12 or 12) if full_hour is not None else (hour % 12 or 12)
    if minutes == 0:
        words = f"{HI_0_TO_99[spoken_hour]} बजे"
    elif minutes == 15:
        words = f"सवा {HI_0_TO_99[spoken_hour]} बजे"
    elif minutes == 30 and spoken_hour == 1:
        words = "डेढ़ बजे"
    elif minutes == 30 and spoken_hour == 2:
        words = "ढाई बजे"
    elif minutes == 30:
        words = f"साढ़े {HI_0_TO_99[spoken_hour]} बजे"
    elif minutes == 45:
        words = f"पौने {HI_0_TO_99[spoken_hour % 12 + 1]} बजे"
    else:
        words = f"{HI_0_TO_99[spoken_hour]} बजकर {HI_0_TO_99[minutes]} मिनट"
    period = match["period"] or (_hindi_period(full_hour) if full_hour is not None else None)
    spoken = f"{period} {words}" if period else words
    return spoken + _closing_stop(match)


def _replace_symbols(text: str, language: str) -> str:
    """Say the symbols that carry meaning and drop the rest."""
    hindi = language == "hi"
    text = _TWENTY_FOUR_SEVEN.sub("twenty-four seven", text)
    text = text.replace("&", " और " if hindi else " and ")
    text = _SLASH_BETWEEN_WORDS.sub(" या " if hindi else " or ", text)
    text = text.replace("/", " ")
    text = _HASH_NUMBER.sub("नंबर " if hindi else "number ", text)
    text = _PLUS.sub(" plus ", text)
    text = _RANGE.sub(" से " if hindi else " to ", text)
    text = _DASH_PAUSE.sub(", ", text)
    text = _BRACKETS.sub(", ", text)
    return _DROPPED_SYMBOLS.sub(" ", text)


def _replace_numbers(text: str, language: str) -> str:
    """Ordinals, years after a word, then every other number."""

    def ordinal(match: re.Match[str]) -> str:
        """1st, 2nd, 23rd."""
        number = int(match["n"])
        return hi_ordinal(number) if language == "hi" else en_ordinal(number)

    def year(match: re.Match[str]) -> str:
        """In 2026 is a year in English; in Hindi a year is just a number."""
        value = int(match["y"])
        spoken = en_year(value) if language == "en" else hi_number(value)
        return f"{match['word']} {spoken}"

    def plain(match: re.Match[str]) -> str:
        """A quantity, or digits to read one by one (a leading zero or a long code)."""
        written = match["n"]
        digits_only = written.replace(",", "")
        if "." not in written and (
            (len(digits_only) > 1 and digits_only.startswith("0")) or len(digits_only) > 9
        ):
            digit_words = HI_DIGITS if language == "hi" else EN_DIGITS
            return " ".join(digit_words[int(digit)] for digit in digits_only)
        return decimal_words(written, language)

    text = _ORDINAL.sub(ordinal, text)
    text = _YEAR_AFTER_WORD.sub(year, text)
    return _PLAIN_NUMBER.sub(plain, text)


def _tidy(text: str) -> str:
    """Remove the gaps and stray commas left where something was taken out."""
    text = _SPACES.sub(" ", text)
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    text = _REPEATED_COMMA.sub(",", text)
    text = _COMMA_BEFORE_STOP.sub(r"\1", text)
    text = _LEADING_COMMA.sub("", text)
    text = _BLANK_LINES.sub("\n", text)
    return text.strip(" \t,")


def prepare_for_speech(text: str, language: str, references: Collection[str] = ()) -> str:
    """Return text the way the voice should say it in language ("en" or "hi").

    references are the booking references given in this call; they are always read one
    character at a time, even when they happen to be all digits. Leading and trailing
    whitespace is kept, so text streamed in pieces still joins up.
    """
    if language not in {"en", "hi"}:
        raise ValueError("language must be 'en' or 'hi'")
    body = text.strip()
    if not body:
        return text
    start = text[: len(text) - len(text.lstrip())]
    end = text[len(text.rstrip()) :]

    spoken = _remove_markdown(body)
    spoken = _EMOJI.sub("", spoken)
    spoken = spoken.translate(DEVANAGARI_DIGITS)
    for reference in sorted(references, key=len, reverse=True):
        if reference:
            spoken = re.sub(
                rf"{_NOT_BEFORE}{re.escape(reference)}{_NOT_AFTER}",
                lambda _match, code=reference: spell_characters(code, language),
                spoken,
            )
    spoken = _REFERENCE_LIKE.sub(lambda match: spell_characters(match[0], language), spoken)
    spoken = _URL_SCHEME.sub("", spoken)
    spoken = _EMAIL.sub(_say_email, spoken)
    spoken = _PHONE.sub(lambda match: _say_phone(match, language), spoken)
    rupees = " रुपये" if language == "hi" else " rupees"
    spoken = _CURRENCY.sub(
        lambda match: (
            decimal_words(match["amount"], language)
            + (" rupee" if language == "en" and match["amount"] == "1" else rupees)
        ),
        spoken,
    )
    spoken = _PERCENT.sub(
        lambda match: f"{decimal_words(match['amount'], language)} percent", spoken
    )
    spoken = _replace_dates(spoken, language)
    spoken = (_TIME_HI if language == "hi" else _TIME_EN).sub(
        _say_time_hi if language == "hi" else _say_time_en, spoken
    )
    spoken = _replace_symbols(spoken, language)
    spoken = _replace_numbers(spoken, language)
    if spoken == body:
        return text
    return f"{start}{_tidy(spoken)}{end}"


# --- Streaming ---------------------------------------------------------------------------------


def split_complete_sentences(buffer: str) -> tuple[str, str]:
    """Split buffer into the complete sentences at its start and the unfinished rest.

    A number, time or date can arrive split across LLM tokens, so text is only rewritten once
    its sentence is complete. "p.m.", "Dr." and a list number such as "2." are not sentence ends.
    """
    end = 0
    for match in _SENTENCE_END.finditer(buffer):
        before = buffer[: match.start() + 1]
        if match.group(0)[0] == "." and _ABBREVIATION_END.search(before):
            continue
        end = match.end()
    return buffer[:end], buffer[end:]


def speech_text_transform(
    current_language: Callable[[], str],
    current_references: Callable[[], Collection[str]] = tuple,
) -> Callable[[AsyncIterable[str]], AsyncIterator[str]]:
    """Return a LiveKit TTS text transform that prepares each sentence for speech.

    The language and the call's booking references are read when each sentence is ready, so a
    language switch or a new booking applies from the next sentence on.
    """

    async def transform(chunks: AsyncIterable[str]) -> AsyncIterator[str]:
        """Rewrite the TTS input one complete sentence at a time."""
        buffer = ""
        async for chunk in chunks:
            if not isinstance(chunk, str):
                if buffer:
                    yield prepare_for_speech(buffer, current_language(), current_references())
                    buffer = ""
                yield chunk
                continue
            buffer += chunk
            ready, buffer = split_complete_sentences(buffer)
            if ready:
                yield prepare_for_speech(ready, current_language(), current_references())
        if buffer:
            yield prepare_for_speech(buffer, current_language(), current_references())

    return transform
