"""Offline tests for Phase 30: text is prepared for speech the way Indian speakers say it."""

import asyncio
import inspect
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from livekit.agents.voice import agent_activity
from livekit.agents.voice.transcription.text_transforms import _apply_text_transforms
from pydantic import ValidationError

from config.pronunciation import load_pronunciation
from config.scenario import load_scenario
from scripts.create_pronunciation_dict import dictionary_form
from scripts.generate_listener_samples import sample_list, scoring_rows
from scripts.measure_pace import suggest_pace, words_per_minute
from scripts.sample_speech import load_samples
from src import tts_engine
from src.booking import BookingSlot
from src.speech_text import (
    HI_0_TO_99,
    en_number,
    en_ordinal,
    hi_number,
    prepare_for_speech,
    speech_text_transform,
    split_complete_sentences,
)

SCENARIO = load_scenario("presale")


def say(text: str, language: str = "en", **kwargs: object) -> str:
    """Shorthand for prepare_for_speech."""
    return prepare_for_speech(text, language, **kwargs)  # type: ignore[arg-type]


# --- Numbers ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("number", "english", "hindi"),
    [
        (0, "zero", "शून्य"),
        (7, "seven", "सात"),
        (21, "twenty-one", "इक्कीस"),
        (45, "forty-five", "पैंतालीस"),
        (99, "ninety-nine", "निन्यानबे"),
        (100, "one hundred", "एक सौ"),
        (105, "one hundred and five", "एक सौ पाँच"),
        (500, "five hundred", "पाँच सौ"),
        (1500, "one thousand five hundred", "एक हज़ार पाँच सौ"),
        (2026, "two thousand twenty-six", "दो हज़ार छब्बीस"),
        (150000, "one lakh fifty thousand", "एक लाख पचास हज़ार"),
        (2500000, "twenty-five lakh", "पच्चीस लाख"),
        (10000000, "one crore", "एक करोड़"),
        (123456789,
         "twelve crore thirty-four lakh fifty-six thousand seven hundred and eighty-nine",
         "बारह करोड़ चौंतीस लाख छप्पन हज़ार सात सौ नवासी"),
    ],
)  # fmt: skip
def test_numbers_use_the_indian_system_in_both_languages(
    number: int, english: str, hindi: str
) -> None:
    """Lakh and crore, not million; Hindi has its own word for each number to 99."""
    assert en_number(number) == english
    assert hi_number(number) == hindi


def test_the_hindi_table_has_a_distinct_word_for_every_number_below_100() -> None:
    """A slip in the table would make two numbers sound the same."""
    assert len(HI_0_TO_99) == 100
    assert len(set(HI_0_TO_99)) == 100


@pytest.mark.parametrize(
    ("number", "ordinal"),
    [(1, "first"), (2, "second"), (3, "third"), (5, "fifth"), (12, "twelfth"),
     (18, "eighteenth"), (20, "twentieth"), (21, "twenty-first"), (22, "twenty-second"),
     (31, "thirty-first"), (100, "one hundredth")],
)  # fmt: skip
def test_english_ordinals(number: int, ordinal: str) -> None:
    """Day numbers are said as ordinals in English dates."""
    assert en_ordinal(number) == ordinal


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        ("We handle 500 calls a day.", "en", "We handle five hundred calls a day."),
        ("हम रोज़ 500 calls लेते हैं।", "hi", "हम रोज़ पाँच सौ calls लेते हैं।"),
        ("About 1,50,000 calls a year.", "en", "About one lakh fifty thousand calls a year."),
        ("About 150,000 calls a year.", "en", "About one lakh fifty thousand calls a year."),
        ("साल में 1,50,000 calls", "hi", "साल में एक लाख पचास हज़ार calls"),
        ("It takes 1.5 hours.", "en", "It takes one point five hours."),
        ("इसमें 1.5 घंटे लगते हैं।", "hi", "इसमें एक point पाँच घंटे लगते हैं।"),
        ("Nearly 40% of calls.", "en", "Nearly forty percent of calls."),
        ("करीब 40% calls", "hi", "करीब चालीस percent calls"),
        ("Fees start at ₹500.", "en", "Fees start at five hundred rupees."),
        ("₹500 या Rs. 1,500", "hi", "पाँच सौ रुपये या एक हज़ार पाँच सौ रुपये"),
        ("We have 3 branches and 25 staff.", "en", "We have three branches and twenty-five staff."),
        ("Teams of 10-12 people.", "en", "Teams of ten to twelve people."),
        ("10-12 लोगों की team", "hi", "दस से बारह लोगों की team"),
        ("Since 2019 and in 2026.", "en", "Since twenty nineteen and in twenty twenty-six."),
        ("The 1st and 22nd.", "en", "The first and twenty-second."),
        ("500+ calls", "en", "five hundred plus calls"),
        ("Devanagari ५०० calls", "hi", "Devanagari पाँच सौ calls"),
        ("Code 0120 here.", "en", "Code zero one two zero here."),
    ],
)
def test_numbers_in_sentences(text: str, language: str, expected: str) -> None:
    """Quantities, decimals, percentages, rupees, ranges, years and ordinals."""
    assert say(text, language) == expected


# --- Times -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("at 3:30 PM", "at three thirty PM"),
        ("at 3 PM", "at three PM"),
        ("at 3:05 pm", "at three oh five PM"),
        ("at 10 a.m. sharp", "at ten AM sharp"),
        ("at 12:00 PM", "at twelve PM"),
        ("at 12:15 AM", "at twelve fifteen AM"),
        ("at 15:30", "at three thirty PM"),
        ("at 10:00", "at ten o'clock"),
        ("from 11:45 am", "from eleven forty-five AM"),
        ("See you at 3 p.m.", "See you at three PM."),
        ("See you at 3 p.m. today.", "See you at three PM today."),
        ("At 4 PM. Is that fine?", "At four PM. Is that fine?"),
    ],
)
def test_english_times(text: str, expected: str) -> None:
    """Times as Indian English speakers say them."""
    assert say(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("दोपहर 3:30 बजे", "दोपहर साढ़े तीन बजे"),
        ("3:30 PM", "दोपहर साढ़े तीन बजे"),
        ("4:15 PM", "शाम सवा चार बजे"),
        ("11:45 AM", "सुबह पौने बारह बजे"),
        ("12:45 PM", "दोपहर पौने एक बजे"),
        ("1:30 PM", "दोपहर डेढ़ बजे"),
        ("2:30 बजे", "ढाई बजे"),
        ("सुबह 10 बजे", "सुबह दस बजे"),
        ("8 PM", "रात आठ बजे"),
        ("3:10 बजे", "तीन बजकर दस मिनट"),
        ("शाम 5:00 बजे", "शाम पाँच बजे"),
        ("3 घंटे", "तीन घंटे"),
    ],
)
def test_hindi_times(text: str, expected: str) -> None:
    """सवा, साढ़े, पौने, डेढ़ and ढाई, with the part of the day when the time says it."""
    assert say(text, "hi") == expected


# --- Dates -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("18 December 2026", "eighteenth December twenty twenty-six"),
        ("December 18", "eighteenth December"),
        ("18th of December", "eighteenth December"),
        ("on 21/12/2026", "on twenty-first December twenty twenty-six"),
        ("on 2026-12-22", "on twenty-second December twenty twenty-six"),
        ("Dec 5", "fifth December"),
        ("in December 2026", "in December twenty twenty-six"),
        ("on 01.01.2027", "on first January twenty twenty-seven"),
    ],
)
def test_english_dates_are_said_day_first(text: str, expected: str) -> None:
    """Indian English says the day first, as an ordinal."""
    assert say(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("18 दिसंबर 2026", "अठारह दिसंबर दो हज़ार छब्बीस"),
        ("21/12/2026 को", "इक्कीस दिसंबर दो हज़ार छब्बीस को"),
        ("1 जनवरी", "एक जनवरी"),
        ("18 December को", "अठारह December को"),
    ],
)
def test_hindi_dates(text: str, expected: str) -> None:
    """Cardinal days in Hindi; a numeric date gets the Hindi month; an English month stays."""
    assert say(text, "hi") == expected


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("en", "Friday, eighteenth December twenty twenty-six at three thirty PM IST"),
        ("hi", "शुक्रवार, अठारह दिसंबर दो हज़ार छब्बीस, दोपहर साढ़े तीन बजे आईएसटी"),
    ],
)
def test_booking_slot_labels_are_spoken_naturally(language: str, expected: str) -> None:
    """The slot labels the booking code writes come out as a person would say them."""
    slot = BookingSlot(
        slot_id=1,
        start_utc=datetime(2026, 12, 18, 10, 0, tzinfo=UTC),
        end_utc=datetime(2026, 12, 18, 10, 30, tzinfo=UTC),
    )
    assert say(slot.label(language), language) == expected


# --- Phone numbers and booking references ---------------------------------------------------


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        ("Call 98765 43210.", "en", "Call nine eight seven six five, four three two one zero."),
        ("Call 9876543210.", "en", "Call nine eight seven six five, four three two one zero."),
        ("Call 987-654-3210.", "en", "Call nine eight seven, six five four, three two one zero."),
        ("Call +91 98765 43210.", "en",
         "Call plus nine one, nine eight seven six five, four three two one zero."),
        ("Call 09876543210.", "en",
         "Call zero, nine eight seven six five, four three two one zero."),
        ("नंबर 98765 43210 है।", "hi", "नंबर नौ आठ सात छह पाँच, चार तीन दो एक ज़ीरो है।"),
        ("+919876543210 पर", "hi", "प्लस नौ एक, नौ आठ सात छह पाँच, चार तीन दो एक ज़ीरो पर"),
    ],
)  # fmt: skip
def test_phone_numbers_are_read_digit_by_digit(text: str, language: str, expected: str) -> None:
    """In the groups written, or five and five; never as one big number."""
    assert say(text, language) == expected


def test_booking_references_are_spelled_in_groups_of_three() -> None:
    """Letters and digits one at a time, in the call's language."""
    assert say("Your booking reference is 4F2A9C.") == (
        "Your booking reference is four F two, A nine C."
    )
    assert say("आपकी booking reference 4F2A9C है।", "hi") == (
        "आपकी booking reference चार एफ़ दो, ए नौ सी है।"
    )


def test_a_known_reference_is_spelled_even_when_it_is_all_digits() -> None:
    """token_hex can give 123456, which would otherwise be read as a lakh."""
    assert (
        say("Reference 123456.", references={"123456"}) == "Reference one two three, four five six."
    )
    assert say("Reference 123456.") == (
        "Reference one lakh twenty-three thousand four hundred and fifty-six."
    )


# --- Markdown, emoji and symbols -------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("**Sure!** We can help.", "Sure! We can help."),
        ("*Sure*, we can help.", "Sure, we can help."),
        ("## Pricing\nAsk sales.", "Pricing\nAsk sales."),
        ("- Booking\n- Reminders", "Booking\nReminders"),
        ("1. Booking\n2. Reminders", "Booking\nReminders"),
        ("See [the guide](https://example.com).", "See the guide."),
        ("Use `CallSathi` today.", "Use CallSathi today."),
        ("Great 😊 news 👍🏽!", "Great news!"),
        ("Done ✅ and family 👨‍👩‍👧 too.", "Done and family too."),
        ("Calls & reminders", "Calls and reminders"),
        ("Booking/rescheduling", "Booking or rescheduling"),
        ("Available 24/7.", "Available twenty-four seven."),
        ("Ticket #5 is open.", "Ticket number five is open."),
        ("Fast - and simple.", "Fast, and simple."),
        ("The plan (Pro) works.", "The plan, Pro, works."),
        ("Mail sales@callsathi.in today.", "Mail sales at callsathi dot in today."),
    ],
)
def test_markdown_emoji_and_symbols_are_not_spoken(text: str, expected: str) -> None:
    """Formatting is dropped and meaningful symbols become words."""
    assert say(text) == expected


def test_hindi_symbols_become_hindi_words() -> None:
    """& and / are said in the call's language."""
    assert say("Calls & reminders/booking", "hi") == "Calls और reminders या booking"


def test_a_devanagari_zero_width_joiner_is_kept() -> None:
    """Emoji joiners are removed only next to emoji, never inside Hindi words."""
    text = "क्‍ष और 😊 ठीक"
    assert "क्‍ष" in say(text, "hi")
    assert "😊" not in say(text, "hi")


# --- Mixed Hindi and English -----------------------------------------------------------------


def test_english_text_with_hindi_words() -> None:
    """Hindi words in an English reply are left alone; numbers are said in English."""
    assert say("Ji, bilkul. जी हाँ, we handle 500 calls.") == (
        "Ji, bilkul. जी हाँ, we handle five hundred calls."
    )


def test_hindi_text_with_english_words() -> None:
    """English business words in a Hindi reply stay; numbers and times are said in Hindi."""
    assert say("आपकी team रोज़ 500 calls और 3 branches से meeting 4:15 PM पर रखेगी।", "hi") == (
        "आपकी team रोज़ पाँच सौ calls और तीन branches से meeting शाम सवा चार बजे पर रखेगी।"
    )


def test_the_same_text_is_said_in_the_language_of_the_call() -> None:
    """One sentence, two languages: the call's language decides the words."""
    text = "Meeting on 18 December at 3:30 PM for 25 people."
    assert say(text, "en") == (
        "Meeting on eighteenth December at three thirty PM for twenty-five people."
    )
    assert say(text, "hi") == ("Meeting on अठारह December at दोपहर साढ़े तीन बजे for पच्चीस people.")


# --- Clean text is unchanged -----------------------------------------------------------------


CLEAN = [
    ("en", "Hello, welcome to CallSathi. This is Simran. How can I help you today?"),
    ("en", "Sure, no problem. May I know your name, please?"),
    ("en", "I’m sorry, could you say that again?"),
    ("en", "That’s a well-known, call-handling task: booking and reminders."),
    ("hi", "नमस्ते, CallSathi में आपका स्वागत है। मैं सिमरन हूँ।"),
    ("hi", "जी, बिल्कुल। क्या मैं आपका नाम जान सकती हूँ?"),
    ("hi", "‘कल’ से मतलब परसों भी हो सकता है; आप कौन-सा दिन चाहेंगे?"),
    ("en", "  Leading and trailing spaces stay.  "),
    ("hi", ""),
    ("en", "   "),
]


@pytest.mark.parametrize(("language", "text"), CLEAN)
def test_clean_text_comes_out_unchanged(language: str, text: str) -> None:
    """Nothing to say differently: the exact same string comes back."""
    assert say(text, language) == text


def _spoken_yaml_lines() -> list[tuple[str, str]]:
    """Every fixed English and Hindi line in the three scenarios with no digits or placeholders."""
    lines: list[tuple[str, str]] = []

    def walk(node: object) -> None:
        """Collect en/hi strings."""
        if isinstance(node, dict):
            for key, value in node.items():
                if key in {"en", "hi"}:
                    for line in value if isinstance(value, list) else [value]:
                        if isinstance(line, str):
                            lines.append((key, line))
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for path in sorted(Path("config/scenarios").glob("*.yaml")):
        walk(yaml.safe_load(path.read_text(encoding="utf-8")))
    return [
        (language, line)
        for language, line in lines
        if not any(character.isdigit() for character in line)
        and "{" not in line
        and "assets/" not in line
        # sales and marketing are still Phase 17 placeholders; YOUR_PRODUCT is not a real line
        and "YOUR_" not in line
    ]


def test_every_clean_fixed_line_in_the_yaml_is_unchanged() -> None:
    """The scenario lines have no symbols to drop, so speech must not alter them."""
    lines = _spoken_yaml_lines()
    changed = [(language, line) for language, line in lines if say(line, language) != line]
    assert len(lines) > 300
    assert changed == []


# --- Streaming into the voice ----------------------------------------------------------------


async def _run_transform(chunks: list[object], **kwargs: object) -> list[object]:
    """Feed chunks through the transform and collect what the voice would receive."""
    language = kwargs.pop("language", lambda: "en")

    async def source() -> AsyncIterator[object]:
        """Yield the chunks as an LLM stream would."""
        for chunk in chunks:
            yield chunk

    transform = speech_text_transform(language, **kwargs)  # type: ignore[arg-type]
    return [chunk async for chunk in transform(source())]  # type: ignore[arg-type]


def test_numbers_split_across_tokens_are_joined_before_speaking() -> None:
    """LLM tokens cut "500" and a phone number in half; each sentence is rewritten whole."""
    chunks = ["We handle 5", "00 calls. Call 98765 ", "43210 to", "day.", " Thanks"]
    spoken = asyncio.run(_run_transform(chunks))
    assert "".join(map(str, spoken)) == (
        "We handle five hundred calls. Call nine eight seven six five, four three two one zero "
        "today. Thanks"
    )
    assert spoken[0] == "We handle five hundred calls. "


def test_p_m_and_list_numbers_are_not_sentence_ends() -> None:
    """A sentence is held until "p.m." or "Dr." is complete."""
    assert split_complete_sentences("Dr. Rao at 3 p.m. today. Next") == (
        "Dr. Rao at 3 p.m. today. ",
        "Next",
    )
    assert split_complete_sentences("No end yet") == ("", "No end yet")
    assert split_complete_sentences("पूरा हुआ। अगला") == ("पूरा हुआ। ", "अगला")


def test_the_language_is_read_for_each_sentence() -> None:
    """After a switch, the next sentence is said in the new language."""
    languages = iter(["en", "hi"])
    spoken = asyncio.run(
        _run_transform(["5 calls. ", "5 calls."], language=lambda: next(languages))
    )
    assert spoken == ["five calls. ", "पाँच calls."]


def test_the_call_s_booking_references_are_used() -> None:
    """The transform reads the references this call has given."""
    spoken = asyncio.run(
        _run_transform(["Reference 123456."], current_references=lambda: {"123456"})
    )
    assert spoken == ["Reference one two three, four five six."]


def test_non_text_chunks_pass_through_after_the_buffered_text() -> None:
    """Anything that is not text is not touched, and text before it is not held back."""
    marker = object()
    spoken = asyncio.run(_run_transform(["5 calls", marker, "now."]))
    assert spoken == ["five calls", marker, "now."]


def test_livekit_runs_the_transform_on_the_voice_input() -> None:
    """Through LiveKit's own transform runner, as AgentSession uses it."""

    async def scenario() -> str:
        """Run one reply through _apply_text_transforms."""

        async def source() -> AsyncIterator[str]:
            """The LLM's text."""
            for chunk in ["**Sure**, 500 ", "calls at 3:30 PM."]:
                yield chunk

        stream = _apply_text_transforms(source(), [speech_text_transform(lambda: "en")])
        return "".join([chunk async for chunk in stream])

    assert asyncio.run(scenario()) == "Sure, five hundred calls at three thirty PM."


def test_livekit_only_applies_tts_text_transforms_to_the_voice() -> None:
    """In 1.9.3 tts_text_transforms only reach TTS inference.

    The transcript and the history are built from the LLM's own text, so they keep its normal
    form. Fails if an upgrade changes where the transforms are used.
    """
    source = inspect.getsource(agent_activity)
    uses = [line.strip() for line in source.splitlines() if "tts_text_transforms" in line]
    assert uses
    assert all(
        line.startswith("text_transforms=self._session.options.tts_text_transforms")
        for line in uses
    )
    assert source.count("perform_tts_inference(") == len(uses)


# --- The call wiring -------------------------------------------------------------------------


def test_run_call_gives_the_session_the_speech_transform(tmp_path: Path) -> None:
    """The greeting reaches the voice prepared, while the history keeps the YAML line."""
    from tests.test_concurrent_calls import CALLERS, _one_call

    captured: dict[str, object] = {}

    async def scenario() -> dict[str, object]:
        """Run a short fake call and capture the session's options."""
        import tests.test_livekit_manager as fakes

        original = fakes.FakeSession.__init__

        def capture(self: object, **kwargs: object) -> None:
            """Keep the session options."""
            captured.update(kwargs)
            original(self, **kwargs)  # type: ignore[arg-type]

        fakes.FakeSession.__init__ = capture  # type: ignore[method-assign]
        try:
            return await _one_call(CALLERS[0], tmp_path)
        finally:
            fakes.FakeSession.__init__ = original  # type: ignore[method-assign]

    result = asyncio.run(scenario())

    transforms = captured["tts_text_transforms"]
    assert isinstance(transforms, list) and len(transforms) == 1
    history = result["record"]["conversation_history"]
    assert history[0]["content"] == SCENARIO.languages["en"].greeting
    assert all("five hundred" not in turn["content"] for turn in history)


# --- Voice settings --------------------------------------------------------------------------


def _captured_tts(monkeypatch: pytest.MonkeyPatch, language: str) -> dict[str, object]:
    """Build the voice with Sarvam replaced by a recorder."""
    captured: dict[str, object] = {}

    def fake_tts(**kwargs: object) -> object:
        """Record the options."""
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(tts_engine.sarvam, "TTS", fake_tts)
    tts_engine.build_tts(language, SCENARIO)
    return captured


@pytest.mark.parametrize("language", ["en", "hi"])
def test_the_voice_gets_the_yaml_pace(monkeypatch: pytest.MonkeyPatch, language: str) -> None:
    """The pace in the YAML reaches Sarvam (it was ignored before Phase 30)."""
    assert _captured_tts(monkeypatch, language)["pace"] == SCENARIO.languages[language].pace


def test_the_dictionary_id_is_passed_only_once_it_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With dict_id empty no dictionary is sent; once filled in, Sarvam gets it."""
    config = load_pronunciation()
    monkeypatch.setattr(
        tts_engine, "load_pronunciation", lambda: config.model_copy(update={"dict_id": None})
    )
    assert "dict_id" not in _captured_tts(monkeypatch, "en")
    monkeypatch.setattr(
        tts_engine,
        "load_pronunciation",
        lambda: config.model_copy(update={"dict_id": "p_5cb7faa6"}),
    )
    assert _captured_tts(monkeypatch, "hi")["dict_id"] == "p_5cb7faa6"


@pytest.mark.parametrize("pace", [0.4, 2.1])
def test_a_pace_bulbul_v4_flash_refuses_is_rejected_when_the_yaml_loads(pace: float) -> None:
    """0.5 to 2.0 only, so a bad value fails at startup rather than mid-call."""
    data = SCENARIO.model_dump()
    data["languages"]["en"]["pace"] = pace
    with pytest.raises(ValidationError):
        type(SCENARIO).model_validate(data)


# --- Pronunciation dictionary ----------------------------------------------------------------


def test_the_dictionary_file_covers_the_product_acronyms_and_names() -> None:
    """The product name, CRM and API in both languages, plus common Indian names."""
    config = load_pronunciation()
    for language in ("en-IN", "hi-IN"):
        entries = config.pronunciations[language]
        assert {"CallSathi", "CRM", "API"} <= set(entries)
        assert len(entries) <= 100
    assert len(config.pronunciations["hi-IN"]) >= 25
    assert config.sarvam_payload() == {"pronunciations": config.pronunciations}


def test_the_dictionary_file_is_checked(tmp_path: Path) -> None:
    """A malformed id, an unknown language or over 100 entries is refused."""
    bad_files = [
        {"dict_id": "dict-1", "pronunciations": {"en-IN": {"A": "B"}}},
        {"dict_id": None, "pronunciations": {"ta-IN": {"A": "B"}}},
        {"dict_id": None, "pronunciations": {"en-IN": {f"w{n}": "x" for n in range(101)}}},
        {"dict_id": None, "pronunciations": {"en-IN": {"CRM": " "}}},
    ]
    for number, data in enumerate(bad_files):
        path = tmp_path / f"bad{number}.yaml"
        path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
        with pytest.raises(ValidationError):
            load_pronunciation(path)


def test_the_upload_is_a_json_file_field() -> None:
    """Sarvam needs the multipart field "file" typed application/json, or it answers 400."""
    form = dictionary_form({"pronunciations": {"hi-IN": {"CRM": "सी आर एम"}}})
    ((options, headers, value),) = form._fields
    assert options["name"] == "file"
    assert headers["Content-Type"] == "application/json"
    assert "सी आर एम".encode() in value


# --- Pace and listener scripts ---------------------------------------------------------------


def test_words_per_minute_and_the_pace_suggestion() -> None:
    """Rate from words and seconds; the suggestion aims at 155 within 0.5 to 2.0."""
    assert words_per_minute(30, 12.0) == 150
    assert suggest_pace(1.0, 124.0) == 1.25
    assert suggest_pace(1.0, 155.0) == 1.0
    assert suggest_pace(1.0, 50.0) == 2.0
    assert suggest_pace(1.0, 400.0) == 0.5
    with pytest.raises(ValueError):
        words_per_minute(10, 0)


def test_there_are_ten_english_and_ten_hindi_samples() -> None:
    """Ten English replies for the pace, twenty in all for the listeners."""
    samples = load_samples()
    assert len(samples["en"]) == 10 and len(samples["hi"]) == 10


def test_the_scoring_sheet_has_a_row_per_reply_and_the_5_percent_rule() -> None:
    """Spoken text and word count per reply, three listeners, totals and the accent question."""
    samples = sample_list(load_samples())
    rows = scoring_rows(samples)
    assert len(rows) == 1 + 20 + 3
    assert rows[1][1] == "01_en.wav" and rows[11][1] == "11_hi.wav"
    assert rows[5][3] == prepare_for_speech(load_samples()["en"][4], "en")
    assert all(isinstance(row[4], int) and row[4] > 0 for row in rows[1:21])
    totals, percent, accent = rows[21], rows[22], rows[23]
    assert totals[4] == "=SUM(E2:E21)"
    assert [totals[6], totals[8], totals[10]] == ["=SUM(G2:G21)", "=SUM(I2:I21)", "=SUM(K2:K21)"]
    assert "5%" in str(percent[3]) and "G22" in str(percent[6])
    assert "Indian" in str(accent[3])
