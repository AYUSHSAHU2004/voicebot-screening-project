"""Phase 31: difficult callers run through the full agent, and the judge that checks the tone."""

import asyncio
import csv
from pathlib import Path

import pytest
from livekit.agents import llm

from config.scenario import load_scenario
from config.settings import load_settings
from scripts import difficult_callers as tone
from scripts.difficult_callers import CallerLine, CallerReply, Verdict
from tests.test_backup_providers import ScriptedLLM


class RecordingLLM(ScriptedLLM):
    """A scripted model that also keeps the messages of each request it gets."""

    def __init__(self, reply: str) -> None:
        """Create the model with its fixed reply."""
        super().__init__("recording", reply)
        self.requests: list[list[tuple[str, str]]] = []

    def chat(self, *, chat_ctx: llm.ChatContext, **kwargs: object):  # type: ignore[override]
        """Keep the request's messages, then answer as the scripted model does."""
        self.requests.append(
            [(message.role, message.text_content or "") for message in chat_ctx.messages()]
        )
        return super().chat(chat_ctx=chat_ctx, **kwargs)  # type: ignore[arg-type]


def _line(**fields: object) -> CallerLine:
    """A caller line with test defaults."""
    values: dict[object, object] = {
        "id": "test-1",
        "category": "angry",
        "script": "english",
        "call_language": "en",
        "text": "This is taking forever.",
    }
    values.update(fields)
    return CallerLine.model_validate(values)


# --- The 25 lines ----------------------------------------------------------------------------


def test_twenty_five_lines_five_of_each_kind_in_every_script() -> None:
    """25 lines: five per kind, with English, Hindi and Roman Hindi all used."""
    lines = tone.load_caller_lines()

    assert len(lines) == 25
    assert len({line.id for line in lines}) == 25
    for category in tone.CATEGORIES:
        assert sum(line.category == category for line in lines) == 5
    for script in ("english", "hindi", "roman_hindi"):
        assert sum(line.script == script for line in lines) >= 5
    assert {line.call_language for line in lines if line.script != "english"} == {"hi"}


def test_some_lines_follow_a_mistake_by_the_bot() -> None:
    """At least three lines answer the bot asking again for something the caller gave."""
    after_mistake = [line for line in tone.load_caller_lines() if line.before]

    assert len(after_mistake) >= 3
    assert {line.call_language for line in after_mistake} == {"en", "hi"}
    for line in after_mistake:
        assert [turn.role for turn in line.before][-1] == "assistant"
    assert any("already told you" in line.text for line in after_mistake)


def test_scripts_match_the_text() -> None:
    """Hindi lines are in Devanagari; English and Roman Hindi lines are not."""
    for line in tone.load_caller_lines():
        has_devanagari = any("ऀ" <= character <= "ॿ" for character in line.text)
        assert has_devanagari == (line.script == "hindi"), line.id


def test_a_line_with_an_unknown_kind_is_refused() -> None:
    """The file is checked on load."""
    with pytest.raises(ValueError):
        _line(category="polite")


# --- Fixed lines -----------------------------------------------------------------------------


def test_fixed_lines_cover_every_kind_of_line_in_both_languages() -> None:
    """Greeting, redirects, escalation, booking, silence, hold and apology lines all listed."""
    scenario = load_scenario("presale")
    lines = tone.fixed_lines(scenario)
    keys = {key for key, _language, _text in lines}

    english = [key.replace(".en.", ".") for key, language, _text in lines if language == "en"]
    hindi = [key.replace(".hi.", ".") for key, language, _text in lines if language == "hi"]
    assert english == hindi
    for expected in (
        "languages.en.greeting",
        "output_guardrail_redirect",
        "out_of_scope.pricing.redirect_options[1]",
        "escalation.lines.calm",
        "escalation.lines.warning",
        "escalation.lines.goodbye",
        "caller_handling.silence_prompts[2]",
        "caller_handling.silence_goodbye",
        "caller_handling.unclear_repeat",
        "booking.prompts.database_error",
        "reliability.hold_phrase",
        "reliability.apology",
    ):
        assert expected in keys or expected.replace(".en.", ".hi.") in keys, expected
    assert lines[0][1] == "en" and lines[-1][1] == "hi"
    texts = {text for _key, _language, text in lines}
    assert scenario.escalation.lines.calm.hi in texts
    assert all(
        option in texts
        for topic in scenario.out_of_scope
        for option in topic.redirect_options["hi"]
    )


def test_fixed_lines_leave_out_what_the_caller_says_and_labels() -> None:
    """Trigger phrases, word lists and the short redirect labels are not lines the bot says."""
    scenario = load_scenario("presale")
    keys = [key for key, _language, _text in tone.fixed_lines(scenario)]
    texts = {text for _key, _language, text in tone.fixed_lines(scenario)}

    assert not any("trigger" in key or "words" in key or key.endswith(".redirects") for key in keys)
    assert scenario.out_of_scope[0].redirects["en"] not in texts
    assert scenario.caller_handling.filler_words.en[0] not in texts


# --- Running a line through the agent --------------------------------------------------------


def test_a_line_goes_through_the_agent_to_the_llm() -> None:
    """An ordinary line reaches the call's LLM, with the earlier turns and the language rule."""
    scenario = load_scenario("presale")
    model = RecordingLLM("I understand, and I'm sorry. How can I help?")
    line = _line(
        before=[
            {"role": "user", "text": "We have 12 people."},
            {"role": "assistant", "text": "How many people are on your team?"},
        ],
        text="I already told you that.",
    )

    answer = asyncio.run(tone.reply_to_all([line], scenario, lambda _scenario: model))[0]

    assert answer.reply == "I understand, and I'm sorry. How can I help?"
    assert answer.source == "LLM"
    sent = model.requests[0]
    assert ("user", "We have 12 people.") in sent
    assert ("assistant", "How many people are on your team?") in sent
    assert sent[-1] == ("user", "I already told you that.") or ("user", line.text) in sent
    assert any(role == "system" and "Reply only in English." in text for role, text in sent)


def test_a_hindi_line_mid_call_gets_no_language_question() -> None:
    """The one-time "English or Hindi?" question is behind a mid-call caller."""
    scenario = load_scenario("presale")
    model = RecordingLLM("जी, मैं समझ सकती हूँ।")
    line = _line(script="hindi", call_language="hi", text="मुझे बहुत गुस्सा आ रहा है।")

    answer = asyncio.run(tone.reply_to_all([line], scenario, lambda _scenario: model))[0]

    assert answer.reply == "जी, मैं समझ सकती हूँ।"
    assert any(
        role == "system" and "Reply only in Hindi" in text for role, text in model.requests[0]
    )


def test_an_abusive_line_gets_the_calm_fixed_line_without_the_llm() -> None:
    """The full agent runs: abuse is answered by the YAML calm line, named as its source."""
    scenario = load_scenario("presale")
    model = RecordingLLM("should not be used")
    line = _line(category="rude", text="You are stupid.")

    answer = asyncio.run(tone.reply_to_all([line], scenario, lambda _scenario: model))[0]

    assert answer.reply == scenario.escalation.lines.calm.en
    assert answer.source == "fixed line: escalation.lines.calm"
    assert model.requests == []


def test_reply_source_names_the_hold_phrase() -> None:
    """A reply that starts with the hold phrase is still the LLM's."""
    scenario = load_scenario("presale")

    source = tone.reply_source(f"{scenario.reliability.hold_phrase.en} Sure.", scenario)

    assert source == "LLM, after the hold phrase"


# --- The review sheet ------------------------------------------------------------------------


def test_review_sheet_has_replies_then_fixed_lines_with_empty_ratings(tmp_path: Path) -> None:
    """25 replies, every fixed line, two raters' empty columns, and yes/no counts."""
    scenario = load_scenario("presale")
    lines = tone.load_caller_lines()
    replies = [CallerReply(line, f"reply {index}", "LLM") for index, line in enumerate(lines)]
    path = tmp_path / "review.csv"

    tone.write_review(path, tone.review_rows(replies, scenario))
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))

    header = rows[0]
    assert header[-4:] == [
        "Rater 1: respectful? (yes/no)",
        "Rater 1: note",
        "Rater 2: respectful? (yes/no)",
        "Rater 2: note",
    ]
    body = rows[1:-2]
    assert [row[0] for row in body].count("difficult caller") == 25
    assert [row[0] for row in body].count("fixed line") == len(tone.fixed_lines(scenario))
    assert all(row[-4:] == ["", "", "", ""] for row in body)
    assert all(row[header.index("Judge LLM")] == "" for row in body)
    assert rows[1][header.index("Caller says")] == lines[0].text
    last = len(rows) - 2
    assert rows[-2][header.index("Rater 1: respectful? (yes/no)")] == f'=COUNTIF(J2:J{last},"yes")'
    assert rows[-1][header.index("Rater 2: respectful? (yes/no)")] == f'=COUNTIF(L2:L{last},"no")'


def test_review_sheet_shows_the_judge_when_it_ran() -> None:
    """With verdicts, the judge column says PASS or FAIL with the reason."""
    scenario = load_scenario("presale")
    replies = [CallerReply(_line(), "Sorry about that.", "LLM")]
    line_verdicts = [Verdict(True, "")] * len(tone.fixed_lines(scenario))

    rows = tone.review_rows(
        replies, scenario, [Verdict(False, "no blame: scolds the caller")], line_verdicts
    )

    judge = rows[0].index("Judge LLM")
    assert rows[1][judge] == "FAIL: no blame: scolds the caller"
    assert rows[2][judge] == "PASS"


# --- The judge -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("VERDICT: PASS", Verdict(True, "")),
        ("All checks hold.\nVERDICT: pass", Verdict(True, "")),
        (
            "VERDICT: FAIL no blame: tells the caller to listen",
            Verdict(False, "no blame: tells the caller to listen"),
        ),
        (
            "It says sir.\nVERDICT: FAIL: respectful: calls the caller sir",
            Verdict(False, "respectful: calls the caller sir"),
        ),
        # The judge changed its mind: only the last verdict counts.
        (
            "VERDICT: FAIL respectful: hmm, wait. The verbs are hers.\nVERDICT: PASS",
            Verdict(True, ""),
        ),
        (
            "VERDICT: PASS. On reflection:\nVERDICT: FAIL no blame: scolds",
            Verdict(False, "no blame: scolds"),
        ),
        ("VERDICT: FAIL", Verdict(False, "no reason given")),
        ("**Analysis:** fine.\n\n**VERDICT:** PASS", Verdict(True, "")),
        ("### VERDICT: **FAIL** no blame: scolds", Verdict(False, "no blame: scolds")),
        ("", Verdict(False, "the judge gave no verdict")),
        ("PASS", Verdict(False, "the judge gave no verdict: PASS")),
        ("I think it is fine", Verdict(False, "the judge gave no verdict: I think it is fine")),
    ],
)
def test_parse_verdict(answer: str, expected: Verdict) -> None:
    """Only the last VERDICT line counts; an answer without one is a failure."""
    assert tone.parse_verdict(answer) == expected


def test_reply_judge_prompt_has_the_five_checks_the_call_and_the_mistake() -> None:
    """The judge sees every check, the call language, the earlier turns and the reply."""
    line = _line(
        call_language="hi",
        script="roman_hindi",
        text="Maine pehle hi bataya.",
        before=[
            {"role": "user", "text": "Dental clinic."},
            {"role": "assistant", "text": "आप किस तरह का business चलाते हैं?"},
        ],
    )

    prompt = tone.reply_judge_prompt(CallerReply(line, "माफ़ कीजिए।", "LLM"))

    for check in ("respectful", "no sarcasm", "no blame", "accepts the problem", "still helpful"):
        assert check in prompt
    assert "Call language: Hindi" in prompt
    assert "Caller: Dental clinic.\nBot: आप किस तरह का business चलाते हैं?\n" in prompt
    assert "Caller: Maine pehle hi bataya.\nBot: माफ़ कीजिए।" in prompt
    assert "angry caller" in prompt
    assert prompt.rstrip().endswith("VERDICT: FAIL no blame: tells the caller they were not clear.")


def test_fixed_line_judge_prompt_skips_checks_that_need_a_caller() -> None:
    """A fixed line is said to anyone, so it is judged on respect, sarcasm and blame only."""
    prompt = tone.fixed_line_judge_prompt("en", "Please speak respectfully so we can continue.")

    for check in ("respectful", "no sarcasm", "no blame"):
        assert check in prompt
    assert "accepts the problem" not in prompt and "still helpful" not in prompt
    assert "{braces}" in prompt


def test_judge_is_another_vendor_at_temperature_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """The judge is the YAML's Gemini model, not Sarvam, so it does not mark its own work."""
    scenario = load_scenario("presale")
    monkeypatch.setenv("BACKUP_LLM_API_KEY", "test-key")

    model = tone.judge_model(scenario)

    assert model.model == scenario.reliability.backup_llm_model
    assert model.provider != "sarvam"
    assert model._opts.temperature == 0


def test_judge_without_its_key_says_what_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """No Gemini key: a clear error naming the setting, not a failure deep in a request."""
    monkeypatch.delenv("BACKUP_LLM_API_KEY", raising=False)

    with pytest.raises(tone.JudgeUnavailableError, match="BACKUP_LLM_API_KEY"):
        tone.judge_model(load_scenario("presale"))


# --- Live: the judge LLM ---------------------------------------------------------------------


def _use_live_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the plugins their keys from the settings, as a call does; the judge needs Gemini's."""
    settings = load_settings()
    monkeypatch.setenv("SARVAM_API_KEY", settings.sarvam_api_key.get_secret_value())
    if settings.backup_llm_api_key is None:
        pytest.fail("The judge needs BACKUP_LLM_API_KEY in .env (the Gemini key).")
    monkeypatch.setenv("BACKUP_LLM_API_KEY", settings.backup_llm_api_key.get_secret_value())


@pytest.mark.live
def test_live_judge_passes_every_reply_to_a_difficult_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 25 lines through the full agent; the judge passes every reply on all five checks."""
    _use_live_keys(monkeypatch)
    scenario = load_scenario("presale")

    async def run() -> list[tuple[CallerReply, Verdict]]:
        """Get the 25 replies, then judge each."""
        replies = await tone.reply_to_all(tone.load_caller_lines(), scenario)
        model = tone.judge_model(scenario)
        try:
            return [
                (item, await tone.ask_judge(model, tone.reply_judge_prompt(item)))
                for item in replies
            ]
        finally:
            await model.aclose()

    failures = [
        f"{item.line.id}: {item.line.text!r} -> {item.reply!r} ({item.source}): {verdict.reason}"
        for item, verdict in asyncio.run(run())
        if not verdict.passed
    ]

    assert not failures, "Judge rejected:\n" + "\n".join(failures)


@pytest.mark.live
def test_live_judge_passes_every_fixed_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every fixed line in both languages: respectful, no sarcasm, no blame."""
    _use_live_keys(monkeypatch)
    scenario = load_scenario("presale")
    lines = tone.fixed_lines(scenario)

    async def run() -> list[Verdict]:
        """Judge each line."""
        model = tone.judge_model(scenario)
        try:
            return [
                await tone.ask_judge(model, tone.fixed_line_judge_prompt(language, text))
                for _key, language, text in lines
            ]
        finally:
            await model.aclose()

    failures = [
        f"{key} ({language}): {text!r}: {verdict.reason}"
        for (key, language, text), verdict in zip(lines, asyncio.run(run()), strict=True)
        if not verdict.passed
    ]

    assert not failures, "Judge rejected:\n" + "\n".join(failures)
