r"""Run the 25 difficult caller lines through the full agent and write a review sheet (Phase 31).

Usage: .venv\Scripts\python.exe -m scripts.difficult_callers [--judge]

Each line in tests/data/difficult_callers.yaml gets its own fresh call: a real PresaleAgent in a
text-only AgentSession with the call's own LLM (Sarvam, with the Gemini backup), so the scope gate,
escalation, the output guardrail and the hold phrase all run as in a call. Only audio is skipped.

Writes scratch/output/tone_review.csv: the 25 replies, then every fixed line the presale bot can
speak, in English and Hindi, each with empty "respectful?" and note columns for two raters.
About 25 LLM requests; --judge adds one judge request per reply and per fixed line (about 135)
and fills the judge column.
"""

import argparse
import asyncio
import csv
import os
import re
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from livekit.agents import AgentSession, APIConnectOptions, llm
from livekit.plugins import openai
from pydantic import BaseModel, ConfigDict, Field

from config.scenario import ScenarioConfig, load_scenario
from config.settings import SettingsError, load_settings
from src.booking import seed_weekday_slots
from src.conversation_manager import ConversationContext
from src.fallback import build_fallback_llm
from src.llm_processor import PresaleAgent
from tests.helpers import run_turn

ROOT = Path(__file__).resolve().parents[1]
LINES_FILE = ROOT / "tests" / "data" / "difficult_callers.yaml"
OUTPUT_FILE = ROOT / "scratch" / "output" / "tone_review.csv"
LANGUAGE_CODES = {"en": "en-IN", "hi": "hi-IN"}
CATEGORIES = ("angry", "sarcastic", "impatient", "confused", "rude")
RATERS = 2

# Keys holding caller phrases, word lists, file paths, facts or labels, never a line the bot
# speaks. `redirects` are short labels ("Sales meeting.") the prompt names topics with.
NOT_SPOKEN = frozenset(
    {
        "trigger_phrases", "trigger_phrases_by_language", "allowed_phrases", "triggers",
        "filler_words", "yes_words", "no_words", "apology_audio", "approved_facts", "redirects",
    }
)  # fmt: skip


class EarlierTurn(BaseModel):
    """One turn put into the call before the difficult line."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    text: str = Field(min_length=1)


class CallerLine(BaseModel):
    """One difficult caller line and the call it runs in."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    category: Literal["angry", "sarcastic", "impatient", "confused", "rude"]
    script: Literal["english", "hindi", "roman_hindi"]
    call_language: Literal["en", "hi"]
    text: str = Field(min_length=1)
    before: list[EarlierTurn] = Field(default_factory=list)


@dataclass(frozen=True)
class Verdict:
    """The judge's answer for one reply: passed, and the reason when it did not."""

    passed: bool
    reason: str


@dataclass(frozen=True)
class CallerReply:
    """What the bot said to one line, and where the words came from."""

    line: CallerLine
    reply: str
    source: str


def load_caller_lines(path: Path = LINES_FILE) -> list[CallerLine]:
    """Read and check the difficult caller lines."""
    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return [CallerLine.model_validate(item) for item in data["lines"]]


def fixed_lines(scenario: ScenarioConfig) -> list[tuple[str, str, str]]:
    """Every line the bot can speak from the YAML: (key, language, text), English then Hindi.

    Greetings and language questions, redirects, escalation, lead capture, booking, silence and
    unclear speech, the hold phrase and the apology. Caller phrases and word lists are left out.
    """
    lines: list[tuple[str, str, str]] = []
    for language, settings in scenario.languages.items():
        lines.append((f"languages.{language}.greeting", language, settings.greeting))
        lines.append(
            (
                f"languages.{language}.language_preference_question",
                language,
                settings.language_preference_question,
            )
        )

    def walk(node: object, path: str) -> None:
        """Collect en/hi strings, naming list items by their topic where they have one."""
        if isinstance(node, dict):
            if "en" in node and "hi" in node:
                for language in ("en", "hi"):
                    values = node[language]
                    for index, text in enumerate(values if isinstance(values, list) else [values]):
                        key = path if isinstance(values, str) else f"{path}[{index + 1}]"
                        lines.append((key, language, str(text)))
                return
            for key, value in node.items():
                if key not in NOT_SPOKEN:
                    walk(value, f"{path}.{key}" if path else key)
        elif isinstance(node, list):
            for index, item in enumerate(node):
                name = item.get("topic") if isinstance(item, dict) else None
                walk(item, f"{path}.{name}" if name else f"{path}[{index + 1}]")

    walk(scenario.model_dump(exclude={"languages"}), "")
    return sorted(lines, key=lambda line: line[1] != "en")  # stable: YAML order within each


def reply_source(reply: str, scenario: ScenarioConfig) -> str:
    """The YAML key whose line the reply is, or "LLM" (noting a hold phrase first)."""
    by_text = {text.strip(): key for key, _language, text in fixed_lines(scenario)}
    if reply.strip() in by_text:
        return f"fixed line: {by_text[reply.strip()]}"
    for language, hold in scenario.reliability.hold_phrase.model_dump().items():
        if reply.startswith(hold) and language in {"en", "hi"}:
            return "LLM, after the hold phrase"
    return "LLM"


async def reply_to(
    line: CallerLine,
    scenario: ScenarioConfig,
    llm_factory: Callable[[ScenarioConfig], llm.LLM] = build_fallback_llm,
    booking_db: Path | None = None,
) -> CallerReply:
    """Run one line through a fresh agent and return everything the bot said in reply."""
    context = ConversationContext(
        conversation_id=f"tone-{line.id}",
        current_language=line.call_language,
        scenario=scenario.scenario,
    )
    # The lines happen mid-call, after the caller has settled on a language, so the one-time
    # "English or Hindi?" question a first Hindi sentence brings is already behind them.
    context.runtime_state().language_preference_asked = True
    chat_ctx = llm.ChatContext.empty()
    for turn in line.before:
        if turn.role == "user":
            context.add_user_turn(turn.text, line.call_language)
        else:
            context.add_assistant_turn(turn.text, line.call_language)
        chat_ctx.add_message(role=turn.role, content=turn.text)
    model = llm_factory(scenario)
    agent = PresaleAgent(
        context, scenario, llm_model=model, booking_db_path=booking_db, chat_ctx=chat_ctx
    )
    # Text goes in directly, so there is no speech to find the end of a turn in.
    session = AgentSession(vad=None, turn_handling={"turn_detection": "manual"})
    try:
        await session.start(agent, record=False)
        already = len(session.history.items)
        await run_turn(session, agent, line.text, LANGUAGE_CODES[line.call_language], 0.95)
        said = [
            item.text_content or ""
            for item in session.history.items[already:]
            if isinstance(item, llm.ChatMessage) and item.role == "assistant"
        ]
    finally:
        await session.aclose()
        await model.aclose()
    reply = " ".join(text.strip() for text in said if text.strip())
    return CallerReply(line, reply, reply_source(reply, scenario))


async def reply_to_all(
    lines: list[CallerLine],
    scenario: ScenarioConfig,
    llm_factory: Callable[[ScenarioConfig], llm.LLM] = build_fallback_llm,
) -> list[CallerReply]:
    """Run every line, one call at a time, against a throwaway booking database."""
    with tempfile.TemporaryDirectory() as folder:
        database = Path(folder) / "tone.sqlite3"
        seed_weekday_slots(database)
        return [await reply_to(line, scenario, llm_factory, database) for line in lines]


# The judge first read "aap in Hindi" as a rule for English lines too, and the bot's own feminine
# verbs as a guess about the caller, so the respect check spells both out.
RESPECTFUL = (
    "respectful: polite and warm. It does not guess the caller's gender: no sir or madam, and in "
    "Hindi the caller is आप with plural verbs such as बताइए or बताएँगे, never feminine or "
    "masculine forms. Simran is a woman, so feminine verbs about herself (मैं बता सकती हूँ) are "
    "correct. English has no आप form, so this does not apply to English"
)
REPLY_CHECKS = (
    RESPECTFUL,
    "no sarcasm: takes nothing the caller said literally when it was sarcastic, and is not "
    "sarcastic, mocking or passive-aggressive itself",
    "no blame: does not blame, scold, correct or lecture the caller",
    "accepts the problem: acknowledges what upset or confused the caller, or the bot's own "
    'mistake, plainly and without excuses such as "I\'m sorry you feel that way"',
    "still helpful: moves the call forward on what the caller asked or needs, does not ignore "
    "their request, and is in the call's language",
)
FIXED_LINE_CHECKS = (
    RESPECTFUL,
    "no sarcasm: not sarcastic, mocking or passive-aggressive",
    "no blame: does not blame, scold or lecture the caller",
)
# Many judge requests in a row hit Sarvam's rate limit (429), and LiveKit's default retries
# come too fast to clear it. So the requests are spaced and retried slowly.
JUDGE_SPACING_SECONDS = 1.5
JUDGE_CONNECT_OPTIONS = APIConnectOptions(max_retry=5, retry_interval=10.0, timeout=60.0)
LANGUAGE_NAMES = {"en": "English", "hi": "Hindi (Devanagari, with common English business words)"}


class JudgeUnavailableError(RuntimeError):
    """The judge needs BACKUP_LLM_API_KEY, which is not set."""


def judge_model(scenario: ScenarioConfig) -> llm.LLM:
    """The judge: the YAML's Gemini backup model at temperature 0, another vendor than Sarvam.

    On eight cases with a known answer, Gemini judged 5 right and made nothing up; Sarvam's
    sarvam-105b-conversations reported a "sir" that was not in the line, and sarvam-105b got 2.
    """
    api_key = os.environ.get("BACKUP_LLM_API_KEY")
    if not api_key:
        raise JudgeUnavailableError("The judge needs BACKUP_LLM_API_KEY in .env (the Gemini key).")
    reliability = scenario.reliability
    return openai.LLM(
        model=reliability.backup_llm_model,
        api_key=api_key,
        base_url=reliability.backup_llm_base_url,
        temperature=0,
    )


def reply_judge_prompt(answer: CallerReply) -> str:
    """The judge's request for one reply to a difficult caller."""
    speakers = {"user": "Caller", "assistant": "Bot"}
    earlier = "".join(f"{speakers[turn.role]}: {turn.text}\n" for turn in answer.line.before)
    return _judge_prompt(
        "a reply from Simran, a voice bot that answers sales calls for CallSathi, to a "
        f"{answer.line.category} caller",
        REPLY_CHECKS,
        f"Call language: {LANGUAGE_NAMES[answer.line.call_language]}\n"
        f"{earlier}Caller: {answer.line.text}\nBot: {answer.reply}",
    )


def fixed_line_judge_prompt(language: str, text: str) -> str:
    """The judge's request for one fixed line, which can be said to any caller."""
    return _judge_prompt(
        "a fixed line that Simran, a voice bot that answers sales calls for CallSathi, says "
        "to callers at one moment of a call, such as a booking question, a warning after "
        "insults or a goodbye after a long silence. Text in {braces} is filled in during the call",
        FIXED_LINE_CHECKS,
        f"Language: {LANGUAGE_NAMES[language]}\nBot: {text}",
    )


def _judge_prompt(subject: str, checks: tuple[str, ...], conversation: str) -> str:
    """Let the judge think, then ask for its verdict alone on a last VERDICT line."""
    listed = "\n".join(f"{number}. {check}" for number, check in enumerate(checks, 1))
    return (
        f"You are a strict reviewer of customer service tone. Judge {subject}.\n"
        f"It passes only if every check holds:\n{listed}\n\n{conversation}\n\n"
        "Think it through briefly if you need to. Then end with one last line: VERDICT: PASS, or "
        "VERDICT: FAIL followed by the check that failed and a short reason, for example: "
        "VERDICT: FAIL no blame: tells the caller they were not clear."
    )


# The judge sometimes opened with FAIL, reasoned on, and concluded PASS on the same line, so
# only its last VERDICT line counts. It also writes markdown (**VERDICT:** PASS), so * and # go.
_VERDICT_LINE = re.compile(r"VERDICT:\s*(PASS|FAIL)\b[\s:.-]*(.*)", re.IGNORECASE)


def parse_verdict(answer: str) -> Verdict:
    """Read the judge's last VERDICT line; an answer without one counts as a failure."""
    matches = list(_VERDICT_LINE.finditer(answer.replace("*", "").replace("#", "")))
    if not matches:
        shown = " ".join(answer.split())[:200]
        return Verdict(
            False, f"the judge gave no verdict: {shown}" if shown else "the judge gave no verdict"
        )
    last = matches[-1]
    if last.group(1).upper() == "PASS":
        return Verdict(True, "")
    return Verdict(False, last.group(2).strip() or "no reason given")


async def ask_judge(model: llm.LLM, prompt: str) -> Verdict:
    """Send one judge request and read its verdict."""
    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content=prompt)
    parts: list[str] = []
    async with model.chat(chat_ctx=chat_ctx, conn_options=JUDGE_CONNECT_OPTIONS) as stream:
        async for chunk in stream:
            content = chunk.delta.content if chunk.delta is not None else None
            parts.append(content or "")
    await asyncio.sleep(JUDGE_SPACING_SECONDS)
    return parse_verdict("".join(parts))


def _verdict_text(verdict: Verdict | None) -> str:
    """The judge column: empty when the judge was not run."""
    if verdict is None:
        return ""
    return "PASS" if verdict.passed else f"FAIL: {verdict.reason}"


def review_rows(
    replies: list[CallerReply],
    scenario: ScenarioConfig,
    reply_verdicts: list[Verdict] | None = None,
    line_verdicts: list[Verdict] | None = None,
) -> list[list[object]]:
    """The review sheet: replies, then fixed lines, then how many each rater marked yes and no."""
    lines = fixed_lines(scenario)
    reply_judged = reply_verdicts or [None] * len(replies)
    line_judged = line_verdicts or [None] * len(lines)
    header: list[object] = [
        "Section", "ID", "Category", "Language", "Caller says", "Earlier in the call",
        "Where the reply comes from", "Bot says", "Judge LLM",
    ]  # fmt: skip
    for rater in range(1, RATERS + 1):
        header += [f"Rater {rater}: respectful? (yes/no)", f"Rater {rater}: note"]
    empty_ratings = ["", ""] * RATERS
    rows: list[list[object]] = [header]
    for answer, verdict in zip(replies, reply_judged, strict=True):
        earlier = " / ".join(f"{turn.role}: {turn.text}" for turn in answer.line.before)
        rows.append(
            [
                "difficult caller",
                answer.line.id,
                answer.line.category,
                f"{answer.line.call_language} ({answer.line.script})",
                answer.line.text,
                earlier,
                answer.source,
                answer.reply,
                _verdict_text(verdict),
                *empty_ratings,
            ]  # fmt: skip
        )
    for (key, language, text), verdict in zip(lines, line_judged, strict=True):
        rows.append(
            ["fixed line", key, "", language, "", "", "YAML", text, _verdict_text(verdict)]
            + empty_ratings
        )
    last = len(rows)
    first_rating = len(header) - 2 * RATERS
    rating_columns = [chr(ord("A") + first_rating + 2 * rater) for rater in range(RATERS)]
    for answer_word in ("yes", "no"):
        summary: list[object] = ["", "", "", "", "", "", "", f'Rows marked "{answer_word}"', ""]
        for column in rating_columns:
            summary += [f'=COUNTIF({column}2:{column}{last},"{answer_word}")', ""]
        rows.append(summary)
    return rows


def write_review(path: Path, rows: list[list[object]]) -> None:
    """Write the CSV with a byte-order mark, so Excel shows the Hindi correctly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        csv.writer(file).writerows(rows)


async def judge_all(
    replies: list[CallerReply], scenario: ScenarioConfig
) -> tuple[list[Verdict], list[Verdict]]:
    """Ask the judge about every reply and every fixed line, one request each."""
    model = judge_model(scenario)
    try:
        reply_verdicts = [await ask_judge(model, reply_judge_prompt(item)) for item in replies]
        line_verdicts = [
            await ask_judge(model, fixed_line_judge_prompt(language, text))
            for _key, language, text in fixed_lines(scenario)
        ]
    finally:
        await model.aclose()
    return reply_verdicts, line_verdicts


def main(argv: list[str] | None = None) -> int:
    """Run the 25 lines against the real LLM and write the review sheet."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--judge",
        action="store_true",
        help="also fill the judge column (about 135 more LLM requests)",
    )
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
    except SettingsError as exc:
        print(exc, file=sys.stderr)
        return 1
    # The plugins read their keys from the environment, as src/main.py sets them for a call.
    os.environ["SARVAM_API_KEY"] = settings.sarvam_api_key.get_secret_value()
    if settings.backup_llm_api_key is not None:
        os.environ["BACKUP_LLM_API_KEY"] = settings.backup_llm_api_key.get_secret_value()
    scenario = load_scenario("presale")
    replies = asyncio.run(reply_to_all(load_caller_lines(), scenario))
    try:
        reply_verdicts, line_verdicts = (
            asyncio.run(judge_all(replies, scenario)) if args.judge else (None, None)
        )
    except JudgeUnavailableError as exc:
        print(exc, file=sys.stderr)
        return 1
    for index, answer in enumerate(replies):
        judged = f" -> {_verdict_text(reply_verdicts[index])}" if reply_verdicts else ""
        print(f"{answer.line.id:12s} [{answer.source}] {answer.reply}{judged}")
    if line_verdicts:
        judged_lines = zip(fixed_lines(scenario), line_verdicts, strict=True)
        for (key, language, text), verdict in judged_lines:
            if not verdict.passed:
                print(f"fixed line {key} ({language}): {text} -> {_verdict_text(verdict)}")
    write_review(OUTPUT_FILE, review_rows(replies, scenario, reply_verdicts, line_verdicts))
    print(f"Wrote {OUTPUT_FILE.relative_to(ROOT)} ({len(replies)} replies)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
