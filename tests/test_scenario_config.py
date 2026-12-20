"""Tests for scenario YAML loading and startup validation."""

import asyncio
import os
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from livekit.agents import AgentSession, llm

from config.scenario import CONFIG_DIR, ScenarioConfig, ScenarioConfigError, load_scenario
from config.settings import load_settings
from src import main as main_module
from src.conversation_manager import ConversationContext
from src.fallback import build_fallback_llm
from src.llm_processor import PresaleAgent, build_system_prompt
from src.main import main
from tests.helpers import run_turn
from tests.test_backup_providers import ScriptedLLM

SCENARIO_FILES = Path(__file__).resolve().parents[1] / "config" / "scenarios"
CONFIG_ONLY_SCENARIOS = ["sales", "marketing"]


@pytest.fixture(autouse=True)
def scenario_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep scenario selection independent from the user's environment."""
    monkeypatch.delenv("SCENARIO", raising=False)


@pytest.mark.parametrize("scenario", ["presale", "sales", "marketing"])
def test_all_scenario_files_load(scenario: str) -> None:
    """Each committed scenario file validates and resolves its prompt file."""
    config = load_scenario(scenario)
    assert config.scenario == scenario
    assert config.turn_handling.turn_detection == "stt"
    assert config.turn_handling.endpointing.mode == "fixed"
    assert config.turn_handling.endpointing.min_delay == 0.25
    assert config.turn_handling.endpointing.max_delay == 2.0
    assert config.turn_handling.interruption.enabled is True
    assert config.turn_handling.interruption.mode == "vad"
    assert config.turn_handling.interruption.min_words == 1
    assert config.turn_handling.interruption.false_interruption_timeout == 1.5
    assert config.turn_handling.interruption.resume_false_interruption is True
    assert config.turn_handling.preemptive_generation.enabled is False
    assert config.language_detection.confidence_threshold == 0.8
    assert config.language_detection.minimum_word_count == 3
    english_question = config.languages["en"].language_preference_question
    assert "English" in english_question and "Hindi" in english_question
    hindi_question = config.languages["hi"].language_preference_question
    assert "English" in hindi_question and "Hindi" in hindi_question
    assert "\u0906\u092a" in hindi_question


@pytest.mark.parametrize("scenario", ["presale", "sales", "marketing"])
def test_hindi_yaml_lines_use_polite_pronouns(scenario: str) -> None:
    """All configured Hindi lines avoid informal second-person pronouns."""
    raw = yaml.safe_load((SCENARIO_FILES / f"{scenario}_config.yaml").read_text(encoding="utf-8"))
    hindi_lines = [topic["redirects"]["hi"] for topic in raw["out_of_scope"]]
    hindi_lines.append(raw["languages"]["hi"]["greeting"])
    caller_handling = raw["caller_handling"]
    hindi_lines.extend(line["hi"] for line in caller_handling["silence_prompts"])
    for key in ("silence_goodbye", "unclear_repeat", "other_language_offer"):
        hindi_lines.append(caller_handling[key]["hi"])
    roman_informal = re.compile(r"(?<![A-Za-z])(?:tum|tu)(?![A-Za-z])", re.IGNORECASE)
    devanagari_informal = re.compile(r"(?<![\u0900-\u097F])(?:तुम|तू)(?![\u0900-\u097F])")

    for line in hindi_lines:
        assert roman_informal.search(line) is None
        assert devanagari_informal.search(line) is None


def test_defaults_to_presale() -> None:
    """Presale is selected when SCENARIO is unset."""
    assert load_scenario().scenario == "presale"


def test_reads_scenario_environment_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    """The SCENARIO environment variable selects its corresponding config."""
    monkeypatch.setenv("SCENARIO", "sales")
    assert load_scenario().scenario == "sales"


def test_startup_loads_scenario(monkeypatch: pytest.MonkeyPatch) -> None:
    """The application entry point validates scenario configuration on startup."""
    monkeypatch.setenv("SCENARIO", "unknown")
    with pytest.raises(ScenarioConfigError, match="unknown_config.yaml.*scenario"):
        main()


def test_startup_exports_loaded_livekit_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """The existing settings loader supplies LiveKit's required environment variables."""
    monkeypatch.setattr(main_module, "load_scenario", lambda: None)
    monkeypatch.setattr(
        main_module,
        "load_settings",
        lambda: SimpleNamespace(
            livekit_url="wss://example.livekit.cloud",
            livekit_api_key=SimpleNamespace(get_secret_value=lambda: "fake-key"),
            livekit_api_secret=SimpleNamespace(get_secret_value=lambda: "fake-secret"),
            sarvam_api_key=SimpleNamespace(get_secret_value=lambda: "fake-sarvam-key"),
            backup_llm_api_key=SimpleNamespace(get_secret_value=lambda: "fake-backup-key"),
            start_language="hi",
            stt_rotate_minutes=2.0,
        ),
    )
    # main() writes os.environ directly; this makes monkeypatch restore the key afterwards.
    monkeypatch.setenv("BACKUP_LLM_API_KEY", "")
    monkeypatch.setenv("START_LANGUAGE", "en")
    monkeypatch.setenv("STT_ROTATE_MINUTES", "25")
    monkeypatch.setattr(main_module, "run_agent", lambda mode: None)
    monkeypatch.setattr(sys, "argv", ["src.main", "dev"])

    main()

    assert os.environ["LIVEKIT_URL"] == "wss://example.livekit.cloud"
    assert os.environ["LIVEKIT_API_KEY"] == "fake-key"
    assert os.environ["LIVEKIT_API_SECRET"] == "fake-secret"
    assert os.environ["SARVAM_API_KEY"] == "fake-sarvam-key"
    assert os.environ["BACKUP_LLM_API_KEY"] == "fake-backup-key"
    assert os.environ["START_LANGUAGE"] == "hi"
    assert os.environ["STT_ROTATE_MINUTES"] == "2.0"


def test_unknown_scenario_names_file_and_field() -> None:
    """An unsupported scenario fails with the attempted filename and scenario field."""
    with pytest.raises(ScenarioConfigError) as exc_info:
        load_scenario("unknown")
    message = str(exc_info.value)
    assert "unknown_config.yaml" in message
    assert "scenario" in message


def _prepare_config(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    """Copy a valid presale config and its prompt into an isolated config tree."""
    config_root = tmp_path / "config"
    scenarios_dir = config_root / "scenarios"
    scenarios_dir.mkdir(parents=True)
    shutil.copyfile(SCENARIO_FILES / "presale_config.yaml", scenarios_dir / "presale_config.yaml")
    source_prompt = SCENARIO_FILES.parent / "prompts" / "presale_system_prompt.txt"
    prompt_dir = config_root / "prompts"
    prompt_dir.mkdir()
    shutil.copyfile(source_prompt, prompt_dir / "presale_system_prompt.txt")
    config_path = scenarios_dir / "presale_config.yaml"
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return scenarios_dir, raw


def _write_config(scenarios_dir: Path, raw: dict[str, object]) -> None:
    """Write an edited scenario fixture without involving the real configuration."""
    (scenarios_dir / "presale_config.yaml").write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


def test_missing_prompt_names_config_file_and_field(tmp_path: Path) -> None:
    """A missing prompt file is attributed to its scenario's prompt_file field."""
    scenarios_dir, raw = _prepare_config(tmp_path)
    (scenarios_dir.parent / "prompts" / "presale_system_prompt.txt").unlink()
    with pytest.raises(ScenarioConfigError) as exc_info:
        load_scenario("presale", scenarios_dir)
    message = str(exc_info.value)
    assert "presale_config.yaml" in message
    assert "prompt_file" in message


@pytest.mark.parametrize("field", ["voice", "greeting"])
def test_language_missing_required_field_names_file_and_field(tmp_path: Path, field: str) -> None:
    """A language without a voice or greeting reports its exact YAML field."""
    scenarios_dir, raw = _prepare_config(tmp_path)
    del raw["languages"]["en"][field]
    _write_config(scenarios_dir, raw)
    with pytest.raises(ScenarioConfigError) as exc_info:
        load_scenario("presale", scenarios_dir)
    message = str(exc_info.value)
    assert "presale_config.yaml" in message
    assert f"languages.en.{field}" in message


def test_speaker_language_mismatch_names_file_and_field(tmp_path: Path) -> None:
    """A speaker whose language suffix disagrees with its language code is rejected."""
    scenarios_dir, raw = _prepare_config(tmp_path)
    raw["languages"]["en"]["voice"] = "simran_hi_conversation"
    _write_config(scenarios_dir, raw)
    with pytest.raises(ScenarioConfigError) as exc_info:
        load_scenario("presale", scenarios_dir)
    message = str(exc_info.value)
    assert "presale_config.yaml" in message
    assert "languages" in message
    assert "languages.en.voice" in message


class RecordingLLM(ScriptedLLM):
    """Scripted model that also keeps the system prompts it was sent."""

    def __init__(self, reply: str) -> None:
        """Create a working model with one reply and no recorded requests."""
        super().__init__("recording", reply)
        self.system_prompts: list[str] = []

    def chat(self, *, chat_ctx: llm.ChatContext, **kwargs: object) -> object:
        """Record the request's system text, then send the scripted reply."""
        self.system_prompts.extend(
            message.text_content or ""
            for message in chat_ctx.messages()
            if message.role in ("system", "developer")
        )
        return super().chat(chat_ctx=chat_ctx, **kwargs)


async def _text_reply(
    scenario: ScenarioConfig, model: llm.LLM, text: str, database: Path
) -> list[str]:
    """Send one English caller line through the full agent in a text-only session."""
    context = ConversationContext(
        conversation_id=f"text-{scenario.scenario}", scenario=scenario.scenario
    )
    agent = PresaleAgent(context, scenario, llm_model=model, booking_db_path=database)
    session = AgentSession(vad=None, turn_handling={"turn_detection": "manual"})
    try:
        await session.start(agent, record=False)
        await run_turn(session, agent, text, "en-IN", 0.95)
        return [
            item.text_content or ""
            for item in session.history.items
            if isinstance(item, llm.ChatMessage) and item.role == "assistant"
        ]
    finally:
        await session.aclose()


@pytest.mark.parametrize("scenario", CONFIG_ONLY_SCENARIOS)
def test_config_only_scenarios_are_filled_in(scenario: str) -> None:
    """Sales and marketing have real content, their own prompt and their own greetings."""
    raw_text = (SCENARIO_FILES / f"{scenario}_config.yaml").read_text(encoding="utf-8")
    config = load_scenario(scenario)
    presale = load_scenario("presale")
    prompt = (CONFIG_DIR / config.prompt_file).read_text(encoding="utf-8")

    assert "YOUR_" not in raw_text and "placeholder" not in raw_text.casefold()
    assert "placeholder" not in prompt.casefold()
    assert config.company == "CallSathi"
    assert config.languages["en"].voice == presale.languages["en"].voice
    assert config.languages["hi"].voice == presale.languages["hi"].voice
    for language in ("en", "hi"):
        assert config.languages[language].greeting != presale.languages[language].greeting
    assert build_system_prompt(config) == prompt.strip()
    assert {topic.topic for topic in presale.out_of_scope} < {
        topic.topic for topic in config.out_of_scope
    }


@pytest.mark.parametrize("scenario", CONFIG_ONLY_SCENARIOS)
def test_config_only_scenario_answers_a_greeting_in_text_mode(
    scenario: str, tmp_path: Path
) -> None:
    """A caller's hello gets the model's reply, and the model gets that scenario's prompt."""
    config = load_scenario(scenario)
    model = RecordingLLM("Hello, how can I help you today?")

    replies = asyncio.run(_text_reply(config, model, "Hello", tmp_path / "bookings.sqlite3"))

    assert replies == ["Hello, how can I help you today?"]
    assert any(build_system_prompt(config) in prompt for prompt in model.system_prompts)


@pytest.mark.parametrize(
    ("scenario", "caller_line", "topic"),
    [
        ("sales", "Can I pay by card now?", "payments"),
        ("marketing", "Is there a free trial?", "offers_and_promotions"),
        ("marketing", "Can you guarantee more sales?", "guaranteed_results"),
        ("marketing", "Do you have a case study?", "customer_references"),
    ],
)
def test_config_only_scenario_redirects_its_own_topics(
    scenario: str, caller_line: str, topic: str, tmp_path: Path
) -> None:
    """Each scenario-specific banned topic is redirected without asking the model."""
    config = load_scenario(scenario)
    model = RecordingLLM("This reply must not be used.")
    redirect = next(item for item in config.out_of_scope if item.topic == topic).redirects["en"]

    replies = asyncio.run(_text_reply(config, model, caller_line, tmp_path / "bookings.sqlite3"))

    assert replies == [redirect]
    assert model.calls == 0


@pytest.mark.live
@pytest.mark.parametrize("scenario", CONFIG_ONLY_SCENARIOS)
def test_live_config_only_scenario_answers_a_greeting(
    scenario: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the real model, each scenario answers a caller's hello in text mode."""
    monkeypatch.setenv("SARVAM_API_KEY", load_settings().sarvam_api_key.get_secret_value())
    config = load_scenario(scenario)
    model = build_fallback_llm(config, backup_api_key="")

    async def reply() -> list[str]:
        """Run the greeting turn and close the model's connections."""
        try:
            return await _text_reply(config, model, "Hello", tmp_path / "bookings.sqlite3")
        finally:
            await model.aclose()

    replies = asyncio.run(reply())

    assert len(replies) == 1 and replies[0].strip()
