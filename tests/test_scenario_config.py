"""Tests for scenario YAML loading and startup validation."""

import os
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from config.scenario import ScenarioConfigError, load_scenario
from src import main as main_module
from src.main import main

SCENARIO_FILES = Path(__file__).resolve().parents[1] / "config" / "scenarios"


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
