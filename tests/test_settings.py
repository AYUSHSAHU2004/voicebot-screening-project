"""Tests for config/settings.py. Fake values only; the real .env is never read."""

from pathlib import Path

import pytest

from config import settings as settings_module
from config.settings import SettingsError, load_settings

FAKE = {
    "LIVEKIT_URL": "wss://fake-project-zq.livekit.cloud",
    "LIVEKIT_API_KEY": "APIfakekey1234zq",
    "LIVEKIT_API_SECRET": "fake-livekit-secret-zq-9876",
    "SARVAM_API_KEY": "sk_fake_sarvam_zq_5555",
    "BACKUP_LLM_API_KEY": "fake-gemini-key-zq-4444",
}
REQUIRED = ["LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "SARVAM_API_KEY"]
SECRETS = ["LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "SARVAM_API_KEY", "BACKUP_LLM_API_KEY"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove real keys from the process environment so only test values are seen."""
    for key in FAKE:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("START_LANGUAGE", raising=False)


@pytest.fixture(autouse=True)
def no_real_env_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point the default .env path at a missing file, in case a test forgets env_file."""
    monkeypatch.setattr(settings_module, "DEFAULT_ENV_FILE", tmp_path / "absent.env")


def write_env(tmp_path: Path, values: dict[str, str]) -> Path:
    """Write values to a temporary .env file and return its path."""
    path = tmp_path / ".env"
    path.write_text("".join(f"{k}={v}\n" for k, v in values.items()), encoding="utf-8")
    return path


def test_loads_all_keys_from_env_file(tmp_path: Path) -> None:
    """All keys present: values are read and secrets are reachable via get_secret_value."""
    s = load_settings(write_env(tmp_path, FAKE))
    assert s.livekit_url == FAKE["LIVEKIT_URL"]
    assert s.sarvam_api_key.get_secret_value() == FAKE["SARVAM_API_KEY"]
    assert s.backup_llm_api_key is not None
    assert s.backup_llm_api_key.get_secret_value() == FAKE["BACKUP_LLM_API_KEY"]
    assert s.start_language == "en"


def test_start_language_loads_from_env_file(tmp_path: Path) -> None:
    """START_LANGUAGE accepts the Hindi startup choice from .env."""
    settings = load_settings(write_env(tmp_path, {**FAKE, "START_LANGUAGE": "hi"}))
    assert settings.start_language == "hi"


def test_invalid_start_language_names_the_setting(tmp_path: Path) -> None:
    """An unsupported startup language is rejected with the setting name."""
    with pytest.raises(SettingsError, match="START_LANGUAGE"):
        load_settings(write_env(tmp_path, {**FAKE, "START_LANGUAGE": "hinglish"}))


@pytest.mark.parametrize("key", REQUIRED)
def test_missing_key_is_named(tmp_path: Path, key: str) -> None:
    """A required key deleted from .env gives an error naming exactly that key."""
    values = {k: v for k, v in FAKE.items() if k != key}
    with pytest.raises(SettingsError) as exc_info:
        load_settings(write_env(tmp_path, values))
    message = str(exc_info.value)
    assert key in message
    for other in REQUIRED:
        if other != key:
            assert other not in message


@pytest.mark.parametrize("key", REQUIRED)
def test_empty_value_counts_as_missing(tmp_path: Path, key: str) -> None:
    """A line like 'SARVAM_API_KEY=' with no value is reported as missing."""
    with pytest.raises(SettingsError, match=key):
        load_settings(write_env(tmp_path, {**FAKE, key: ""}))


def test_several_missing_keys_all_named(tmp_path: Path) -> None:
    """With no keys at all, every required key is named in one message."""
    with pytest.raises(SettingsError) as exc_info:
        load_settings(write_env(tmp_path, {}))
    for key in REQUIRED:
        assert key in str(exc_info.value)
    assert "BACKUP_LLM_API_KEY" not in str(exc_info.value)


def test_error_message_holds_no_values(tmp_path: Path) -> None:
    """The error for a missing key does not echo any other value from .env."""
    values = {k: v for k, v in FAKE.items() if k != "SARVAM_API_KEY"}
    with pytest.raises(SettingsError) as exc_info:
        load_settings(write_env(tmp_path, values))
    assert exc_info.value.__cause__ is None
    for value in values.values():
        assert value not in str(exc_info.value)


def test_backup_llm_key_is_optional(tmp_path: Path) -> None:
    """BACKUP_LLM_API_KEY may be left out."""
    values = {k: v for k, v in FAKE.items() if k != "BACKUP_LLM_API_KEY"}
    assert load_settings(write_env(tmp_path, values)).backup_llm_api_key is None


def test_environment_variables_are_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keys set in the process environment work without any .env file."""
    for key, value in FAKE.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("START_LANGUAGE", "hi")
    assert (
        load_settings(env_file=None).livekit_api_key.get_secret_value() == FAKE["LIVEKIT_API_KEY"]
    )
    assert load_settings(env_file=None).start_language == "hi"


def test_printing_settings_hides_secrets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """print() and repr() show no value at all; model_dump() and JSON show no secret.

    The URL is not a secret, so a plain dump may hold it; print and repr leave it out.
    """
    s = load_settings(write_env(tmp_path, FAKE))
    print(s)
    print(repr(s))
    printed = capsys.readouterr().out
    for value in FAKE.values():
        assert value not in printed
    assert "**********" in printed

    print(s.model_dump())
    print(s.model_dump_json())
    dumped = capsys.readouterr().out
    for key in SECRETS:
        assert FAKE[key] not in dumped
    assert "**********" in dumped


def test_settings_are_frozen(tmp_path: Path) -> None:
    """Settings cannot be changed after loading."""
    s = load_settings(write_env(tmp_path, FAKE))
    with pytest.raises(ValueError):
        s.sarvam_api_key = "changed"  # type: ignore[misc]


def test_main_reports_missing_key(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`python -m config.settings` exits 1 and names the missing key on stderr, with no values."""
    values = {k: v for k, v in FAKE.items() if k != "LIVEKIT_API_SECRET"}
    assert settings_module.main(write_env(tmp_path, values)) == 1
    captured = capsys.readouterr()
    assert "LIVEKIT_API_SECRET" in captured.err
    for value in values.values():
        assert value not in captured.out + captured.err


def test_main_ok_prints_no_values(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A complete .env exits 0 and prints no values."""
    assert settings_module.main(write_env(tmp_path, FAKE)) == 0
    out = capsys.readouterr().out
    assert "Settings OK" in out
    for value in FAKE.values():
        assert value not in out
