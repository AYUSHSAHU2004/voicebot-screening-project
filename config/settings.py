"""Loads keys and service settings from .env with Pydantic, without ever exposing secret values.

Run `python -m config.settings` to check .env: it names any missing key and never prints a value.
"""

import sys
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


class SettingsError(Exception):
    """Raised when .env is missing a required key or holds an invalid value."""


class Settings(BaseSettings):
    """Keys for LiveKit, Sarvam and the backup LLM.

    Field names match the .env keys, case ignored. Secrets are SecretStr, so print(), repr()
    and JSON dumps show '**********'. Call .get_secret_value() only where a key is sent to a
    service.
    """

    model_config = SettingsConfigDict(
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # "KEY=" with no value counts as missing
        extra="ignore",
        hide_input_in_errors=True,  # keep values out of Pydantic's own error text
        frozen=True,
    )

    # Not a secret, but it is a value from .env, so it is left out of repr() too.
    livekit_url: str = Field(min_length=1, repr=False)
    livekit_api_key: SecretStr = Field(min_length=1)
    livekit_api_secret: SecretStr = Field(min_length=1)
    sarvam_api_key: SecretStr = Field(min_length=1)
    backup_llm_api_key: SecretStr | None = None
    start_language: Literal["en", "hi"] = "en"
    # Sarvam ends a transcription session at 30 minutes; hand over to a new stream before that.
    stt_rotate_minutes: float = Field(default=25, gt=0, lt=30)


def load_settings(env_file: Path | str | None = DEFAULT_ENV_FILE) -> Settings:
    """Read settings from the environment and env_file, raising SettingsError that names bad keys.

    Environment variables win over env_file. Pass env_file=None to read the environment only.
    The error message holds key names only, never values.
    """
    try:
        return Settings(_env_file=env_file)
    except ValidationError as exc:
        missing: list[str] = []
        invalid: list[str] = []
        for error in exc.errors():
            key = str(error["loc"][0]).upper() if error["loc"] else "?"
            (missing if error["type"] == "missing" else invalid).append(key)
        parts = []
        if missing:
            parts.append("missing or empty: " + ", ".join(missing))
        if invalid:
            parts.append("invalid: " + ", ".join(invalid))
        raise SettingsError(
            f"Settings error in .env ({'; '.join(parts)}). See .env.example."
        ) from None


def main(env_file: Path | str | None = DEFAULT_ENV_FILE) -> int:
    """Check that settings load; print key names only. Return 0 on success, 1 on error."""
    try:
        settings = load_settings(env_file)
    except SettingsError as exc:
        print(exc, file=sys.stderr)
        return 1
    backup = "set" if settings.backup_llm_api_key else "not set"
    print(f"Settings OK. Required keys present; BACKUP_LLM_API_KEY {backup}. Values hidden.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
