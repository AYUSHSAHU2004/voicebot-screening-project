"""Load the Sarvam pronunciation dictionary settings from config/pronunciation.yaml (Phase 30)."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

DEFAULT_PRONUNCIATION_FILE = Path(__file__).resolve().parent / "pronunciation.yaml"
MAX_ENTRIES_PER_LANGUAGE = 100


class PronunciationConfig(BaseModel):
    """The dictionary's Sarvam id (once created) and its entries per Sarvam language code."""

    model_config = ConfigDict(extra="forbid")

    dict_id: str | None = Field(default=None, pattern=r"^p_[0-9a-f]{8}$")
    pronunciations: dict[Literal["en-IN", "hi-IN"], dict[str, str]]

    @field_validator("pronunciations")
    @classmethod
    def entries_fit_sarvam_limits(
        cls, value: dict[str, dict[str, str]]
    ) -> dict[str, dict[str, str]]:
        """Reject empty words or replacements and blocks over Sarvam's 100-entry limit."""
        for language, entries in value.items():
            if len(entries) > MAX_ENTRIES_PER_LANGUAGE:
                raise ValueError(f"{language} has {len(entries)} entries; Sarvam allows 100")
            for word, spoken in entries.items():
                if not str(word).strip() or not str(spoken).strip():
                    raise ValueError(f"{language} has an empty word or replacement")
        return value

    def sarvam_payload(self) -> dict[str, dict[str, dict[str, str]]]:
        """The JSON file Sarvam's create and update endpoints expect."""
        return {"pronunciations": self.pronunciations}


def load_pronunciation(path: Path | str = DEFAULT_PRONUNCIATION_FILE) -> PronunciationConfig:
    """Read and check the pronunciation file."""
    with Path(path).open(encoding="utf-8") as file:
        return PronunciationConfig.model_validate(yaml.safe_load(file))
