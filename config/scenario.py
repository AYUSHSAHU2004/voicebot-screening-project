"""Load and validate scenario-specific CallSathi configuration."""

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

CONFIG_DIR = Path(__file__).resolve().parent
SCENARIOS_DIR = CONFIG_DIR / "scenarios"
DEFAULT_SCENARIO = "presale"


class ScenarioConfigError(ValueError):
    """Raised when a scenario name or its YAML configuration is invalid."""


class StrictModel(BaseModel):
    """Base for scenario models that reject unknown configuration keys."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class OutOfScopeTopic(StrictModel):
    """A banned topic, its matching phrases, and localized redirect lines."""

    topic: str = Field(min_length=1)
    trigger_phrases: list[str] = Field(min_length=1)
    redirects: dict[str, str]


class QualificationField(StrictModel):
    """A lead detail to collect, with its position in the qualification flow."""

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    order: int = Field(ge=1)


class LocalizedLine(StrictModel):
    """A short bot line configured in both supported languages."""

    en: str = Field(min_length=1)
    hi: str = Field(min_length=1)


class LeadCapturePrompts(StrictModel):
    """Configured readback and refusal lines for sensitive contact details."""

    contact_name_confirmation: LocalizedLine
    contact_phone_confirmation: LocalizedLine
    contact_details_confirmation: LocalizedLine
    declined_detail: LocalizedLine


class ApprovedFact(StrictModel):
    """A short, approved product fact in English and Hindi."""

    id: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    en: str = Field(min_length=1)
    hi: str = Field(min_length=1)


class EndpointingConfig(StrictModel):
    """Timing limits for deciding when the caller has finished a turn."""

    mode: Literal["fixed", "dynamic"]
    min_delay: float = Field(ge=0)
    max_delay: float = Field(gt=0)

    @model_validator(mode="after")
    def minimum_does_not_exceed_maximum(self) -> "EndpointingConfig":
        """Reject endpointing ranges whose minimum is above their maximum."""
        if self.min_delay > self.max_delay:
            raise ValueError("min_delay must be less than or equal to max_delay")
        return self


class InterruptionConfig(StrictModel):
    """Controls for caller interruptions during assistant speech."""

    enabled: bool
    mode: Literal["adaptive", "vad"]
    min_words: int = Field(ge=0)
    false_interruption_timeout: float = Field(gt=0)
    resume_false_interruption: bool


class PreemptiveGenerationConfig(StrictModel):
    """Controls whether the LLM generates before the caller turn is confirmed."""

    enabled: bool


class TurnHandlingConfig(StrictModel):
    """Validated LiveKit settings for turn detection and interruption handling."""

    turn_detection: Literal["stt", "vad", "realtime_llm", "manual"]
    endpointing: EndpointingConfig
    interruption: InterruptionConfig
    preemptive_generation: PreemptiveGenerationConfig


class LanguageDetectionConfig(StrictModel):
    """Thresholds used to decide whether a transcript indicates a language change."""

    confidence_threshold: float = Field(ge=0, le=1)
    minimum_word_count: int = Field(ge=1)


class LanguageConfig(StrictModel):
    """Speech settings and bot lines for one language."""

    code: str = Field(min_length=2)
    voice: str = Field(min_length=1)
    pace: float = Field(gt=0)
    greeting: str = Field(min_length=1)
    fallback_lines: list[str] = Field(min_length=1)
    language_preference_question: str = Field(min_length=1)

    @field_validator("greeting")
    @classmethod
    def greeting_not_blank(cls, value: str) -> str:
        """Reject greetings containing only whitespace."""
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("voice")
    @classmethod
    def voice_not_blank(cls, value: str) -> str:
        """Reject a voice containing only whitespace."""
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("language_preference_question")
    @classmethod
    def language_preference_question_not_blank(cls, value: str) -> str:
        """Reject a language-choice line containing only whitespace."""
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class ScenarioLimits(StrictModel):
    """Runtime bounds for an individual scenario."""

    max_tokens: int = Field(gt=0)
    temperature: float = Field(ge=0, le=2)
    silence_timeout_seconds: float = Field(gt=0)
    escalation_threshold: int = Field(ge=1)


class ScenarioConfig(StrictModel):
    """Complete configuration for one business scenario."""

    scenario: str = Field(min_length=1)
    company: str = Field(min_length=1)
    product: str = Field(min_length=1)
    prompt_file: str = Field(min_length=1)
    allowed_topics: list[str] = Field(min_length=1)
    approved_facts: list[ApprovedFact] = Field(default_factory=list)
    lead_capture: LeadCapturePrompts | None = None
    out_of_scope: list[OutOfScopeTopic]
    qualification_fields: list[QualificationField]
    languages: dict[str, LanguageConfig] = Field(min_length=1)
    limits: ScenarioLimits
    turn_handling: TurnHandlingConfig
    language_detection: LanguageDetectionConfig

    @field_validator("scenario")
    @classmethod
    def scenario_is_known(cls, value: str) -> str:
        """Only accept one of the three planned scenario names."""
        if value not in {"presale", "sales", "marketing"}:
            raise ValueError("must be presale, sales, or marketing")
        return value

    @model_validator(mode="after")
    def language_voice_codes_match(self) -> "ScenarioConfig":
        """Ensure each configured voice speaker name identifies its language code."""
        fact_ids = [fact.id for fact in self.approved_facts]
        if len(fact_ids) != len(set(fact_ids)):
            raise ValueError("approved_facts.id values must be unique")
        for language, settings in self.languages.items():
            language_code = settings.code.split("-", maxsplit=1)[0].lower()
            if language.lower() != language_code:
                raise ValueError(
                    f"languages.{language}.code must start with language key {language!r}"
                )
            if f"_{language_code}_" not in settings.voice.lower():
                raise ValueError(
                    f"languages.{language}.voice speaker does not match code {settings.code!r}"
                )
        return self


def _error_location(error: dict[str, object]) -> str:
    """Render a Pydantic error location as a dotted field path."""
    location = ".".join(str(part) for part in error["loc"])
    return location or "languages"


def load_scenario(
    scenario: str | None = None, scenarios_dir: Path | str = SCENARIOS_DIR
) -> ScenarioConfig:
    """Load SCENARIO's YAML file, defaulting to presale, with file and field errors."""
    selected = scenario if scenario is not None else os.environ.get("SCENARIO", DEFAULT_SCENARIO)
    directory = Path(scenarios_dir)
    path = directory / f"{selected}_config.yaml"
    if selected not in {"presale", "sales", "marketing"}:
        raise ScenarioConfigError(f"{path}: field scenario: unknown scenario {selected!r}")
    if not path.is_file():
        raise ScenarioConfigError(f"{path}: field file: scenario config file is missing")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ScenarioConfigError(f"{path}: field YAML: {exc}") from None
    try:
        config = ScenarioConfig.model_validate(raw)
    except ValidationError as exc:
        details = "; ".join(f"{_error_location(error)}: {error['msg']}" for error in exc.errors())
        raise ScenarioConfigError(f"{path}: field {details}") from None
    prompt_path = directory.parent / config.prompt_file
    if not prompt_path.is_file():
        raise ScenarioConfigError(
            f"{path}: field prompt_file: prompt file {config.prompt_file!r} does not exist"
        )
    return config
