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
    """A restricted topic with language-specific triggers and redirect choices."""

    topic: str = Field(min_length=1)
    trigger_phrases_by_language: dict[str, list[str]] | list[str] = Field(
        alias="trigger_phrases", min_length=1
    )
    legacy_trigger_phrases: list[str] = Field(default_factory=list)
    allowed_phrases: dict[str, list[str]] = Field(default_factory=dict)
    redirects: dict[str, str]
    redirect_options: dict[str, list[str]] = Field(default_factory=dict)

    @property
    def trigger_phrases(self) -> list[str]:
        """Expose all language variants as a flat list for existing topic readers."""
        if self.legacy_trigger_phrases:
            return self.legacy_trigger_phrases
        if isinstance(self.trigger_phrases_by_language, list):
            return self.trigger_phrases_by_language
        return [
            phrase
            for language_phrases in self.trigger_phrases_by_language.values()
            for phrase in language_phrases
        ]


class QualificationField(StrictModel):
    """A lead detail to collect, with its position in the qualification flow."""

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    order: int = Field(ge=1)


class LocalizedLine(StrictModel):
    """A short bot line configured in both supported languages."""

    en: str = Field(min_length=1)
    hi: str = Field(min_length=1)


class LocalizedPhrases(StrictModel):
    """Caller phrases that identify one escalation intent in supported scripts."""

    en: list[str] = Field(min_length=1)
    hi: list[str] = Field(min_length=1)
    roman_hi: list[str] = Field(min_length=1)


class EscalationTriggers(StrictModel):
    """Bilingual caller-language triggers for handoff offers and abusive conduct."""

    human_request: LocalizedPhrases
    upset: LocalizedPhrases
    abuse: LocalizedPhrases
    decline: LocalizedPhrases
    sales_call: LocalizedPhrases
    sales_contact: LocalizedPhrases


class EscalationLines(StrictModel):
    """Configured caller-facing lines for escalation and difficult calls."""

    offer: LocalizedLine
    declined: LocalizedLine
    calm: LocalizedLine
    warning: LocalizedLine
    goodbye: LocalizedLine


class EscalationConfig(StrictModel):
    """Trigger phrases and all spoken lines for a respectful escalation flow."""

    triggers: EscalationTriggers
    lines: EscalationLines


class LeadCapturePrompts(StrictModel):
    """Configured readback and refusal lines for sensitive contact details."""

    contact_name_confirmation: LocalizedLine
    contact_phone_confirmation: LocalizedLine
    contact_details_confirmation: LocalizedLine
    declined_detail: LocalizedLine


class SalesContactConfig(StrictModel):
    """Configured CallSathi sales contact details; a phone is optional until supplied."""

    name: str = Field(min_length=1)
    phone: str | None = None


class BookingPrompts(StrictModel):
    """Localized lines for booking confirmation, recovery and reference readback."""

    ambiguous_kal: LocalizedLine
    ambiguous_parso: LocalizedLine
    confirm_date: LocalizedLine
    clarify_full_date: LocalizedLine
    confirm_slot: LocalizedLine
    escalation_call_slot: LocalizedLine
    escalation_confirm_slot: LocalizedLine
    escalation_confirm_date: LocalizedLine
    escalation_ambiguous_kal: LocalizedLine
    escalation_ambiguous_parso: LocalizedLine
    escalation_clarify_full_date: LocalizedLine
    date_confirmation_required: LocalizedLine
    booking_confirmation_required: LocalizedLine
    slot_not_offered: LocalizedLine
    sales_contact_details: LocalizedLine
    sales_contact_no_phone: LocalizedLine
    no_slots: LocalizedLine
    database_error: LocalizedLine
    booking_reference: LocalizedLine


class BookingConfig(StrictModel):
    """Booking defaults and contact text for a scenario that supports meetings."""

    database_path: str = Field(min_length=1)
    horizon_days: int = Field(default=14, ge=1)
    slot_duration_minutes: int = Field(default=30, gt=0)
    sales_contact: SalesContactConfig
    prompts: BookingPrompts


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
    # bulbul:v4-flash accepts 0.5 to 2.0 (livekit.plugins.sarvam.tts _V4_PARAM_BOUNDS).
    pace: float = Field(ge=0.5, le=2.0)
    greeting: str = Field(min_length=1)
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


class CallerHandlingConfig(StrictModel):
    """Lines and caller words for silence and unclear speech, in both languages."""

    silence_prompts: list[LocalizedLine] = Field(min_length=1)
    silence_goodbye: LocalizedLine
    unclear_repeat: LocalizedLine
    other_language_offer: LocalizedLine
    filler_words: LocalizedPhrases
    yes_words: LocalizedPhrases
    no_words: LocalizedPhrases


class NoiseHandlingConfig(StrictModel):
    """Noise filtering on the caller's audio and the transcriber's speech-start settings."""

    noise_filter: bool
    noise_suppression_level: int = Field(ge=0, le=100)
    vad_sot_threshold: float | None = Field(default=None, ge=0, le=1)
    vad_min_speech_ms: int | None = Field(default=None, ge=0)
    vad_min_silence_ms: int | None = Field(default=None, ge=400)


class ServiceTimeouts(StrictModel):
    """Seconds to wait for each outside service before it counts as failed."""

    stt: float = Field(gt=0)
    tts: float = Field(gt=0)
    llm: float = Field(gt=0)


class ApologyAudio(StrictModel):
    """Recorded apology files, relative to the project root, played without any voice service."""

    en: str = Field(min_length=1)
    hi: str = Field(min_length=1)


class ReliabilityConfig(StrictModel):
    """Backup providers, timeouts and the lines the caller hears when a service fails."""

    timeouts: ServiceTimeouts
    retries_per_provider: int = Field(ge=0, le=3)
    max_unrecoverable_errors: int = Field(ge=0)
    backup_llm_model: str = Field(min_length=1)
    backup_llm_base_url: str = Field(min_length=1)
    hold_after_seconds: float = Field(gt=0)
    hold_phrase: LocalizedLine
    apology: LocalizedLine
    apology_audio: ApologyAudio
    stt_rotation_quiet_wait_seconds: float = Field(gt=0)
    connection_spacing_seconds: float = Field(ge=0, le=2)
    rate_limit_retry_seconds: float = Field(ge=0, le=3)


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
    competitor_names: list[str] = Field(default_factory=list)
    output_guardrail_redirect: LocalizedLine | None = None
    approved_facts: list[ApprovedFact] = Field(default_factory=list)
    lead_capture: LeadCapturePrompts | None = None
    booking: BookingConfig | None = None
    out_of_scope: list[OutOfScopeTopic]
    qualification_fields: list[QualificationField]
    languages: dict[str, LanguageConfig] = Field(min_length=1)
    limits: ScenarioLimits
    turn_handling: TurnHandlingConfig
    language_detection: LanguageDetectionConfig
    escalation: EscalationConfig
    caller_handling: CallerHandlingConfig
    noise_handling: NoiseHandlingConfig
    reliability: ReliabilityConfig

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
