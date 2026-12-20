"""Per-call conversation state and JSON export."""

import asyncio
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any


def _now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


@dataclass
class _ConversationRuntime:
    """Per-call transient state omitted from the stable conversation JSON schema."""

    unsupported_language_streak: int = 0
    language_preference_asked: bool = False
    awaiting_language_preference: bool = False
    gentle_mode: bool = False
    gentle_nonnegative_streak: int = 0
    gentle_last_processed_turn: int = 0
    pending_language_prompt: str | None = None
    pending_question_after_language: str | None = None
    pending_response_instruction: str | None = None
    pending_scope_instruction: str | None = None
    last_scope_redirect_index: dict[str, int] = field(default_factory=dict)
    scope_violations: list[dict[str, object]] = field(default_factory=list)
    pending_contact_fields: dict[str, str] = field(default_factory=dict)
    refused_lead_fields: set[str] = field(default_factory=set)
    last_asked_lead_fields: set[str] = field(default_factory=set)
    invalid_lead_fields: set[str] = field(default_factory=set)
    pending_booking_prompt: str | None = None
    pending_booking_request_text: str | None = None
    pending_booking_date_confirmation: str | None = None
    awaiting_explicit_booking_date: bool = False
    confirmed_booking_date: str | None = None
    offered_booking_slots: list[dict[str, object]] = field(default_factory=list)
    confirmed_offered_slot_ids: set[int] = field(default_factory=set)
    pending_booking_slot_id: int | None = None
    confirmed_booking_slot_id: int | None = None
    booking_references: set[str] = field(default_factory=set)
    latest_booking_reference: str | None = None
    audit_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    recording_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    scheduled_record_turn_indices: set[int] = field(default_factory=set)
    written_record_turn_indices: set[int] = field(default_factory=set)
    consecutive_out_of_scope_turns: int = 0
    escalation_offer_used: bool = False
    awaiting_escalation_response: bool = False
    escalation_booking_active: bool = False
    abusive_turn_count: int = 0
    end_call_after_reply: bool = False
    silence_prompts_given: int = 0
    silence_goodbye_started: bool = False
    silence_task: asyncio.Task[Any] | None = None
    unclear_turn_streak: int = 0
    offered_language: str | None = None
    false_interruption_count: int = 0
    hold_phrase_turn: int | None = None
    quota_error_logged: bool = False
    service_failure_reason: str | None = None
    service_failure_task: asyncio.Task[Any] | None = None
    stt_handovers: int = 0
    stt_rotation_task: asyncio.Task[Any] | None = None


@dataclass
class ConversationContext:
    """State owned by one conversation, including its turns and language changes."""

    conversation_id: str
    current_language: str = "en"
    language_history: list[dict[str, str]] = field(default_factory=list)
    user_intent: str | None = None
    entities_extracted: dict[str, object] = field(default_factory=dict)
    conversation_history: list[dict[str, object]] = field(default_factory=list)
    scenario: str = "presale"
    conversation_start_time: datetime = field(default_factory=_now)
    turn_count: int = 0
    sentiment: str | None = None
    escalated: bool = False
    escalation_reason: str | None = None
    escalation_turn_number: int | None = None

    def __post_init__(self) -> None:
        """Validate the required initial language code."""
        if self.current_language not in {"en", "hi"}:
            raise ValueError("current_language must be 'en' or 'hi'")

    def add_user_turn(self, content: str, language: str | None = None) -> None:
        """Append a caller turn and increment the caller-only turn counter."""
        turn_language = language or self.current_language
        self._validate_language(turn_language)
        self.conversation_history.append(self._turn("user", content, turn_language))
        self.turn_count += 1

    def add_assistant_turn(self, content: str, language: str | None = None) -> None:
        """Append an assistant turn without changing the caller turn counter."""
        turn_language = language or self.current_language
        self._validate_language(turn_language)
        self.conversation_history.append(self._turn("assistant", content, turn_language))

    def set_latest_user_turn_language(self, language: str) -> bool:
        """Update the newest caller item with the detected language; return whether one exists."""
        self._validate_language(language)
        for turn in reversed(self.conversation_history):
            if turn["role"] == "user":
                turn["language"] = language
                return True
        return False

    def attach_turn_metrics(
        self,
        role: str,
        content: str,
        metrics: dict[str, float | None],
        caller_interrupted: bool,
    ) -> bool:
        """Attach latency values to the latest matching history turn."""
        for turn in reversed(self.conversation_history):
            if turn["role"] == role and turn["content"] == content:
                turn["metrics"] = metrics.copy()
                turn["caller_interrupted"] = caller_interrupted
                return True
        return False

    def update_latest_turn_metadata(
        self, role: str, content: str, metadata: dict[str, object]
    ) -> int | None:
        """Update and return the newest matching history item's index."""
        for index in range(len(self.conversation_history) - 1, -1, -1):
            turn = self.conversation_history[index]
            if turn.get("role") == role and turn.get("content") == content:
                turn.update(metadata)
                return index
        return None

    def latest_turn_index(self, role: str, content: str | None = None) -> int | None:
        """Return the newest matching turn index without changing conversation history."""
        for index in range(len(self.conversation_history) - 1, -1, -1):
            turn = self.conversation_history[index]
            if turn.get("role") == role and (content is None or turn.get("content") == content):
                return index
        return None

    def record_language_switch(self, language: str) -> None:
        """Record the switch and update the language used for subsequent turns."""
        self._validate_language(language)
        if language == self.current_language:
            return
        self.language_history.append(
            {
                "from": self.current_language,
                "to": language,
                "timestamp": _now().isoformat(),
            }
        )
        self.current_language = language

    def mark_escalated(self, reason: str) -> None:
        """Save the first escalation reason and the caller turn that caused it."""
        if self.escalated:
            return
        self.escalated = True
        self.escalation_reason = reason
        self.escalation_turn_number = self.turn_count

    def unsupported_language_streak(self) -> int:
        """Return this call's consecutive unsupported-language count without exporting it."""
        return self.runtime_state().unsupported_language_streak

    def set_unsupported_language_streak(self, count: int) -> None:
        """Store this call's unsupported-language count outside the ten-field JSON shape."""
        if count < 0:
            raise ValueError("unsupported language streak cannot be negative")
        self.runtime_state().unsupported_language_streak = count

    def runtime_state(self) -> _ConversationRuntime:
        """Return the lazily created, per-call transient state without exporting it."""
        runtime = getattr(self, "_runtime_state", None)
        if runtime is None:
            runtime = _ConversationRuntime()
            self._runtime_state = runtime
        return runtime

    def export_json(self, indent: int | None = 2) -> str:
        """Serialize conversation fields to JSON with ISO-8601 timestamps."""
        payload = asdict(self)
        payload["conversation_start_time"] = self.conversation_start_time.isoformat()
        return json.dumps(payload, ensure_ascii=False, indent=indent)

    @staticmethod
    def _validate_language(language: str) -> None:
        """Reject any conversation language other than English or Hindi."""
        if language not in {"en", "hi"}:
            raise ValueError("language must be 'en' or 'hi'")

    @staticmethod
    def _turn(role: str, content: str, language: str) -> dict[str, object]:
        """Create a history item with the required role, content, language and timestamp."""
        return {
            "role": role,
            "content": content,
            "language": language,
            "timestamp": _now().isoformat(),
        }
