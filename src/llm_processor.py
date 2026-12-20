"""Build the configured Sarvam LLM and a context-aware CallSathi agent."""

import asyncio
import logging
import re
import sqlite3
from collections.abc import AsyncGenerator, AsyncIterable
from pathlib import Path

from livekit import rtc
from livekit.agents import (
    Agent,
    APIConnectOptions,
    FlushSentinel,
    ModelSettings,
    StopResponse,
    function_tool,
    llm,
    stt,
)
from livekit.plugins import sarvam

from config.scenario import CONFIG_DIR, LocalizedPhrases, ScenarioConfig, load_scenario
from src.booking import (
    SlotUnavailableError,
    booking_system_instruction,
    create_booking,
    get_available_slots,
    has_booking_request,
    process_booking_turn,
)
from src.call_records import CallRecordWriter
from src.conversation_manager import ConversationContext
from src.language_detector import LanguageDecision, decide_language
from src.lead_capture import lead_capture_instruction, process_lead_turn, save_lead_values
from src.scope_validator import InputCheck, OutputCheck, check_input, check_output, normalize_text
from src.stt_engine import handle_transcript_event, is_unclear_transcript

_APPROVED_FACTS_TOKEN = "{{APPROVED_FACTS}}"
_BOUNDARIES_TOKEN = "{{BOUNDARIES}}"
_ABBREVIATIONS = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "vs",
        "etc",
        "e.g",
        "i.e",
        "a.m",
        "p.m",
        "u.s",
        "u.k",
        "inc",
        "ltd",
        "co",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)
_CLOSING_PUNCTUATION = frozenset("\"'”’»)]}")


def _scope_result_label(result: InputCheck) -> str:
    """Map the input gate result to a stable record label."""
    if result.match == "none":
        return "in_scope"
    if result.has_allowed_part:
        return "mixed"
    if result.match == "possible":
        return "possible"
    return "out_of_scope"


def build_llm(scenario: ScenarioConfig | None = None) -> sarvam.LLM:
    """Create Sarvam's conversation model with temperature and token limits from YAML."""
    selected = scenario or load_scenario()
    return sarvam.LLM(
        model="sarvam-105b-conversations",
        temperature=selected.limits.temperature,
        max_tokens=selected.limits.max_tokens,
    )


def build_system_prompt(scenario: ScenarioConfig) -> str:
    """Build the selected prompt and inject approved facts and redirects from its YAML."""
    prompt_path = CONFIG_DIR / scenario.prompt_file
    template = prompt_path.read_text(encoding="utf-8")
    if scenario.scenario != "presale":
        return template.strip()

    if not 10 <= len(scenario.approved_facts) <= 15:
        raise ValueError("Presale prompt requires between 10 and 15 approved facts")
    if template.count(_APPROVED_FACTS_TOKEN) != 1:
        raise ValueError("Presale prompt must contain exactly one approved-facts placeholder")
    if template.count(_BOUNDARIES_TOKEN) != 1:
        raise ValueError("Presale prompt must contain exactly one boundaries placeholder")

    facts = "\n".join(
        f"{fact.id} ({fact.topic}) EN: {fact.en} HI: {fact.hi}" for fact in scenario.approved_facts
    )
    boundaries = "\n".join(
        f"{topic.topic}: English redirect: {topic.redirects['en']} "
        f"Hindi redirect: {topic.redirects['hi']}"
        for topic in scenario.out_of_scope
    )
    prompt = template.replace(_APPROVED_FACTS_TOKEN, facts).replace(_BOUNDARIES_TOKEN, boundaries)
    if re.search(r"\{\{[^{}]+\}\}", prompt):
        raise ValueError("Built presale prompt contains an unfilled placeholder")
    return prompt.strip()


def build_chat_context(context: ConversationContext) -> llm.ChatContext:
    """Create a LiveKit chat context from this call's previously recorded turns."""
    chat_context = llm.ChatContext.empty()
    for turn in context.conversation_history:
        chat_context.add_message(role=turn["role"], content=turn["content"])
    return chat_context


def _drain_complete_sentences(text: str) -> tuple[list[str], str]:
    """Split complete sentence strings while preserving decimals, times and abbreviations."""
    sentences: list[str] = []
    remainder = text
    while (cut := _first_sentence_cut(remainder)) is not None:
        sentence = remainder[:cut]
        if sentence.strip():
            sentences.append(sentence)
        remainder = remainder[cut:]
    return sentences, remainder


def _first_sentence_cut(text: str) -> int | None:
    """Return the first unambiguous sentence boundary, including Hindi danda."""
    for index, character in enumerate(text):
        if character in "?!।":
            cursor = index + 1
            while cursor < len(text) and text[cursor] in "?!।":
                cursor += 1
            while cursor < len(text) and text[cursor] in _CLOSING_PUNCTUATION:
                cursor += 1
            if cursor == len(text) or text[cursor].isspace():
                while cursor < len(text) and text[cursor].isspace():
                    cursor += 1
                return cursor
            continue

        if character != ".":
            continue
        if index + 1 < len(text) and text[index + 1] == ".":
            continue
        if index > 0 and index + 1 < len(text):
            if text[index - 1].isdigit() and text[index + 1].isdigit():
                continue
        if index == len(text) - 1 and index > 0 and text[index - 1].isdigit():
            continue
        if _is_abbreviation(text, index):
            continue

        cursor = index + 1
        while cursor < len(text) and text[cursor] in _CLOSING_PUNCTUATION:
            cursor += 1
        if cursor == len(text) or text[cursor].isspace():
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            return cursor
    return None


def _is_abbreviation(text: str, period_index: int) -> bool:
    """Identify common English abbreviations before treating a period as a sentence end."""
    prefix = text[:period_index].rstrip()
    match = re.search(r"([A-Za-z](?:[A-Za-z.]*)?)$", prefix)
    if match is None:
        return False
    token = match.group(1).casefold().rstrip(".")
    return token in _ABBREVIATIONS


class PresaleAgent(Agent):
    """CallSathi presale agent with saved history, YAML prompts and lead capture."""

    def __init__(
        self,
        context: ConversationContext,
        scenario: ScenarioConfig,
        llm_model: llm.LLM | None = None,
        transcript_logger: logging.Logger | None = None,
        booking_db_path: Path | str | None = None,
        call_record_writer: CallRecordWriter | None = None,
        chat_ctx: llm.ChatContext | None = None,
        stt_stream_number: int = 1,
    ) -> None:
        """Configure the LLM agent with the selected scenario and saved call history.

        chat_ctx and stt_stream_number are for a successor agent (see successor()); a new call
        builds its chat context from the ConversationContext and starts at stream 1.
        """
        self.conversation_context = context
        self.stt_stream_number = stt_stream_number
        self.scenario = scenario
        self.llm_model = llm_model or build_llm(scenario)
        self.seen_utterance_ids: set[str] = set()
        self.transcript_logger = transcript_logger or logging.getLogger("callsathi")
        self.call_record_writer = call_record_writer
        self.booking_db_path = (
            Path(booking_db_path)
            if booking_db_path is not None
            else Path(__file__).resolve().parents[1]
            / (
                scenario.booking.database_path
                if scenario.booking is not None
                else "data/callsathi.sqlite3"
            )
        )
        super().__init__(
            instructions=build_system_prompt(scenario),
            llm=self.llm_model,
            chat_ctx=chat_ctx if chat_ctx is not None else build_chat_context(context),
        )

    def successor(self) -> "PresaleAgent":
        """Return a fresh agent that carries this call on, for a new transcription stream.

        It shares the ConversationContext (language, counters, lead and booking state), the LLM,
        the record writer and the transcripts already seen, and copies this agent's chat history
        with its tool calls. The voice belongs to the session, so it is unchanged. It has no
        on_enter, so it does not greet.
        """
        agent = PresaleAgent(
            self.conversation_context,
            self.scenario,
            llm_model=self.llm_model,
            transcript_logger=self.transcript_logger,
            booking_db_path=self.booking_db_path,
            call_record_writer=self.call_record_writer,
            chat_ctx=self.chat_ctx.copy(),
            stt_stream_number=self.stt_stream_number + 1,
        )
        agent.seen_utterance_ids = self.seen_utterance_ids
        return agent

    async def on_user_turn_completed(
        self, turn_ctx: llm.ChatContext, new_message: llm.ChatMessage
    ) -> None:
        """Run the configured input scope gate before LiveKit requests an LLM reply."""
        await self.handle_user_text(
            new_message.raw_text_content or "",
            turn_ctx=turn_ctx,
            new_message=new_message,
        )

    async def handle_user_text(
        self,
        text: str,
        *,
        turn_ctx: llm.ChatContext | None = None,
        new_message: llm.ChatMessage | None = None,
        session: object | None = None,
    ) -> InputCheck:
        """Gate one caller turn, redirect clear violations, and fail open on gate errors."""
        result: InputCheck | None = None
        user_record_scheduled = False
        try:
            context = self.conversation_context
            runtime = context.runtime_state()
            if is_unclear_transcript(text, self.scenario.caller_handling.filler_words):
                user_record_scheduled = True
                await self._handle_unclear_turn(text, turn_ctx, new_message, session)
            runtime.unclear_turn_streak = 0
            result = check_input(text, self.scenario)
            triggers = self.scenario.escalation.triggers
            response_phrases: LocalizedPhrases | None = None
            if runtime.awaiting_escalation_response:
                if self._matches_escalation_phrases(text, triggers.sales_contact):
                    response_phrases = triggers.sales_contact
                    runtime.pending_response_instruction = (
                        "The caller chose the sales team's contact. Call get_sales_contact and "
                        "read its configured result. Do not claim to transfer the call."
                    )
                    runtime.awaiting_escalation_response = False
                elif self._matches_escalation_phrases(text, triggers.sales_call):
                    response_phrases = triggers.sales_call
                    if self.scenario.booking is not None:
                        runtime.escalation_booking_active = True
                        if (
                            runtime.pending_booking_prompt is None
                            and runtime.pending_booking_date_confirmation is None
                        ):
                            runtime.awaiting_explicit_booking_date = True
                            process_booking_turn(context, self.scenario, text)
                            if runtime.pending_booking_prompt is None:
                                clarify_line = (
                                    self.scenario.booking.prompts.escalation_clarify_full_date
                                )
                                runtime.pending_booking_prompt = clarify_line.model_dump()[
                                    context.current_language
                                ]
                        runtime.pending_response_instruction = None
                    else:
                        runtime.pending_response_instruction = (
                            "Sales-call booking is not configured. Call get_sales_contact and "
                            "read its configured result instead."
                        )
                    runtime.awaiting_escalation_response = False
                elif self._matches_escalation_phrases(text, triggers.decline):
                    response_phrases = triggers.decline
                    declined_line = self.scenario.escalation.lines.declined.model_dump()[
                        context.current_language
                    ]
                    runtime.pending_response_instruction = (
                        "The caller declined the escalation offer. Begin with this exact "
                        f"configured acknowledgement: {declined_line!r} Then continue normally "
                        "with any separate question, and do not repeat the offer."
                    )
                    runtime.awaiting_escalation_response = False
                else:
                    runtime.awaiting_escalation_response = False

            if response_phrases is not None:
                residual_text = self._remove_escalation_phrases(text, [response_phrases])
                residual_result = check_input(residual_text, self.scenario)
                if residual_result.match == "none":
                    result = InputCheck(None, "none", False)
                else:
                    result = InputCheck(
                        residual_result.topic,
                        "possible",
                        True,
                        residual_result.matched_phrase,
                        residual_result.restricted_part,
                    )

            self._save_user_turn_record(text, result, new_message)
            user_record_scheduled = True

            is_clear_out_of_scope = (
                result.match == "clear" and result.topic is not None and not result.has_allowed_part
            )
            if is_clear_out_of_scope:
                runtime.consecutive_out_of_scope_turns += 1
            else:
                runtime.consecutive_out_of_scope_turns = 0

            if result.match != "none" and result.topic is not None:
                violation = {
                    "turn": context.turn_count,
                    "topic": result.topic,
                    "layer": "input",
                    "caller_words": text,
                }
                runtime.scope_violations.append(violation)
                self.transcript_logger.warning(
                    "scope_violation turn=%s topic=%s layer=%s caller_words=%r",
                    violation["turn"],
                    violation["topic"],
                    violation["layer"],
                    violation["caller_words"],
                )

            # The abuse count is for the whole call: a polite turn in between does not reset it,
            # so a caller who alternates still reaches the warning and the goodbye.
            if self._matches_escalation_phrases(text, triggers.abuse):
                runtime.abusive_turn_count += 1
                line_config = self.scenario.escalation.lines
                if runtime.abusive_turn_count == 1:
                    line = line_config.calm.model_dump()[context.current_language]
                elif runtime.abusive_turn_count == 2:
                    line = line_config.warning.model_dump()[context.current_language]
                else:
                    line = line_config.goodbye.model_dump()[context.current_language]
                    runtime.end_call_after_reply = True
                await self._speak_configured_line(
                    text,
                    line,
                    turn_ctx=turn_ctx,
                    new_message=new_message,
                    session=session,
                    escalation_reason="abusive_language",
                )

            escalation_reason = None
            if self._matches_escalation_phrases(text, triggers.human_request):
                escalation_reason = "requested_person"
            elif self._matches_escalation_phrases(text, triggers.upset):
                escalation_reason = "caller_upset"
            elif runtime.consecutive_out_of_scope_turns >= 3:
                escalation_reason = "three_out_of_scope_questions"

            if escalation_reason is not None and not runtime.escalation_offer_used:
                runtime.escalation_offer_used = True
                runtime.awaiting_escalation_response = True
                offer = self.scenario.escalation.lines.offer.model_dump()[context.current_language]
                await self._speak_configured_line(
                    text,
                    offer,
                    turn_ctx=turn_ctx,
                    new_message=new_message,
                    session=session,
                    escalation_reason=escalation_reason,
                )

            if result.match == "none" or result.topic is None:
                return result

            topic = next(
                topic for topic in self.scenario.out_of_scope if topic.topic == result.topic
            )
            language = context.current_language
            if is_clear_out_of_scope:
                variants = topic.redirect_options.get(language) or [topic.redirects[language]]
                previous_index = runtime.last_scope_redirect_index.get(topic.topic, -1)
                redirect_index = (previous_index + 1) % len(variants)
                runtime.last_scope_redirect_index[topic.topic] = redirect_index
                redirect = variants[redirect_index]
                await self._speak_configured_line(
                    text, redirect, turn_ctx=turn_ctx, new_message=new_message, session=session
                )

            restricted_part = result.restricted_part or result.matched_phrase or text.strip()
            runtime.pending_scope_instruction = (
                f"The caller may be asking about the restricted {result.topic} part: "
                f"{restricted_part!r}. Answer any allowed part normally. Briefly redirect only "
                f"the restricted part, using a configured {language} redirect from the scenario."
            )
            return result
        except StopResponse:
            raise
        except Exception:
            if not user_record_scheduled:
                self._save_user_turn_record(
                    text,
                    result or InputCheck(None, "none", False),
                    new_message,
                    scope_result="unknown",
                )
            self.transcript_logger.exception(
                "scope_gate_failed; allowing the caller turn to reach the LLM"
            )
            return InputCheck(None, "none", False)

    async def _handle_unclear_turn(
        self,
        text: str,
        turn_ctx: llm.ChatContext | None,
        new_message: llm.ChatMessage | None,
        session: object | None,
    ) -> None:
        """Ask the caller to repeat; on the second unclear turn in a row, offer the other language.

        Always ends by raising StopResponse, so the LLM never answers a mumble.
        """
        context = self.conversation_context
        runtime = context.runtime_state()
        lines = self.scenario.caller_handling
        language = context.current_language
        other_language = "hi" if language == "en" else "en"
        runtime.unclear_turn_streak += 1
        if runtime.unclear_turn_streak >= 2 and other_language in self.scenario.languages:
            runtime.unclear_turn_streak = 0
            runtime.language_preference_asked = True
            runtime.awaiting_language_preference = True
            runtime.offered_language = other_language
            line = lines.other_language_offer.model_dump()[language]
            reason = "other_language_offer"
        else:
            line = lines.unclear_repeat.model_dump()[language]
            reason = "repeat_request"
        self._save_user_turn_record(
            text, InputCheck(None, "none", False), new_message, scope_result="unclear"
        )
        self.transcript_logger.info(
            "unclear_speech streak=%s action=%s language=%s",
            runtime.unclear_turn_streak,
            reason,
            language,
        )
        await self._speak_configured_line(
            text, line, turn_ctx=turn_ctx, new_message=new_message, session=session
        )

    def _save_user_turn_record(
        self,
        text: str,
        result: InputCheck,
        new_message: llm.ChatMessage | None,
        *,
        scope_result: str | None = None,
    ) -> None:
        """Attach gate metadata and queue a caller-turn record without waiting for disk I/O."""
        context = self.conversation_context
        turn_text = text.strip()
        history_index = context.latest_turn_index("user", turn_text)
        if history_index is None:
            context.add_user_turn(turn_text, context.current_language)
        label = scope_result or _scope_result_label(result)
        history_index = context.update_latest_turn_metadata(
            "user",
            turn_text,
            {"topic": result.topic, "scope_result": label},
        )
        if history_index is None:
            return
        if new_message is not None:
            metrics = {
                name: (
                    None
                    if new_message.metrics.get(name) is None
                    else new_message.metrics[name] * 1000
                )
                for name in (
                    "e2e_latency",
                    "transcription_delay",
                    "llm_node_ttft",
                    "tts_node_ttfb",
                )
            }
            context.attach_turn_metrics(
                "user",
                turn_text,
                {f"{name}_ms": value for name, value in metrics.items()},
                new_message.interrupted,
            )

    def _matches_escalation_phrases(self, text: str, phrases: LocalizedPhrases) -> bool:
        """Match configured English, Devanagari or Roman Hindi caller phrases."""
        normalized = normalize_text(text)
        for language_phrases in (phrases.en, phrases.hi, phrases.roman_hi):
            for phrase in language_phrases:
                candidate = normalize_text(phrase)
                if not candidate:
                    continue
                boundary = r"(?<![\w\u0900-\u097F])" + re.escape(candidate)
                if re.search(boundary + r"(?![\w\u0900-\u097F])", normalized):
                    return True
        return False

    def _remove_escalation_phrases(self, text: str, phrase_sets: list[LocalizedPhrases]) -> str:
        """Remove selected YAML option phrases to check any separate restricted question."""
        residual = normalize_text(text)
        for phrases in phrase_sets:
            for language_phrases in (phrases.en, phrases.hi, phrases.roman_hi):
                for phrase in language_phrases:
                    candidate = normalize_text(phrase)
                    if candidate:
                        boundary = r"(?<![\w\u0900-\u097F])" + re.escape(candidate)
                        residual = re.sub(boundary + r"(?![\w\u0900-\u097F])", " ", residual)
        return " ".join(residual.split())

    async def _speak_configured_line(
        self,
        text: str,
        line: str,
        *,
        turn_ctx: llm.ChatContext | None,
        new_message: llm.ChatMessage | None,
        session: object | None,
        escalation_reason: str | None = None,
    ) -> None:
        """Save an intercepted caller turn, speak its YAML line, and stop LLM generation."""
        context = self.conversation_context
        active_turn_ctx = turn_ctx or self.chat_ctx.copy()
        if new_message is not None:
            message_exists = any(
                isinstance(item, llm.ChatMessage) and item.id == new_message.id
                for item in active_turn_ctx.items
            )
            if not message_exists:
                active_turn_ctx.items.append(new_message)
        else:
            active_turn_ctx.add_message(role="user", content=text)

        latest_turn = context.conversation_history[-1] if context.conversation_history else None
        turn_text = text.strip()
        if not (
            latest_turn and latest_turn["role"] == "user" and latest_turn["content"] == turn_text
        ):
            context.add_user_turn(turn_text, context.current_language)
        if escalation_reason is not None:
            context.mark_escalated(escalation_reason)
        history_index = context.latest_turn_index("user", turn_text)
        if self.call_record_writer is not None and history_index is not None:
            self.call_record_writer.schedule_turn(history_index)
        await self.update_chat_ctx(active_turn_ctx)

        active_session = session or self.session
        speech = active_session.say(line, allow_interruptions=False)
        await speech.wait_for_playout()
        raise StopResponse()

    @function_tool(
        description=(
            "Save business and lead details explicitly provided or corrected by the caller. "
            "Pass every newly provided field together; never guess missing values. Contact names "
            "and phone numbers remain pending until the caller confirms the readback."
        )
    )
    async def save_lead_details(
        self,
        company: str | None = None,
        industry: str | None = None,
        team_size: str | int | None = None,
        calls_per_day: str | int | None = None,
        call_types: str | list[str] | None = None,
        current_tool: str | None = None,
        pain_points: str | list[str] | None = None,
        contact_name: str | None = None,
        contact_phone: str | None = None,
    ) -> str:
        """Save caller details, normalizing counts and requiring contact confirmation.

        Args:
            company: The caller's company or business name, if given.
            industry: The caller's industry or business type, if given.
            team_size: The caller's team size as digits or spoken number words.
            calls_per_day: The caller's daily call count as digits or spoken number words.
            call_types: One or more types of customer calls the caller handles.
            current_tool: The tool the caller currently uses for calls or scheduling.
            pain_points: One or more caller-described problems with handling calls.
            contact_name: The caller's name, to be read back and confirmed before saving.
            contact_phone: An Indian phone number, to be validated and confirmed before saving.
        """
        return save_lead_values(
            self.conversation_context,
            self.scenario,
            self.conversation_context.current_language,
            company=company,
            industry=industry,
            team_size=team_size,
            calls_per_day=calls_per_day,
            call_types=call_types,
            current_tool=current_tool,
            pain_points=pain_points,
            contact_name=contact_name,
            contact_phone=contact_phone,
        )

    @function_tool(
        description=(
            "Find up to three free CallSathi follow-up meeting slots. Use an ISO date only after "
            "the caller has confirmed the full weekday and date. Never say internal slot ids aloud."
        )
    )
    async def check_slots(self, requested_date: str | None = None) -> str:
        """Return up to three available slots, formatted with full IST dates and times."""
        booking_config = self.scenario.booking
        if booking_config is None:
            return "Meeting booking is not configured for this scenario."
        runtime = self.conversation_context.runtime_state()
        if runtime.pending_booking_date_confirmation is not None:
            return booking_config.prompts.date_confirmation_required.model_dump()[
                self.conversation_context.current_language
            ]
        selected_date = requested_date or runtime.confirmed_booking_date
        if (
            runtime.confirmed_booking_date is not None
            and selected_date != runtime.confirmed_booking_date
        ):
            return "Only check the calendar date the caller explicitly confirmed."
        try:
            # In a worker thread: a busy database must not freeze this call's audio loop.
            slots = await asyncio.to_thread(
                get_available_slots, self.booking_db_path, selected_date, limit=3
            )
        except (sqlite3.Error, OSError):
            return self._booking_database_error()
        except ValueError:
            return booking_config.prompts.clarify_full_date.model_dump()[
                self.conversation_context.current_language
            ]
        except Exception:
            self.transcript_logger.exception("booking_tool_failed tool=check_slots")
            return self._booking_database_error()
        language = self.conversation_context.current_language
        if not slots:
            if runtime.escalation_booking_active:
                return await self.get_sales_contact()
            return booking_config.prompts.no_slots.model_dump()[language]
        runtime.confirmed_offered_slot_ids.clear()
        runtime.confirmed_booking_slot_id = None
        runtime.offered_booking_slots = [
            {
                "slot_id": slot.slot_id,
                "start_utc": slot.start_utc.isoformat(),
                "end_utc": slot.end_utc.isoformat(),
                "label_en": slot.label("en"),
                "label_hi": slot.label("hi"),
            }
            for slot in slots
        ]
        options: list[str] = []
        for number, slot in enumerate(slots, start=1):
            if runtime.escalation_booking_active:
                label = booking_config.prompts.escalation_call_slot.model_dump()[language].format(
                    slot=slot.label(language)
                )
            else:
                label = slot.label(language)
            options.append(f"Option {number}: {label} [internal slot_id={slot.slot_id}]")
        return "\n".join(options)

    @function_tool(
        description=(
            "Book one of the offered slots only after the caller explicitly confirms that exact "
            "date and time. Then return the configured voice reference line. Never offer email "
            "or text."
        )
    )
    async def book_meeting(self, slot_id: int) -> str:
        """Book only the exact slot confirmed in this call and return its spoken reference."""
        booking_config = self.scenario.booking
        if booking_config is None:
            return "Meeting booking is not configured for this scenario."
        context = self.conversation_context
        runtime = context.runtime_state()
        if runtime.confirmed_booking_slot_id != slot_id:
            return booking_config.prompts.booking_confirmation_required.model_dump()[
                context.current_language
            ]
        if not any(int(slot["slot_id"]) == slot_id for slot in runtime.offered_booking_slots):
            # A selected slot is removed from the offer list only after its confirmation prompt.
            if slot_id not in runtime.confirmed_offered_slot_ids:
                return booking_config.prompts.slot_not_offered.model_dump()[
                    context.current_language
                ]
        try:
            booking = await asyncio.to_thread(
                create_booking,
                self.booking_db_path,
                slot_id,
                confirmed=True,
                caller_name=(
                    str(context.entities_extracted["contact_name"])
                    if context.entities_extracted.get("contact_name")
                    else None
                ),
                caller_phone=(
                    str(context.entities_extracted["contact_phone"])
                    if context.entities_extracted.get("contact_phone")
                    else None
                ),
                escalation_reason=(
                    context.escalation_reason if runtime.escalation_booking_active else None
                ),
            )
        except SlotUnavailableError:
            runtime.confirmed_booking_slot_id = None
            if runtime.escalation_booking_active:
                return await self.get_sales_contact()
            return booking_config.prompts.no_slots.model_dump()[context.current_language]
        except (sqlite3.Error, OSError):
            runtime.confirmed_booking_slot_id = None
            return self._booking_database_error()
        except Exception:
            self.transcript_logger.exception("booking_tool_failed tool=book_meeting")
            runtime.confirmed_booking_slot_id = None
            return self._booking_database_error()
        runtime.confirmed_booking_slot_id = None
        runtime.confirmed_booking_date = None
        runtime.confirmed_offered_slot_ids.discard(slot_id)
        runtime.booking_references.add(booking.reference)
        runtime.latest_booking_reference = booking.reference
        reference_line = booking_config.prompts.booking_reference.model_dump()[
            context.current_language
        ]
        return reference_line.format(reference=booking.reference)

    @function_tool(description="Read the configured CallSathi sales contact for the caller.")
    async def get_sales_contact(self) -> str:
        """Return the configured sales team name and any configured phone number."""
        booking_config = self.scenario.booking
        if booking_config is None:
            return "Sales contact is not configured for this scenario."
        contact = booking_config.sales_contact
        if contact.phone:
            line = booking_config.prompts.sales_contact_details.model_dump()[
                self.conversation_context.current_language
            ]
            return line.format(sales_contact=contact.name, phone=contact.phone)
        line = booking_config.prompts.sales_contact_no_phone.model_dump()[
            self.conversation_context.current_language
        ]
        return line.format(sales_contact=contact.name)

    def _booking_database_error(self) -> str:
        """Return the YAML apology with the configured sales contact after a database error."""
        booking_config = self.scenario.booking
        if booking_config is None:
            return "I’m sorry, I could not complete the booking."
        contact = booking_config.sales_contact
        name = contact.name
        if contact.phone:
            name = f"{name}, phone {contact.phone}"
        line = booking_config.prompts.database_error.model_dump()[
            self.conversation_context.current_language
        ]
        return line.format(sales_contact=name)

    async def stt_node(
        self, audio: AsyncIterable[rtc.AudioFrame], model_settings: ModelSettings
    ) -> AsyncGenerator[stt.SpeechEvent, None]:
        """Save final caller speech and log its language decision before forwarding events."""
        # LiveKit calls this once per transcription pipeline, and the default node below opens
        # a new STT stream for it, so this line marks each new Sarvam stream (Phase 28).
        self.transcript_logger.info(
            "stt_stream_opened stream=%d language=%s",
            self.stt_stream_number,
            self.conversation_context.current_language,
        )
        async for event in Agent.default.stt_node(self, audio, model_settings):
            stored = handle_transcript_event(
                self.conversation_context,
                event,
                self.seen_utterance_ids,
                self.transcript_logger,
            )
            if stored and event.alternatives:
                alternative = event.alternatives[0]
                confidence = (alternative.metadata or {}).get("language_confidence")
                normalized_confidence = (
                    confidence
                    if isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
                    else None
                )
                self.conversation_context.update_latest_turn_metadata(
                    "user",
                    alternative.text.strip(),
                    {"detection_confidence": normalized_confidence},
                )
                self.process_language_turn(
                    alternative.text,
                    alternative.language,
                    normalized_confidence,
                )
            yield event

    def evaluate_language(
        self,
        text: str,
        detected_language: str | None,
        confidence: float | None,
    ) -> LanguageDecision:
        """Decide and log one transcript's language without applying the decision."""
        context = self.conversation_context
        previous_streak = context.unsupported_language_streak()
        decision = decide_language(
            text,
            detected_language,
            confidence,
            context.current_language,
            confidence_threshold=self.scenario.language_detection.confidence_threshold,
            minimum_word_count=self.scenario.language_detection.minimum_word_count,
            unsupported_language_streak=previous_streak,
        )
        if decision.reason in {
            "unsupported_language_first_occurrence",
            "unsupported_language_repeated",
        }:
            context.set_unsupported_language_streak(previous_streak + 1)
        else:
            context.set_unsupported_language_streak(0)
        self.transcript_logger.info(
            "language_decision action=%s target=%s detected_language=%s confidence=%s "
            "current_language=%s reason=%s",
            decision.action,
            decision.target_language,
            detected_language,
            confidence,
            context.current_language,
            decision.reason,
        )
        return decision

    def process_language_turn(
        self,
        text: str,
        detected_language: str | None,
        confidence: float | None,
    ) -> LanguageDecision:
        """Resolve preference answers, queue YAML prompts, and apply valid language switches."""
        runtime = self.conversation_context.runtime_state()
        if is_unclear_transcript(text, self.scenario.caller_handling.filler_words):
            # A mumble must not answer a pending language question or change the language.
            return LanguageDecision("stay", None, "unclear_speech")
        if runtime.awaiting_escalation_response and self._matches_escalation_phrases(
            text, self.scenario.escalation.triggers.sales_call
        ):
            runtime.escalation_booking_active = self.scenario.booking is not None
        process_lead_turn(self.conversation_context, self.scenario, text)
        if runtime.awaiting_language_preference:
            deferred_booking_text = runtime.pending_booking_request_text
            runtime.pending_booking_request_text = None
            decision = self._resolve_language_preference(text)
            if deferred_booking_text is not None:
                process_booking_turn(
                    self.conversation_context, self.scenario, deferred_booking_text
                )
            return decision

        decision = self.evaluate_language(text, detected_language, confidence)
        if decision.reason in {
            "explicit_language_request",
            "explicit_request_already_current",
        }:
            runtime.language_preference_asked = True
            if decision.action == "switch" and decision.target_language is not None:
                self.apply_language(decision.target_language)
            process_booking_turn(self.conversation_context, self.scenario, text)
            return decision

        if decision.action == "ask":
            if has_booking_request(text):
                runtime.pending_booking_request_text = text
            self._queue_language_preference(text, "uncertain_detection")
            return decision

        if not runtime.language_preference_asked and self._is_hindi_sentence(
            text, detected_language, decision
        ):
            if has_booking_request(text):
                runtime.pending_booking_request_text = text
            self._queue_language_preference(text, "first_hindi_sentence")
            return LanguageDecision("ask", None, "first_hindi_sentence_preference")

        if decision.action == "switch" and decision.target_language is not None:
            self.apply_language(decision.target_language)
        process_booking_turn(self.conversation_context, self.scenario, text)
        return decision

    def _queue_language_preference(self, text: str, reason: str) -> None:
        """Queue one localized YAML question and remember any caller question to answer later."""
        context = self.conversation_context
        runtime = context.runtime_state()
        runtime.language_preference_asked = True
        runtime.awaiting_language_preference = True
        runtime.pending_language_prompt = self.scenario.languages[
            context.current_language
        ].language_preference_question
        if self._contains_question(text):
            runtime.pending_question_after_language = text
        self.transcript_logger.info(
            "language_preference_prompt reason=%s language=%s",
            reason,
            context.current_language,
        )

    def _resolve_language_preference(self, text: str) -> LanguageDecision:
        """Accept either-language preference answers and fall back without repeating the prompt."""
        context = self.conversation_context
        runtime = context.runtime_state()
        current_language = context.current_language
        selected_language = self._parse_language_preference(text, current_language)
        offered_language = runtime.offered_language
        runtime.offered_language = None
        if selected_language is None and offered_language is not None:
            # A yes/no answer to "Would it be easier in Hindi?" names no language itself.
            words = self.scenario.caller_handling
            if self._matches_escalation_phrases(text, words.no_words):
                selected_language = current_language
            elif self._matches_escalation_phrases(text, words.yes_words):
                selected_language = offered_language
        if self._contains_question(text):
            runtime.pending_question_after_language = text

        if selected_language is None:
            runtime.pending_response_instruction = (
                "The caller's language-choice answer was unclear. Continue in the current language "
                "and do not repeat the language-preference question."
            )
            decision = LanguageDecision("stay", None, "unclear_language_preference_answer")
        else:
            if selected_language != current_language:
                self.apply_language(selected_language)
            runtime.pending_response_instruction = (
                "The caller has settled the language preference. Continue in the current language "
                "and do not ask the language-preference question again."
            )
            decision = LanguageDecision(
                "switch" if selected_language != current_language else "stay",
                selected_language if selected_language != current_language else None,
                "language_preference_answer",
            )

        runtime.awaiting_language_preference = False
        runtime.pending_language_prompt = None
        context.set_unsupported_language_streak(0)
        self.transcript_logger.info(
            "language_preference_answer selected=%s current=%s clear=%s",
            selected_language,
            context.current_language,
            selected_language is not None,
        )
        return decision

    def _parse_language_preference(self, text: str, current_language: str) -> str | None:
        """Parse English, Hindi and either-language answers without using STT language labels."""
        lowered = text.lower()
        any_language_patterns = (
            r"\b(?:koi bhi|koee bhi|whichever|either|any|whatever)\b",
            r"कोई भी|जो भी",
        )
        if any(re.search(pattern, lowered) for pattern in any_language_patterns):
            return current_language

        english_patterns = (r"\benglish\b", r"\b(?:angrezi|inglish)\b", r"अंग्रेज़ी|अंग्रेजी|इंग्लिश")
        if any(re.search(pattern, lowered) for pattern in english_patterns):
            return "en"

        hindi_patterns = (r"\bhindi\b", r"\bhindee\b", r"हिंदी|हिन्दी")
        if any(re.search(pattern, lowered) for pattern in hindi_patterns):
            return "hi"
        return None

    def _is_hindi_sentence(
        self,
        text: str,
        detected_language: str | None,
        decision: LanguageDecision,
    ) -> bool:
        """Recognize a Hindi sentence from STT, Devanagari, or multiple Roman Hindi cues."""
        if decision.target_language == "hi":
            return True
        words = re.findall(r"[a-z]+|[\u0900-\u097f]+", text.lower())
        if len(words) < self.scenario.language_detection.minimum_word_count:
            return False
        detected_base = (detected_language or "").lower().replace("_", "-").split("-", 1)[0]
        if detected_base in {"hi", "ur", "hindi", "urdu"}:
            return True
        if re.search(r"[\u0900-\u097f]", text):
            return True
        roman_hindi_cues = {
            "aap",
            "aapka",
            "aapki",
            "aapke",
            "baat",
            "chahiye",
            "hai",
            "hain",
            "hoon",
            "kya",
            "kijiye",
            "karna",
            "karni",
            "karein",
            "mein",
            "mera",
            "meri",
            "mujhe",
            "nahi",
            "nahin",
            "sakti",
            "sakte",
            "kaise",
            "kaun",
            "kitna",
            "kitni",
            "hum",
            "hamara",
            "hamari",
            "hamare",
        }
        return len(set(words) & roman_hindi_cues) >= 2

    def _contains_question(self, text: str) -> bool:
        """Recognize common English and Hindi questions even without a question mark."""
        if "?" in text or "？" in text:
            return True
        words = set(re.findall(r"[a-z]+", text.lower()))
        english_question_words = {"what", "how", "who", "when", "where", "why", "which"}
        hindi_question_words = {"kya", "kaise", "kahan", "kab", "kyon", "kitna", "kitni"}
        if words & english_question_words or words & hindi_question_words:
            return True
        return bool(re.search(r"क्या|कैसे|कहाँ|कब|क्यों|कितना|कितनी|कितने|कौन", text))

    def apply_language(self, language: str) -> None:
        """Change the active TTS language and speaker, then record the context switch."""
        if language not in self.scenario.languages:
            raise ValueError(f"Scenario {self.scenario.scenario!r} has no {language!r} language")
        context = self.conversation_context
        if language == context.current_language:
            return
        activity = self._get_activity_or_raise()
        session_tts = activity.session.tts
        if session_tts is None:
            raise RuntimeError("Cannot switch language because the session has no TTS engine")
        language_config = self.scenario.languages[language]
        # The fallback wrapper does not pass option changes on, so update every voice inside it.
        voices = list(getattr(session_tts, "voices", None) or [session_tts])
        for voice in voices:
            voice.update_options(
                target_language_code=language_config.code,
                speaker=language_config.voice,
                pace=language_config.pace,
            )
        context.record_language_switch(language)
        self.transcript_logger.info(
            "language_switch from=%s to=%s speaker=%s language_code=%s voices_updated=%d",
            context.language_history[-1]["from"],
            language,
            language_config.voice,
            language_config.code,
            len(voices),
        )

    def _language_instruction(self, language: str) -> str:
        """Return the language-specific reply instruction for one LLM request."""
        if language == "hi":
            return (
                "Reply only in Hindi written in Devanagari. Keep common business words such as "
                "calendar, demo, and team in English. Always address the caller respectfully as "
                "aap (आप), use feminine verbs only about yourself, and use plural verbs such as "
                "बताइए or बताएँगे for the caller."
            )
        if language == "en":
            return "Reply only in English."
        raise ValueError(f"Unsupported reply language {language!r}")

    def _update_gentle_mode_from_previous_turn(self) -> bool:
        """Consume only the previous caller turn's already saved sentiment, without waiting."""
        context = self.conversation_context
        runtime = context.runtime_state()
        previous_turn_number = context.turn_count - 1
        if previous_turn_number < 1 or previous_turn_number <= runtime.gentle_last_processed_turn:
            return runtime.gentle_mode

        caller_turns = [
            turn for turn in context.conversation_history if turn.get("role") == "user"
        ]
        if previous_turn_number > len(caller_turns):
            return runtime.gentle_mode

        previous_turn = caller_turns[previous_turn_number - 1]
        runtime.gentle_last_processed_turn = previous_turn_number
        sentiment = previous_turn.get("sentiment")
        if sentiment == "negative":
            runtime.gentle_mode = True
            runtime.gentle_nonnegative_streak = 0
        elif sentiment in {"positive", "neutral"} and runtime.gentle_mode:
            runtime.gentle_nonnegative_streak += 1
            if runtime.gentle_nonnegative_streak >= 2:
                runtime.gentle_mode = False
                runtime.gentle_nonnegative_streak = 0
        return runtime.gentle_mode

    def _gentle_mode_instruction(self) -> str:
        """Return the single short reply instruction used while gentle mode is active."""
        return (
            "GENTLE MODE: Keep this reply shorter than usual, acknowledge the caller's problem "
            "first, and ask at most one question."
        )

    def llm_node(
        self,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        model_settings: ModelSettings,
    ) -> AsyncGenerator[llm.ChatChunk | str | FlushSentinel, None]:
        """Stream only checked LLM sentences while preserving tool-call chunks."""
        runtime = self.conversation_context.runtime_state()
        gentle_mode = self._update_gentle_mode_from_previous_turn()
        if runtime.pending_language_prompt is not None:
            prompt = runtime.pending_language_prompt
            runtime.pending_language_prompt = None
            return self._single_reply(prompt)
        if runtime.pending_booking_prompt is not None:
            prompt = runtime.pending_booking_prompt
            runtime.pending_booking_prompt = None
            return self._single_reply(prompt)

        activity = self._get_activity_or_raise()
        instruction = self._language_instruction(self.conversation_context.current_language)
        instruction += "\n" + lead_capture_instruction(self.conversation_context, self.scenario)
        instruction += "\n" + booking_system_instruction(self.conversation_context, self.scenario)
        if gentle_mode:
            instruction += "\n" + self._gentle_mode_instruction()
        if runtime.pending_response_instruction is not None:
            instruction += " " + runtime.pending_response_instruction
            runtime.pending_response_instruction = None
        if runtime.pending_scope_instruction is not None:
            instruction += "\n" + runtime.pending_scope_instruction
            runtime.pending_scope_instruction = None
        if runtime.pending_question_after_language is not None:
            instruction += (
                " Answer the caller's pending question now: "
                + runtime.pending_question_after_language
            )
            runtime.pending_question_after_language = None
        request_chat_ctx = chat_ctx.copy()
        # Appended last, right after the caller's words, so the reply language is what the model
        # reads last (created_at=0 put it before the system prompt and its Hindi facts).
        request_chat_ctx.add_message(role="system", content=instruction)
        return self._with_hold_phrase(
            self._guard_output_stream(
                self._chat_stream(
                    request_chat_ctx,
                    tools,
                    model_settings,
                    activity.session.conn_options.llm_conn_options,
                )
            )
        )

    async def _with_hold_phrase(
        self, source: AsyncIterable[llm.ChatChunk | str | FlushSentinel]
    ) -> AsyncGenerator[llm.ChatChunk | str | FlushSentinel, None]:
        """Say the YAML hold phrase once per caller turn if no reply text starts in time."""
        context = self.conversation_context
        runtime = context.runtime_state()
        reliability = self.scenario.reliability
        loop = asyncio.get_running_loop()
        deadline = loop.time() + reliability.hold_after_seconds
        iterator = aiter(source)
        reply_started = False
        pending: asyncio.Future[llm.ChatChunk | str | FlushSentinel] | None = None
        try:
            while True:
                pending = asyncio.ensure_future(anext(iterator))
                if not reply_started and runtime.hold_phrase_turn != context.turn_count:
                    done, _ = await asyncio.wait(
                        {pending}, timeout=max(0.0, deadline - loop.time())
                    )
                    if not done:
                        runtime.hold_phrase_turn = context.turn_count
                        self.transcript_logger.info(
                            "hold_phrase turn=%d after_seconds=%s",
                            context.turn_count,
                            reliability.hold_after_seconds,
                        )
                        yield reliability.hold_phrase.model_dump()[context.current_language]
                try:
                    item = await pending
                except StopAsyncIteration:
                    break
                pending = None
                if (isinstance(item, str) and item.strip()) or (
                    isinstance(item, llm.ChatChunk) and item.delta and item.delta.content
                ):
                    reply_started = True
                yield item
        finally:
            if pending is not None and not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            close = getattr(source, "aclose", None)
            if close is not None:
                await close()

    async def _guard_output_stream(
        self, source: AsyncIterable[llm.ChatChunk | str | FlushSentinel]
    ) -> AsyncGenerator[llm.ChatChunk | str | FlushSentinel, None]:
        """Buffer model text to sentence boundaries and gate it before it reaches TTS."""
        buffer = ""
        try:
            async for item in source:
                if isinstance(item, str):
                    buffer += item
                    sentences, buffer = _drain_complete_sentences(buffer)
                    for sentence in sentences:
                        blocked = self._output_redirect_if_blocked(sentence)
                        if blocked is not None:
                            yield blocked
                            return
                        yield sentence
                    continue

                if not isinstance(item, llm.ChatChunk) or item.delta is None:
                    yield item
                    continue

                delta = item.delta
                if not delta.content:
                    yield item
                    continue

                if delta.tool_calls:
                    yield item.model_copy(
                        update={"delta": delta.model_copy(update={"content": None})}
                    )

                buffer += delta.content
                sentences, buffer = _drain_complete_sentences(buffer)
                for sentence in sentences:
                    blocked = self._output_redirect_if_blocked(sentence)
                    if blocked is not None:
                        yield blocked
                        return
                    yield sentence

                if not delta.tool_calls and (delta.role is not None or delta.extra or item.usage):
                    yield item.model_copy(
                        update={"delta": delta.model_copy(update={"content": None})}
                    )
                elif delta.tool_calls and item.usage:
                    yield llm.ChatChunk(id=item.id, usage=item.usage)

            if buffer.strip():
                remainder = buffer.strip()
                blocked = self._output_redirect_if_blocked(remainder)
                if blocked is not None:
                    yield blocked
                else:
                    yield remainder
        finally:
            close = getattr(source, "aclose", None)
            if close is not None:
                await close()

    def _output_redirect_if_blocked(self, sentence: str) -> str | None:
        """Return a configured redirect when the checker blocks or cannot assess a sentence."""
        context = self.conversation_context
        try:
            result = check_output(sentence, context, self.scenario)
        except Exception:
            self.transcript_logger.exception(
                "output_scope_check_failed; blocking sentence and using YAML redirect"
            )
            result = OutputCheck(False, "output_check_failed", "checker_error")

        if result.allowed:
            return None

        runtime = context.runtime_state()
        caller_words = next(
            (
                str(turn["content"])
                for turn in reversed(context.conversation_history)
                if turn["role"] == "user"
            ),
            "",
        )
        violation = {
            "turn": context.turn_count,
            "topic": result.topic or "output_check_failed",
            "layer": "output",
            "caller_words": caller_words,
            "assistant_sentence": sentence,
        }
        runtime.scope_violations.append(violation)
        self.transcript_logger.warning(
            "scope_violation turn=%s topic=%s layer=output caller_words=%r "
            "assistant_sentence=%r reason=%s",
            violation["turn"],
            violation["topic"],
            violation["caller_words"],
            sentence,
            result.reason,
        )
        return self._output_redirect(result.topic)

    def _output_redirect(self, topic_name: str | None) -> str:
        """Select the current-language YAML redirect for a blocked output sentence."""
        context = self.conversation_context
        language = context.current_language
        if topic_name in {"unapproved_integration", "output_check_failed"}:
            configured = self.scenario.output_guardrail_redirect
            if configured is not None:
                return getattr(configured, language)

        topic = next(
            (topic for topic in self.scenario.out_of_scope if topic.topic == topic_name), None
        )
        if topic is None:
            topic = next(
                (topic for topic in self.scenario.out_of_scope if topic.topic == "unrelated"),
                self.scenario.out_of_scope[0],
            )
        variants = topic.redirect_options.get(language) or [topic.redirects[language]]
        runtime = context.runtime_state()
        previous_index = runtime.last_scope_redirect_index.get(topic.topic, -1)
        redirect_index = (previous_index + 1) % len(variants)
        runtime.last_scope_redirect_index[topic.topic] = redirect_index
        return variants[redirect_index]

    async def _single_reply(
        self, text: str
    ) -> AsyncGenerator[llm.ChatChunk | str | FlushSentinel, None]:
        """Yield one exact YAML line without asking the LLM to paraphrase it."""
        yield text

    async def _chat_stream(
        self,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        model_settings: ModelSettings,
        conn_options: APIConnectOptions,
    ) -> AsyncGenerator[llm.ChatChunk | str | FlushSentinel, None]:
        """Yield response chunks from the configured model, preserving LiveKit tool settings."""
        async with self.llm_model.chat(
            chat_ctx=chat_ctx,
            tools=tools,
            conn_options=conn_options,
            tool_choice=model_settings.tool_choice,
        ) as stream:
            async for chunk in stream:
                yield chunk
