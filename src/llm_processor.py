"""Build the configured Sarvam LLM and a context-aware CallSathi agent."""

import logging
from collections.abc import AsyncGenerator, AsyncIterable

from livekit import rtc
from livekit.agents import (
    Agent,
    APIConnectOptions,
    FlushSentinel,
    ModelSettings,
    llm,
    stt,
)
from livekit.plugins import sarvam

from config.scenario import ScenarioConfig, load_scenario
from src.conversation_manager import ConversationContext
from src.language_detector import LanguageDecision, decide_language
from src.stt_engine import handle_transcript_event


def build_llm(scenario: ScenarioConfig | None = None) -> sarvam.LLM:
    """Create Sarvam's conversation model with temperature and token limits from YAML."""
    selected = scenario or load_scenario()
    return sarvam.LLM(
        model="sarvam-105b-conversations",
        temperature=selected.limits.temperature,
        max_tokens=selected.limits.max_tokens,
    )


def build_chat_context(context: ConversationContext) -> llm.ChatContext:
    """Create a LiveKit chat context from this call's previously recorded turns."""
    chat_context = llm.ChatContext.empty()
    for turn in context.conversation_history:
        chat_context.add_message(role=turn["role"], content=turn["content"])
    return chat_context


class PresaleAgent(Agent):
    """CallSathi presale agent seeded with the call history and temporary instructions."""

    def __init__(
        self,
        context: ConversationContext,
        scenario: ScenarioConfig,
        llm_model: llm.LLM | None = None,
        transcript_logger: logging.Logger | None = None,
        reply_language: str | None = None,
    ) -> None:
        """Configure the LLM agent with the selected scenario and saved call history."""
        self.conversation_context = context
        self.scenario = scenario
        self.reply_language = reply_language or context.current_language
        self.llm_model = llm_model or build_llm(scenario)
        self.seen_utterance_ids: set[str] = set()
        self.transcript_logger = transcript_logger or logging.getLogger("callsathi")
        super().__init__(
            instructions=self._temporary_prompt(),
            llm=self.llm_model,
            chat_ctx=build_chat_context(context),
        )

    async def stt_node(
        self, audio: AsyncIterable[rtc.AudioFrame], model_settings: ModelSettings
    ) -> AsyncGenerator[stt.SpeechEvent, None]:
        """Save final caller speech and log its language decision before forwarding events."""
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
                self.evaluate_language(
                    alternative.text,
                    alternative.language,
                    confidence
                    if isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
                    else None,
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

    def _temporary_prompt(self) -> str:
        """Return the short Phase 8 prompt that Phase 14 will replace."""
        instructions = (
            "You are a polite assistant for CallSathi. Use at most two short sentences, ask at "
            "most one question per turn, and do not use lists or symbols. Be accurate and use "
            "earlier conversation details when helpful. "
        )
        if self.reply_language == "hi":
            return instructions + (
                "Reply only in Hindi written in Devanagari. Keep common business words such as "
                "calendar, demo, and team in English. Always address the caller respectfully as "
                "aap (आप), and use feminine verbs when speaking about yourself."
            )
        return instructions + "Reply only in English."

    def llm_node(
        self,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        model_settings: ModelSettings,
    ) -> AsyncGenerator[llm.ChatChunk | str | FlushSentinel, None]:
        """Stream Sarvam's response using LiveKit's current model settings and history."""
        activity = self._get_activity_or_raise()
        return self._chat_stream(
            chat_ctx,
            tools,
            model_settings,
            activity.session.conn_options.llm_conn_options,
        )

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
