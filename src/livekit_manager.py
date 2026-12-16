"""Set up LiveKit sessions and speak the configured opening greeting."""

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterable, Callable
from contextvars import Token

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    ModelSettings,
    cli,
    llm,
    stt,
)

from config.scenario import ScenarioConfig, load_scenario
from src.conversation_manager import ConversationContext
from src.logging_setup import configure_logging, reset_conversation_id, set_conversation_id
from src.stt_engine import build_stt
from src.tts_engine import build_tts


def handle_transcript_event(
    context: ConversationContext,
    event: stt.SpeechEvent,
    seen_utterance_ids: set[str],
    transcript_logger: logging.Logger,
) -> bool:
    """Log interim text and store each nonempty final transcript once; return if stored."""
    if not event.alternatives:
        return False
    transcript = event.alternatives[0].text.strip()
    if event.type == stt.SpeechEventType.INTERIM_TRANSCRIPT:
        if transcript:
            transcript_logger.debug("Partial transcript: %s", transcript)
        return False
    if event.type != stt.SpeechEventType.FINAL_TRANSCRIPT or not transcript:
        return False
    speech_data = event.alternatives[0]
    utterance_index = (speech_data.metadata or {}).get("utterance_idx")
    utterance_id = (
        f"{event.request_id}:{utterance_index}"
        if utterance_index is not None
        else f"{speech_data.start_time}:{speech_data.end_time}:{transcript}"
    )
    if utterance_id in seen_utterance_ids:
        return False
    seen_utterance_ids.add(utterance_id)
    context.add_user_turn(transcript, context.current_language)
    return True


class TranscriptionAgent(Agent):
    """Agent pipeline that records STT events and suppresses LLM replies."""

    def __init__(
        self,
        context: ConversationContext,
        seen_utterance_ids: set[str],
        transcript_logger: logging.Logger,
    ) -> None:
        """Attach this call's conversation state and transcript deduplication set."""
        super().__init__(instructions="", llm=None)
        self.context = context
        self.seen_utterance_ids = seen_utterance_ids
        self.transcript_logger = transcript_logger

    async def stt_node(
        self, audio: AsyncIterable[rtc.AudioFrame], model_settings: ModelSettings
    ) -> AsyncGenerator[stt.SpeechEvent, None]:
        """Observe interim/final recognition events before forwarding them to LiveKit."""
        async for event in Agent.default.stt_node(self, audio, model_settings):
            handle_transcript_event(
                self.context, event, self.seen_utterance_ids, self.transcript_logger
            )
            yield event

    def llm_node(
        self,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        model_settings: ModelSettings,
    ) -> AsyncGenerator[str, None]:
        """Return an empty text stream so this transcription-only phase never answers."""

        async def no_response() -> AsyncGenerator[str, None]:
            """Produce no text for the disabled response stage."""
            if False:
                yield ""

        return no_response()


async def run_call(
    job_ctx: JobContext,
    scenario: ScenarioConfig | None = None,
    tts_factory: Callable[..., object] = build_tts,
    stt_factory: Callable[..., object] = build_stt,
    session_factory: Callable[..., AgentSession] = AgentSession,
) -> ConversationContext:
    """Join the caller's room, speak one greeting, and release session resources."""
    selected = scenario or load_scenario()
    caller_left = asyncio.Event()
    caller_identity: str | None = None

    def on_participant_disconnected(participant: object) -> None:
        """Wake the call handler when its caller leaves the room."""
        if getattr(participant, "identity", None) == caller_identity:
            caller_left.set()

    job_ctx.room.on("participant_disconnected", on_participant_disconnected)
    session: AgentSession | None = None
    log_token: Token[str | None] | None = None
    try:
        participant = await job_ctx.wait_for_participant()
        caller_identity = participant.identity
        context = ConversationContext(
            conversation_id=job_ctx.room.name or participant.identity,
            current_language="en",
            scenario=selected.scenario,
        )
        logger = configure_logging()
        log_token = set_conversation_id(context.conversation_id)
        seen_utterance_ids: set[str] = set()
        session = session_factory(
            stt=stt_factory(selected),
            tts=tts_factory("en", selected),
            vad=None,
            turn_detection="stt",
        )
        await session.start(
            agent=TranscriptionAgent(context, seen_utterance_ids, logger),
            room=job_ctx.room,
        )
        greeting = selected.languages["en"].greeting
        speech = session.say(greeting)
        await speech.wait_for_playout()
        context.add_assistant_turn(greeting, "en")
        await caller_left.wait()
        return context
    finally:
        if log_token is not None:
            reset_conversation_id(log_token)
        job_ctx.room.off("participant_disconnected", on_participant_disconnected)
        if session is not None:
            await session.aclose()


def create_server() -> AgentServer:
    """Create an AgentServer and register its room session handler."""
    server = AgentServer()

    @server.rtc_session(agent_name="callsathi")
    async def entrypoint(job_ctx: JobContext) -> None:
        """Run one greeting session for the assigned room job."""
        await run_call(job_ctx)

    return server


def run_agent(mode: str | None = None) -> None:
    """Start the LiveKit agent CLI in console, development, or production mode."""
    if mode is not None:
        import sys

        sys.argv = [sys.argv[0], mode]
    cli.run_app(create_server())
