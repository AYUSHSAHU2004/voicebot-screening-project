"""Set up LiveKit sessions and speak the configured opening greeting."""

import asyncio
import logging
import os
from collections.abc import Callable
from contextvars import Token
from datetime import UTC, datetime
from pathlib import Path

from livekit.agents import AgentServer, AgentSession, JobContext, cli, llm, room_io

from config.scenario import ScenarioConfig, load_scenario
from src.audit import schedule_exchange_audit, wait_for_pending_audits
from src.call_records import CallRecordWriter, claim_conversation_id
from src.call_summary import summarize_call
from src.conversation_manager import ConversationContext
from src.fallback import (
    APOLOGY_PROVIDER,
    ServiceFailureHandler,
    build_fallback_llm,
    build_fallback_stt,
    build_fallback_tts,
    build_session_connect_options,
    inner_services,
    served_provider,
)
from src.llm_processor import PresaleAgent
from src.logging_setup import configure_logging, reset_conversation_id, set_conversation_id
from src.sarvam_connections import PacedSession
from src.silence_handler import SilenceHandler
from src.speech_text import speech_text_transform
from src.stt_engine import build_noise_filter
from src.stt_rotation import SttRotation


def record_spoken_assistant(
    context: ConversationContext,
    item: llm.ChatMessage,
    seen_item_ids: set[str],
) -> bool:
    """Save a unique assistant transcript item containing text that reached audio playout."""
    if item.role != "assistant" or item.id in seen_item_ids:
        return False
    spoken_text = item.text_content
    if not spoken_text or not spoken_text.strip():
        return False
    seen_item_ids.add(item.id)
    context.add_assistant_turn(spoken_text, context.current_language)
    context.conversation_history[-1]["gentle_mode"] = context.runtime_state().gentle_mode
    return True


def count_false_interruption(
    context: ConversationContext, event: object, logger: logging.Logger
) -> None:
    """Count one agent_false_interruption for this call and log whether the bot resumed."""
    runtime = context.runtime_state()
    runtime.false_interruption_count += 1
    logger.info(
        "false_interruption count=%d resumed=%s",
        runtime.false_interruption_count,
        getattr(event, "resumed", None),
    )


def record_conversation_item(
    context: ConversationContext,
    item: llm.ChatMessage,
    seen_item_ids: set[str],
    logger: logging.Logger,
) -> bool:
    """Attach metrics to a turn and log one unique conversation-item record."""
    if item.role not in {"user", "assistant"} or item.id in seen_item_ids:
        return False
    if item.role == "assistant":
        if not record_spoken_assistant(context, item, seen_item_ids):
            seen_item_ids.add(item.id)
    else:
        seen_item_ids.add(item.id)

    latency_metrics: dict[str, float | None] = {}
    for metric_name in (
        "e2e_latency",
        "transcription_delay",
        "llm_node_ttft",
        "tts_node_ttfb",
    ):
        value = item.metrics.get(metric_name)
        latency_metrics[f"{metric_name}_ms"] = None if value is None else value * 1000

    content = item.text_content or ""
    context.attach_turn_metrics(
        item.role,
        content,
        latency_metrics,
        caller_interrupted=item.interrupted,
    )
    logger.info(
        "turn_metrics role=%s e2e_latency_ms=%s transcription_delay_ms=%s "
        "llm_node_ttft_ms=%s tts_node_ttfb_ms=%s caller_interrupted=%s",
        item.role,
        latency_metrics["e2e_latency_ms"],
        latency_metrics["transcription_delay_ms"],
        latency_metrics["llm_node_ttft_ms"],
        latency_metrics["tts_node_ttfb_ms"],
        item.interrupted,
    )
    return True


def turn_providers(
    context: ConversationContext,
    scenario: ScenarioConfig,
    item: llm.ChatMessage,
    services: dict[str, object],
) -> dict[str, str | None]:
    """Name the providers that served one turn: STT for the caller, LLM and voice for the bot.

    The LLM is named only for a reply that went through the LLM node (it has llm_node_ttft);
    greetings and other fixed YAML lines have none. The recorded apology names no service.
    """
    if item.role == "user":
        return {"stt": served_provider(services["stt"])}
    runtime = context.runtime_state()
    apology = scenario.reliability.apology.model_dump()
    if runtime.service_failure_reason is not None and item.text_content in apology.values():
        return {"llm": None, "tts": APOLOGY_PROVIDER}
    used_llm = item.metrics.get("llm_node_ttft") is not None
    return {
        "llm": served_provider(services["llm"]) if used_llm else None,
        "tts": served_provider(services["tts"]),
    }


async def run_call(
    job_ctx: JobContext,
    scenario: ScenarioConfig | None = None,
    start_language: str | None = None,
    tts_factory: Callable[..., object] | None = None,
    stt_factory: Callable[..., object] | None = None,
    llm_factory: Callable[..., object] = build_fallback_llm,
    noise_filter_factory: Callable[..., object] = build_noise_filter,
    session_factory: Callable[..., AgentSession] = AgentSession,
    record_dir: Path | str | None = None,
    stt_rotate_minutes: float | None = None,
) -> ConversationContext:
    """Join the caller's room, run the call until it ends, then save its record.

    Without tts_factory or stt_factory, the Sarvam wrappers are built with this call's own
    PacedSession, which spaces out their new connections. Everything the call opened is closed
    when it ends, and the call_cleanup log line counts what is still open (should be 0).
    """
    selected = scenario or load_scenario()
    initial_language = (
        start_language if start_language is not None else os.environ.get("START_LANGUAGE", "en")
    )
    if initial_language not in {"en", "hi"} or initial_language not in selected.languages:
        raise ValueError("START_LANGUAGE must be 'en' or 'hi' and exist in the scenario config")
    rotate_minutes = (
        stt_rotate_minutes
        if stt_rotate_minutes is not None
        else float(os.environ.get("STT_ROTATE_MINUTES", "25"))
    )
    if not 0 < rotate_minutes < 30:
        raise ValueError("STT_ROTATE_MINUTES must be above 0 and below Sarvam's 30-minute limit")
    caller_left = asyncio.Event()
    caller_identity: str | None = None
    context: ConversationContext | None = None
    logger: logging.Logger | None = None
    agent: PresaleAgent | None = None
    record_writer: CallRecordWriter | None = None
    call_start_monotonic: float | None = None
    ended_reason = "agent_stopped"

    def on_participant_disconnected(participant: object) -> None:
        """Wake the call handler when its caller leaves the room."""
        nonlocal ended_reason
        if getattr(participant, "identity", None) == caller_identity:
            ended_reason = "caller_left"
            caller_left.set()

    job_ctx.room.on("participant_disconnected", on_participant_disconnected)
    session: AgentSession | None = None
    silence: SilenceHandler | None = None
    failures: ServiceFailureHandler | None = None
    rotation: SttRotation | None = None
    provider_services: list[object] = []
    services: dict[str, object] = {}
    paced: PacedSession | None = None
    log_token: Token[str | None] | None = None

    def end_call(reason: str) -> None:
        """End the call from inside the session, saving why it ended."""
        nonlocal ended_reason
        ended_reason = reason
        caller_left.set()

    def on_session_close(event: object) -> None:
        """End the call if LiveKit closes the session itself, for example after too many errors."""
        if caller_left.is_set():
            return
        failure = context.runtime_state().service_failure_reason if context else None
        reason = getattr(getattr(event, "reason", None), "value", None)
        end_call(failure or ("service_failure" if reason == "error" else "session_closed"))

    try:
        participant = await job_ctx.wait_for_participant()
        caller_identity = participant.identity
        logs_directory = (
            Path(record_dir)
            if record_dir is not None
            else Path(__file__).resolve().parents[1] / "logs"
        )
        context = ConversationContext(
            # Unique per call even when a room name is reused (console mode's "console-room").
            conversation_id=claim_conversation_id(
                logs_directory, job_ctx.room.name or participant.identity
            ),
            current_language=initial_language,
            scenario=selected.scenario,
        )
        logger = configure_logging()
        call_start_monotonic = asyncio.get_running_loop().time()
        record_writer = CallRecordWriter(context, logs_directory, logger)
        log_token = set_conversation_id(context.conversation_id)
        seen_item_ids: set[str] = set()

        def on_conversation_item_added(event: object) -> None:
            """Record each turn, then schedule its audit after assistant speech completes."""
            nonlocal ended_reason
            item = getattr(event, "item", None)
            if isinstance(item, llm.ChatMessage):
                previous_history_length = len(context.conversation_history)
                record_conversation_item(context, item, seen_item_ids, logger)
                if item.role in {"user", "assistant"} and item.text_content:
                    context.update_latest_turn_metadata(
                        item.role,
                        item.text_content,
                        {"providers": turn_providers(context, selected, item, services)},
                    )
                if item.role == "user":
                    user_index = context.latest_turn_index("user", item.text_content or "")
                    if user_index is not None and record_writer is not None:
                        record_writer.schedule_turn(user_index)
                if (
                    item.role == "assistant"
                    and item.text_content
                    and context.runtime_state().end_call_after_reply
                ):
                    ended_reason = "abusive_goodbye"
                    caller_left.set()
                if (
                    item.role == "assistant"
                    and len(context.conversation_history) > previous_history_length
                    and agent is not None
                ):
                    schedule_exchange_audit(
                        context,
                        len(context.conversation_history) - 1,
                        agent.llm_model,
                        selected,
                        logger,
                        record_writer=record_writer,
                    )
                    if record_writer is not None:
                        record_writer.schedule_turn(len(context.conversation_history) - 1)

        reliability = selected.reliability
        paced = PacedSession(
            logger,
            spacing_seconds=reliability.connection_spacing_seconds,
            rate_limit_retry_seconds=reliability.rate_limit_retry_seconds,
        )
        services["stt"] = (
            stt_factory(selected)
            if stt_factory is not None
            else build_fallback_stt(selected, http_session=paced)
        )
        services["tts"] = (
            tts_factory(initial_language, selected)
            if tts_factory is not None
            else build_fallback_tts(initial_language, selected, http_session=paced)
        )
        services["llm"] = llm_factory(selected)
        session = session_factory(
            stt=services["stt"],
            tts=services["tts"],
            vad=None,
            turn_handling=selected.turn_handling.model_dump(),
            user_away_timeout=selected.limits.silence_timeout_seconds,
            conn_options=build_session_connect_options(selected),
            # Only the voice's input is rewritten; history and transcript keep the LLM's text.
            # This replaces LiveKit's default markdown and emoji filters.
            tts_text_transforms=[
                speech_text_transform(
                    lambda: context.current_language,
                    lambda: context.runtime_state().booking_references,
                )
            ],
        )
        session.on("conversation_item_added", on_conversation_item_added)
        failures = ServiceFailureHandler(context, selected, session, end_call, logger)
        session.on("error", failures.on_session_error)
        session.on("close", on_session_close)
        # The wrappers hide the errors of the services inside them; read 1003 from each one.
        provider_services = inner_services(services["stt"], "engines") + inner_services(
            services["tts"], "voices"
        )
        for provider in provider_services:
            provider.on("error", failures.on_provider_error)

        def on_false_interruption(event: object) -> None:
            """Count a noise or brief sound that stopped the bot without a real caller turn."""
            count_false_interruption(context, event, logger)

        session.on("agent_false_interruption", on_false_interruption)
        silence = SilenceHandler(context, selected, session, end_call, logger)
        session.on("user_state_changed", silence.on_user_state_changed)
        session.on("user_input_transcribed", silence.on_user_input_transcribed)
        agent = PresaleAgent(
            context,
            selected,
            llm_model=services["llm"],
            transcript_logger=logger,
            call_record_writer=record_writer,
        )
        rotation = SttRotation(
            context,
            session,
            rotate_after_seconds=rotate_minutes * 60,
            quiet_wait_seconds=selected.reliability.stt_rotation_quiet_wait_seconds,
            # Longer than the endpointing delay, so a caller turn still being committed is kept.
            quiet_hold_seconds=selected.turn_handling.endpointing.max_delay + 0.5,
            logger=logger,
        )
        session.on("agent_state_changed", rotation.on_agent_state_changed)
        noise_filter = noise_filter_factory(selected, logger)
        await session.start(
            agent=agent,
            room=job_ctx.room,
            room_options=room_io.RoomOptions(
                audio_input=room_io.AudioInputOptions(noise_cancellation=noise_filter)
            ),
        )
        rotation.start()
        greeting = selected.languages[initial_language].greeting
        speech = session.say(greeting)
        await speech.wait_for_playout()
        await caller_left.wait()
        return context
    finally:
        if session is not None:
            session.off("conversation_item_added", on_conversation_item_added)
            session.off("agent_false_interruption", on_false_interruption)
            if silence is not None:
                session.off("user_state_changed", silence.on_user_state_changed)
                session.off("user_input_transcribed", silence.on_user_input_transcribed)
                await silence.aclose()
            if rotation is not None:
                session.off("agent_state_changed", rotation.on_agent_state_changed)
                await rotation.aclose()
            if failures is not None:
                session.off("error", failures.on_session_error)
                session.off("close", on_session_close)
                for provider in provider_services:
                    provider.off("error", failures.on_provider_error)
                await failures.aclose()
        if context is not None and logger is not None:
            try:
                await wait_for_pending_audits(context, logger)
            except Exception:
                logger.exception("background_audit_drain_failed")
            if record_writer is not None:
                try:
                    end_time = datetime.now(UTC)
                    duration = (
                        max(0.0, asyncio.get_running_loop().time() - call_start_monotonic)
                        if call_start_monotonic is not None
                        else 0.0
                    )
                    call_summary = await summarize_call(
                        context,
                        services.get("llm"),
                        selected,
                        logger,
                    )
                    await record_writer.finalize(
                        end_time,
                        duration,
                        ended_reason,
                        call_summary=call_summary,
                    )
                except Exception:
                    logger.exception("call_record_finalize_failed")
        job_ctx.room.off("participant_disconnected", on_participant_disconnected)
        if session is not None:
            await session.aclose()
        await close_call_resources(context, services, paced, logger)
        if log_token is not None:
            reset_conversation_id(log_token)


async def close_call_resources(
    context: ConversationContext | None,
    services: dict[str, object],
    paced: PacedSession | None,
    logger: logging.Logger | None,
) -> dict[str, int]:
    """Close the call's STT, voice and LLM, then log how many tasks and connections remain.

    LiveKit's session close does not close the services it was given, so their WebSockets and
    HTTP clients are closed here. A failure to close one is logged and the rest still close.
    """
    log = logger or logging.getLogger("callsathi")
    closed = 0
    for name, service in services.items():
        close = getattr(service, "aclose", None)
        if not callable(close):
            continue
        try:
            await close()
            closed += 1
        except Exception:
            log.exception("call_cleanup_close_failed service=%s", name)
    if paced is not None:
        try:
            await paced.aclose()
        except Exception:
            log.exception("call_cleanup_close_failed service=connections")
    counts = {
        "services_closed": closed,
        "tasks_remaining": len(pending_call_tasks(context)) if context is not None else 0,
        "connections_remaining": paced.open_connections() if paced is not None else 0,
        "connections_opened": paced.connections_opened if paced is not None else 0,
    }
    log.info(
        "call_cleanup services_closed=%d tasks_remaining=%d connections_remaining=%d "
        "connections_opened=%d",
        counts["services_closed"],
        counts["tasks_remaining"],
        counts["connections_remaining"],
        counts["connections_opened"],
    )
    return counts


def pending_call_tasks(context: ConversationContext) -> list[asyncio.Task[object]]:
    """Every background task this call started that has not finished."""
    runtime = context.runtime_state()
    tasks = [
        *runtime.audit_tasks,
        *runtime.recording_tasks,
        runtime.silence_task,
        runtime.service_failure_task,
        runtime.stt_rotation_task,
    ]
    return [task for task in tasks if task is not None and not task.done()]


async def run_agent_job(job_ctx: JobContext) -> None:
    """Run one call for the assigned room job using an importable process entrypoint."""
    await run_call(job_ctx)


def create_server() -> AgentServer:
    """Create an AgentServer and register its room session handler."""
    server = AgentServer(drain_timeout=90, shutdown_process_timeout=30)
    server.rtc_session(run_agent_job, agent_name="callsathi")
    return server


def run_agent(mode: str | None = None) -> None:
    """Start the LiveKit agent CLI in console, development, or production mode."""
    if mode is not None:
        import sys

        sys.argv = [sys.argv[0], mode]
    cli.run_app(create_server())
