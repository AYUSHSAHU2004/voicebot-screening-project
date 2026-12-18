"""Keep a call alive when an outside service fails (Phase 27).

Each service the session uses is a LiveKit FallbackAdapter: the LLM falls back from Sarvam to
Gemini, while speech to text and the voice hold Sarvam alone (there is no backup provider for
them). When no voice can speak, a recorded apology plays straight to the caller and the call ends.

Found in the 1.9.3 source, and handled here:
- The LLM and STT wrappers replace the session's timeout with their own `attempt_timeout`, so the
  YAML timeouts are given to both the wrappers and SessionConnectOptions. The session's retry
  count is 0, or it would run the whole wrapper again; the wrappers do the single retry.
- The wrappers do not pass on the errors of the services inside them. The session only gets
  "all ... failed", so Sarvam's close code 1003 is read from each Sarvam service directly.
- The voice wrapper has no update_options, so apply_language() updates each voice in `voices`.
"""

from __future__ import annotations

import asyncio
import logging
import os
import wave
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path

from livekit import rtc
from livekit.agents import APIConnectOptions, SessionConnectOptions, llm, stt, tts
from livekit.plugins import openai

from config.scenario import ScenarioConfig, load_scenario
from src.conversation_manager import ConversationContext
from src.llm_processor import build_llm
from src.stt_engine import build_stt
from src.tts_engine import build_tts

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SARVAM_QUOTA_CLOSE_CODE = 1003
APOLOGY_PROVIDER = "apology_audio"
_FRAME_MS = 20
_PROVIDER_RETRY_INTERVAL = 0.5


def _served_name(current: object, named: Sequence[tuple[str, object]]) -> str:
    """Name the instance whose metrics metadata matches the wrapper's most recent server."""
    for name, instance in named:
        if getattr(instance, "metrics_metadata", None) == current:
            return name
    return named[0][0]


class FallbackLLM(llm.FallbackAdapter):
    """LLM FallbackAdapter that remembers a short name for each model inside it."""

    def __init__(self, models: Sequence[tuple[str, llm.LLM]], **options: object) -> None:
        """Wrap the named models in order; options go to LiveKit's FallbackAdapter."""
        super().__init__([model for _, model in models], **options)  # type: ignore[arg-type]
        self.named_models = list(models)

    @property
    def models(self) -> list[llm.LLM]:
        """Every model inside the wrapper, primary first."""
        return [model for _, model in self.named_models]

    def served_provider(self) -> str:
        """Short name of the model that served the most recent reply (the primary before any)."""
        return _served_name(self.metrics_metadata, self.named_models)

    async def aclose(self) -> None:
        """Close the wrapper, then each model (LiveKit's wrapper leaves their HTTP clients open)."""
        await super().aclose()
        for model in self.models:
            await model.aclose()


class FallbackVoice(tts.FallbackAdapter):
    """TTS FallbackAdapter that keeps each voice so a language switch can reach all of them."""

    def __init__(self, voices: Sequence[tuple[str, tts.TTS]], **options: object) -> None:
        """Wrap the named voices in order; options go to LiveKit's FallbackAdapter."""
        super().__init__([voice for _, voice in voices], **options)  # type: ignore[arg-type]
        self.named_voices = list(voices)

    @property
    def voices(self) -> list[tts.TTS]:
        """Every voice inside the wrapper, primary first. apply_language() updates each one."""
        return [voice for _, voice in self.named_voices]

    def served_provider(self) -> str:
        """Short name of the voice that spoke most recently (the primary before any speech)."""
        return _served_name(self.metrics_metadata, self.named_voices)

    async def aclose(self) -> None:
        """Close the wrapper, then each voice and its pooled WebSocket."""
        await super().aclose()
        for voice in self.voices:
            await voice.aclose()


class FallbackTranscriber(stt.FallbackAdapter):
    """STT FallbackAdapter that remembers a short name for each recognizer inside it."""

    def __init__(self, engines: Sequence[tuple[str, stt.STT]], **options: object) -> None:
        """Wrap the named recognizers in order; options go to LiveKit's FallbackAdapter."""
        super().__init__([engine for _, engine in engines], **options)  # type: ignore[arg-type]
        self.named_engines = list(engines)

    @property
    def engines(self) -> list[stt.STT]:
        """Every recognizer inside the wrapper, primary first."""
        return [engine for _, engine in self.named_engines]

    def served_provider(self) -> str:
        """Short name of the recognizer that transcribed most recently."""
        return _served_name(self.metrics_metadata, self.named_engines)

    async def aclose(self) -> None:
        """Close the wrapper, then each recognizer and any stream it still has open."""
        await super().aclose()
        for engine in self.engines:
            await engine.aclose()


def build_backup_llm(scenario: ScenarioConfig, api_key: str) -> llm.LLM:
    """Create the Gemini backup through its OpenAI-compatible endpoint, with the YAML limits."""
    reliability = scenario.reliability
    return openai.LLM(
        model=reliability.backup_llm_model,
        api_key=api_key,
        base_url=reliability.backup_llm_base_url,
        temperature=scenario.limits.temperature,
        max_completion_tokens=scenario.limits.max_tokens,
    )


def build_fallback_llm(
    scenario: ScenarioConfig | None = None,
    *,
    primary: llm.LLM | None = None,
    backup: llm.LLM | None = None,
    backup_api_key: str | None = None,
    logger: logging.Logger | None = None,
) -> FallbackLLM:
    """Wrap Sarvam and the Gemini backup; with no BACKUP_LLM_API_KEY, Sarvam is wrapped alone."""
    selected = scenario or load_scenario()
    log = logger or logging.getLogger("callsathi")
    models: list[tuple[str, llm.LLM]] = [("sarvam", primary or build_llm(selected))]
    if backup is None:
        key = backup_api_key if backup_api_key is not None else os.environ.get("BACKUP_LLM_API_KEY")
        if key:
            backup = build_backup_llm(selected, key)
        else:
            log.warning("backup_llm_unavailable reason=BACKUP_LLM_API_KEY not set")
    if backup is not None:
        models.append(("gemini", backup))
    timeout = selected.reliability.timeouts.llm
    return FallbackLLM(
        models,
        attempt_timeout=timeout,
        first_token_timeout=timeout,
        max_retry_per_llm=selected.reliability.retries_per_provider,
        retry_interval=_PROVIDER_RETRY_INTERVAL,
    )


def build_fallback_tts(
    language: str,
    scenario: ScenarioConfig | None = None,
    *,
    primary: tts.TTS | None = None,
    http_session: object | None = None,
) -> FallbackVoice:
    """Wrap the Sarvam voice for language. There is no backup voice; the apology files are it."""
    selected = scenario or load_scenario()
    voice = primary or build_tts(language, selected, http_session=http_session)
    return FallbackVoice(
        [("sarvam", voice)], max_retry_per_tts=selected.reliability.retries_per_provider
    )


def build_fallback_stt(
    scenario: ScenarioConfig | None = None,
    *,
    primary: stt.STT | None = None,
    http_session: object | None = None,
) -> FallbackTranscriber:
    """Wrap Sarvam speech to text with the YAML timeout. There is no backup recognizer."""
    selected = scenario or load_scenario()
    engine = primary or build_stt(selected, http_session=http_session)
    return FallbackTranscriber(
        [("sarvam", engine)],
        attempt_timeout=selected.reliability.timeouts.stt,
        max_retry_per_stt=selected.reliability.retries_per_provider,
        retry_interval=_PROVIDER_RETRY_INTERVAL,
    )


def build_session_connect_options(scenario: ScenarioConfig) -> SessionConnectOptions:
    """Session timeouts from the YAML; no session-level retries, since the wrappers retry."""
    reliability = scenario.reliability
    timeouts = reliability.timeouts
    return SessionConnectOptions(
        stt_conn_options=APIConnectOptions(max_retry=0, timeout=timeouts.stt),
        llm_conn_options=APIConnectOptions(max_retry=0, timeout=timeouts.llm),
        tts_conn_options=APIConnectOptions(max_retry=0, timeout=timeouts.tts),
        max_unrecoverable_errors=reliability.max_unrecoverable_errors,
    )


def inner_services(service: object, attribute: str) -> list[object]:
    """Return the services inside a wrapper (voices, engines or models), or none for others."""
    return list(getattr(service, attribute, None) or [])


def served_provider(service: object) -> str | None:
    """Short name of the provider a wrapper used last, or None for a service without one."""
    method: Callable[[], str] | None = getattr(service, "served_provider", None)
    return method() if callable(method) else None


def is_key_credit_or_rate_error(error: object) -> bool:
    """Whether a Sarvam error is close code 1003: a bad key, no credit or a rate limit.

    Speech to text raises WebSocketCloseError(close_code=1003); the voice raises
    APIStatusError(status_code=1003). The LLM is HTTP and reports 401, 402 or 429 instead.
    """
    return (
        getattr(error, "close_code", None) == SARVAM_QUOTA_CLOSE_CODE
        or getattr(error, "status_code", None) == SARVAM_QUOTA_CLOSE_CODE
    )


def load_apology_frames(path: Path | str) -> list[rtc.AudioFrame]:
    """Read a 16-bit PCM WAV into 20 ms audio frames that play without any voice service."""
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError(f"{path}: apology audio must be 16-bit PCM")
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        pcm = wav.readframes(wav.getnframes())
    samples_per_frame = sample_rate * _FRAME_MS // 1000
    bytes_per_frame = samples_per_frame * channels * 2
    frames: list[rtc.AudioFrame] = []
    for start in range(0, len(pcm), bytes_per_frame):
        chunk = pcm[start : start + bytes_per_frame]
        frames.append(
            rtc.AudioFrame(
                data=chunk,
                sample_rate=sample_rate,
                num_channels=channels,
                samples_per_channel=len(chunk) // (channels * 2),
            )
        )
    if not frames:
        raise ValueError(f"{path}: apology audio is empty")
    return frames


async def _play_frames(frames: Sequence[rtc.AudioFrame]) -> AsyncIterator[rtc.AudioFrame]:
    """Yield recorded frames for session.say(audio=...)."""
    for frame in frames:
        yield frame


class ServiceFailureHandler:
    """Play the apology and end the call when a service fails beyond its backups.

    Two inputs: the session's error event (a service failed with no backup left) and the error
    events of each Sarvam service inside a wrapper, read only for close code 1003, which the
    wrapper would hide. Either way the apology plays once, then end_call saves why it ended.
    """

    def __init__(
        self,
        context: ConversationContext,
        scenario: ScenarioConfig,
        session: object,
        end_call: Callable[[str], None],
        logger: logging.Logger,
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        """Bind the call's parts and load both apology files; a missing file is logged."""
        self.context = context
        self.scenario = scenario
        self.session = session
        self.end_call = end_call
        self.logger = logger
        self.apology_frames: dict[str, list[rtc.AudioFrame]] = {}
        audio_paths = scenario.reliability.apology_audio.model_dump()
        for language in scenario.languages:
            path = project_root / audio_paths[language]
            try:
                self.apology_frames[language] = load_apology_frames(path)
            except (OSError, EOFError, ValueError, wave.Error) as exc:
                logger.error(
                    "apology_audio_unavailable language=%s path=%s error=%s; "
                    "the apology will go through the voice service instead",
                    language,
                    audio_paths[language],
                    type(exc).__name__,
                )

    def on_session_error(self, event: object) -> None:
        """Handle the session's error event: an unrecoverable LLM, STT or TTS failure."""
        error = getattr(event, "error", None)
        if error is None or getattr(error, "recoverable", True):
            return
        kind = getattr(error, "type", None)
        reason = {
            "llm_error": "llm_unavailable",
            "stt_error": "stt_unavailable",
            "tts_error": "tts_unavailable",
        }.get(str(kind))
        if reason is None:
            return
        cause = getattr(error, "error", None)
        if is_key_credit_or_rate_error(cause):
            self._log_key_credit_or_rate(getattr(error, "label", kind))
            reason = "sarvam_key_credit_or_rate_limit"
        else:
            self.logger.error(
                "service_failed kind=%s label=%s error=%s; no backup left",
                kind,
                getattr(error, "label", None),
                type(cause).__name__,
            )
        self.fail(reason)

    def on_provider_error(self, error: object) -> None:
        """Handle an error event from a Sarvam service inside a wrapper; act only on 1003."""
        if not is_key_credit_or_rate_error(getattr(error, "error", None)):
            return
        self._log_key_credit_or_rate(getattr(error, "label", None))
        self.fail("sarvam_key_credit_or_rate_limit")

    def _log_key_credit_or_rate(self, label: object) -> None:
        """Log close code 1003 once per call, as critical."""
        runtime = self.context.runtime_state()
        if runtime.quota_error_logged:
            return
        runtime.quota_error_logged = True
        self.logger.critical(
            "sarvam_key_credit_or_rate_limit service=%s close_code=%d; "
            "check SARVAM_API_KEY, the account's credit and its rate limit",
            label,
            SARVAM_QUOTA_CLOSE_CODE,
        )

    def fail(self, reason: str) -> None:
        """Start the apology and the end of the call once; later failures change nothing."""
        runtime = self.context.runtime_state()
        if runtime.service_failure_reason is not None:
            return
        runtime.service_failure_reason = reason
        runtime.service_failure_task = asyncio.get_running_loop().create_task(
            self._apologise_and_end(reason)
        )

    async def _apologise_and_end(self, reason: str) -> None:
        """Play the recorded apology in the call's language, then end the call."""
        language = self.context.current_language
        text = self.scenario.reliability.apology.model_dump()[language]
        frames = self.apology_frames.get(language)
        try:
            say = self.session.say  # type: ignore[attr-defined]
            if frames:
                seconds = sum(frame.duration for frame in frames)
                speech = say(text, audio=_play_frames(frames), allow_interruptions=False)
            else:
                seconds = 15.0
                speech = say(text, allow_interruptions=False)
            await asyncio.wait_for(speech.wait_for_playout(), timeout=seconds + 5)
            self.logger.info("apology_played language=%s recorded=%s", language, bool(frames))
        except Exception:
            self.logger.exception("apology_playback_failed reason=%s", reason)
        finally:
            self.end_call(reason)

    async def aclose(self) -> None:
        """Stop an apology still playing when the call ends another way."""
        task = self.context.runtime_state().service_failure_task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
