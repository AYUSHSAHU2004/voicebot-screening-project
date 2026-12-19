"""Run repeatable English and Hindi voice turns through the live CallSathi agent.

Caller audio is synthesized once and retained under tests/data/caller_clips. Each run starts a
temporary development worker, joins a fresh LiveKit room with a short-lived caller token, and
publishes the clips through a microphone track. Estimated Sarvam costs are recorded before a
paid run so the cumulative budget can be enforced without reading or displaying credentials.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import itertools
import json
import logging
import math
import os
import signal
import subprocess
import sys
import time
import wave
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import aiohttp
from livekit import api, rtc
from livekit.plugins import sarvam

from config.settings import SettingsError, load_settings

ROOT = Path(__file__).resolve().parents[1]
CLIP_DIR = ROOT / "tests" / "data" / "caller_clips"
PHASE33_CLIP_DIR = ROOT / "tests" / "data" / "stt_clips"
PHASE33_MANIFEST = ROOT / "tests" / "data" / "clips_script.csv"
MANIFEST_PATH = CLIP_DIR / "manifest.json"
LOG_DIR = ROOT / "logs"
AGENT_LOG_DIR = ROOT / "scratch" / "output"
COST_LEDGER = AGENT_LOG_DIR / "fake_caller_cost_estimates.jsonl"
TURN_TIMEOUT_SECONDS = 15.0
SILENCE_SECONDS = 1.5
SAMPLE_RATE = 24_000
PHASE33_SAMPLE_RATE = 16_000
FRAME_MS = 10
MAX_ESTIMATED_SPEND_INR = 50.0
SARVAM_TTS_INR_PER_1000_CHARS = 2.0
SARVAM_STT_INR_PER_MINUTE = 0.49
SARVAM_LLM_INPUT_INR_PER_MILLION_TOKENS = 10.0
SARVAM_LLM_OUTPUT_INR_PER_MILLION_TOKENS = 25.0
INITIAL_REPLY_CHARS_PER_TURN = 180
LLM_INPUT_TOKENS_PER_TURN_ESTIMATE = 3_000
LLM_AUDIT_INPUT_TOKENS_PER_TURN_ESTIMATE = 1_000
LLM_OUTPUT_TOKENS_PER_TURN_ESTIMATE = 150
LLM_AUDIT_OUTPUT_TOKENS_PER_TURN_ESTIMATE = 100
PHASE35_TURNS_PER_CALLER_MINUTE = 3
PHASE35_REPLY_CHARACTERS_PER_TURN = 180
PHASE35_LLM_INPUT_TOKENS_PER_TURN = 5_000
PHASE35_LLM_OUTPUT_TOKENS_PER_TURN = 180
PHASE35_ESTIMATE_BUFFER = 1.25
PHASE35_REPLY_TIMEOUT_SECONDS = 45.0
PHASE35_SILENCE_SECONDS = 1.5


@dataclass(frozen=True)
class CallerLine:
    """One scripted caller utterance and its saved WAV filename."""

    index: int
    language: str
    text: str

    @property
    def filename(self) -> str:
        """Return a stable WAV filename that lets later runs reuse this utterance."""
        return f"caller_{self.language}_{self.index:02d}.wav"


@dataclass(frozen=True)
class Phase33Clip:
    """One clean speech recording from the Phase 33 public-dataset evaluation."""

    clip_id: str
    language: str
    path: Path
    reference_text: str
    sample_rate: int
    duration_seconds: float


@dataclass(frozen=True)
class Phase35Estimate:
    """Pre-run estimates for Sarvam spend and LiveKit connected participant minutes."""

    duration_minutes_per_caller: float
    callers: int
    estimated_turns: float
    stt_inr: float
    tts_inr: float
    llm_inr: float
    sarvam_total_inr: float
    livekit_agent_session_minutes: float
    livekit_caller_participant_minutes: float

    @property
    def livekit_total_participant_minutes(self) -> float:
        """Return caller and agent minutes as a combined usage estimate."""
        return self.livekit_agent_session_minutes + self.livekit_caller_participant_minutes


CALLER_LINES = tuple(
    CallerLine(index, "en", text)
    for index, text in enumerate(
        (
            "We run a dental clinic. What can CallSathi do for us?",
            "Can it book appointments in Google Calendar?",
            "Can it reschedule an appointment when a patient asks?",
            "Can CallSathi cancel a booking when a patient calls?",
            "Can it answer common questions about our opening hours?",
            "Our front desk gets many reminder calls. Can CallSathi help?",
            "Does it support both English and Hindi?",
            "What information should I share before a demo?",
            "Can it help our receptionist manage appointment calls?",
            "How much does it cost?",
        ),
        start=1,
    )
) + tuple(
    CallerLine(index, "hi", text)
    for index, text in enumerate(
        (
            "हमारा एक dental clinic है। CallSathi हमारी कैसे मदद कर सकती है?",
            "क्या CallSathi Google Calendar में appointments book कर सकती है?",
            "अगर patient समय बदलना चाहे, तो क्या appointment reschedule हो सकती है?",
            "क्या caller के कहने पर appointment cancel की जा सकती है?",
            "क्या यह हमारे clinic के opening hours के बारे में common questions का जवाब दे सकती है?",
            "हमारे staff का काफ़ी समय reminders में जाता है। क्या CallSathi इसमें मदद कर सकती है?",
            "क्या हम demo English और Hindi दोनों में कर सकते हैं?",
            "क्या CallSathi Google Calendar के साथ काम करती है?",
            "अगर receptionist दूसरी call पर हों, तो क्या appointment questions संभाले जा सकते हैं?",
            "इसकी कीमत कितनी है?",
        ),
        start=1,
    )
)

CALLER_VOICES = {"en": "sunny_en_social", "hi": "shubh_hi_customer"}
LANGUAGE_CODES = {"en": "en-IN", "hi": "hi-IN"}


@dataclass(frozen=True)
class CostEstimate:
    """A pre-run estimate of TTS, transcription and LLM charges in Indian rupees."""

    caller_clip_generation_inr: float
    reply_tts_inr: float
    stt_inr: float
    llm_inr: float

    @property
    def total_inr(self) -> float:
        """Return the summed estimated amount for one caller run."""
        return self.caller_clip_generation_inr + self.reply_tts_inr + self.stt_inr + self.llm_inr


def load_phase33_clips(languages: tuple[str, ...] = ("en", "hi")) -> tuple[Phase33Clip, ...]:
    """Load and interleave clean 16 kHz English and Hindi Phase 33 WAV recordings."""
    ordered_languages = tuple(dict.fromkeys(languages))
    selected_languages = set(ordered_languages)
    if not selected_languages or not selected_languages <= {"en", "hi"}:
        raise ValueError("languages must contain en and/or hi")
    grouped: dict[str, list[Phase33Clip]] = {language: [] for language in ordered_languages}
    with PHASE33_MANIFEST.open(encoding="utf-8-sig", newline="") as manifest:
        for row in csv.DictReader(manifest):
            language = row.get("language", "")
            if language not in selected_languages or row.get("noise_condition") != "clean":
                continue
            clip_id = row.get("clip_id", "")
            path = PHASE33_CLIP_DIR / f"{clip_id}.wav"
            if not path.is_file():
                raise FileNotFoundError(
                    f"{PHASE33_MANIFEST}: missing clip file for clip_id={clip_id}"
                )
            with wave.open(str(path), "rb") as wav:
                if wav.getframerate() != PHASE33_SAMPLE_RATE:
                    raise ValueError(f"{path.name}: sample rate must be {PHASE33_SAMPLE_RATE} Hz")
                if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
                    raise ValueError(f"{path.name}: expected mono 16-bit PCM audio")
                clip = Phase33Clip(
                    clip_id=clip_id,
                    language=language,
                    path=path,
                    reference_text=row.get("reference_text", ""),
                    sample_rate=wav.getframerate(),
                    duration_seconds=wav.getnframes() / wav.getframerate(),
                )
            grouped[language].append(clip)
    if any(not clips for clips in grouped.values()):
        missing = sorted(language for language, clips in grouped.items() if not clips)
        raise ValueError(f"{PHASE33_MANIFEST}: no clean clips for language(s) {missing}")
    ordered = list(
        itertools.chain.from_iterable(
            itertools.zip_longest(*(grouped[language] for language in ordered_languages))
        )
    )
    return tuple(clip for clip in ordered if clip is not None)


def estimate_phase35_cost(duration_minutes: float, callers: int = 1) -> Phase35Estimate:
    """Estimate Sarvam usage and LiveKit minutes before a timed Phase 35 call run."""
    if duration_minutes <= 0 or callers <= 0:
        raise ValueError("duration_minutes and callers must be positive")
    total_caller_minutes = duration_minutes * callers
    turns = total_caller_minutes * PHASE35_TURNS_PER_CALLER_MINUTE
    stt = total_caller_minutes * SARVAM_STT_INR_PER_MINUTE
    tts = turns * PHASE35_REPLY_CHARACTERS_PER_TURN * SARVAM_TTS_INR_PER_1000_CHARS / 1000
    input_tokens = turns * PHASE35_LLM_INPUT_TOKENS_PER_TURN
    output_tokens = turns * PHASE35_LLM_OUTPUT_TOKENS_PER_TURN
    llm = (
        input_tokens * SARVAM_LLM_INPUT_INR_PER_MILLION_TOKENS
        + output_tokens * SARVAM_LLM_OUTPUT_INR_PER_MILLION_TOKENS
    ) / 1_000_000
    total = (stt + tts + llm) * PHASE35_ESTIMATE_BUFFER
    participant_minutes = total_caller_minutes
    return Phase35Estimate(
        duration_minutes_per_caller=duration_minutes,
        callers=callers,
        estimated_turns=turns,
        stt_inr=stt,
        tts_inr=tts,
        llm_inr=llm,
        sarvam_total_inr=total,
        livekit_agent_session_minutes=participant_minutes,
        livekit_caller_participant_minutes=participant_minutes,
    )


def print_phase35_estimate(estimate: Phase35Estimate) -> None:
    """Print the API and LiveKit-minute estimate without starting the agent or a call."""
    print(
        f"Estimated Sarvam cost: Rs {estimate.sarvam_total_inr:.2f} including a 25% buffer "
        f"(STT Rs {estimate.stt_inr:.2f}, TTS Rs {estimate.tts_inr:.2f}, "
        f"LLM Rs {estimate.llm_inr:.2f}; about {estimate.estimated_turns:.0f} replies)."
    )
    print(
        "Estimated LiveKit usage: "
        f"{estimate.livekit_agent_session_minutes:.1f} agent session minutes + "
        f"{estimate.livekit_caller_participant_minutes:.1f} caller participant minutes = "
        f"{estimate.livekit_total_participant_minutes:.1f} connected participant minutes."
    )
    print(
        "Estimate basis: 3 replies per caller-minute, 180 TTS characters and 5,000 input/180 "
        "output tokens per reply, plus 25% buffer; excludes Gemini audit and LiveKit charges."
    )


def clip_path(line: CallerLine) -> Path:
    """Return the expected path for one cached caller WAV."""
    return CLIP_DIR / line.filename


def read_cost_ledger() -> list[dict[str, Any]]:
    """Read prior estimate rows, ignoring a final partial line after an interrupted write."""
    if not COST_LEDGER.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with COST_LEDGER.open(encoding="utf-8") as file:
        for line in file:
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and isinstance(value.get("estimated_inr"), int | float):
                rows.append(value)
    return rows


def append_cost_estimate(row: dict[str, Any]) -> None:
    """Flush one budget estimate before any paid API request begins."""
    COST_LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with COST_LEDGER.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def _wav_duration(path: Path) -> float:
    """Return a cached mono or stereo WAV duration, and validate its PCM format."""
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError(f"{path.name} must contain 16-bit PCM audio")
        if wav.getframerate() != SAMPLE_RATE:
            raise ValueError(f"{path.name} must use a {SAMPLE_RATE} Hz sample rate")
        if wav.getnchannels() not in {1, 2}:
            raise ValueError(f"{path.name} must be mono or stereo audio")
        return wav.getnframes() / wav.getframerate()


def _missing_clip_characters() -> int:
    """Count text characters for clips that need one-time synthesis."""
    return sum(len(line.text) for line in CALLER_LINES if not clip_path(line).exists())


def _total_caller_audio_seconds() -> float:
    """Estimate caller speech seconds from cached clips or words for clips not generated yet."""
    estimated = 0.0
    for line in CALLER_LINES:
        path = clip_path(line)
        if path.exists():
            estimated += _wav_duration(path)
        else:
            # Conservative speech-rate estimate used only until the first WAV is synthesized.
            estimated += max(1.2, len(line.text.split()) / 2.3)
    return estimated


def estimate_cost() -> CostEstimate:
    """Estimate the next run from missing audio and likely short CallSathi replies."""
    generation = _missing_clip_characters() * SARVAM_TTS_INR_PER_1000_CHARS / 1000
    reply_characters = 21 * INITIAL_REPLY_CHARS_PER_TURN
    reply_tts = reply_characters * SARVAM_TTS_INR_PER_1000_CHARS / 1000
    stt = _total_caller_audio_seconds() / 60 * SARVAM_STT_INR_PER_MINUTE
    input_tokens = len(CALLER_LINES) * (
        LLM_INPUT_TOKENS_PER_TURN_ESTIMATE + LLM_AUDIT_INPUT_TOKENS_PER_TURN_ESTIMATE
    )
    output_tokens = len(CALLER_LINES) * (
        LLM_OUTPUT_TOKENS_PER_TURN_ESTIMATE + LLM_AUDIT_OUTPUT_TOKENS_PER_TURN_ESTIMATE
    )
    llm = (
        input_tokens * SARVAM_LLM_INPUT_INR_PER_MILLION_TOKENS
        + output_tokens * SARVAM_LLM_OUTPUT_INR_PER_MILLION_TOKENS
    ) / 1_000_000
    # Leave a fixed allowance for provider retries and any clarification prompt.
    llm += 0.5
    return CostEstimate(generation, reply_tts, stt, llm)


def print_and_reserve_estimate() -> tuple[str, CostEstimate]:
    """Print and reserve this run's estimate, refusing any run projected over Rs 50."""
    estimate = estimate_cost()
    history = read_cost_ledger()
    prior_inr = sum(float(row["estimated_inr"]) for row in history)
    projected_inr = prior_inr + estimate.total_inr
    print(
        "Estimated Sarvam cost before run: "
        f"Rs {estimate.total_inr:.2f} "
        f"(caller clips Rs {estimate.caller_clip_generation_inr:.2f}, "
        f"reply TTS Rs {estimate.reply_tts_inr:.2f}, STT Rs {estimate.stt_inr:.2f}, "
        f"LLM allowance Rs {estimate.llm_inr:.2f}); "
        f"estimated cumulative Rs {projected_inr:.2f}/Rs {MAX_ESTIMATED_SPEND_INR:.2f}.",
        flush=True,
    )
    if projected_inr > MAX_ESTIMATED_SPEND_INR:
        raise BudgetExceededError(
            "Stopping before the next API run: its estimated cumulative total would be "
            f"Rs {projected_inr:.2f}, above the Rs {MAX_ESTIMATED_SPEND_INR:.2f} limit."
        )
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:6]
    append_cost_estimate(
        {
            "run_id": run_id,
            "timestamp": datetime.now(UTC).isoformat(),
            "estimated_inr": round(estimate.total_inr, 4),
            "cumulative_estimated_inr": round(projected_inr, 4),
            "clip_generation_inr": round(estimate.caller_clip_generation_inr, 4),
            "reply_tts_inr": round(estimate.reply_tts_inr, 4),
            "stt_inr": round(estimate.stt_inr, 4),
            "llm_allowance_inr": round(estimate.llm_inr, 4),
            "status": "reserved",
        }
    )
    return run_id, estimate


class BudgetExceededError(RuntimeError):
    """Raised before a run if its estimate would exceed the user's cumulative budget."""


async def synthesize_missing_clips() -> None:
    """Generate missing test audio once with a male Sarvam voice for each language."""
    settings = load_settings()
    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["SARVAM_API_KEY"] = settings.sarvam_api_key.get_secret_value()
    created_manifest: list[dict[str, object]] = []
    async with aiohttp.ClientSession() as http_session:
        for line in CALLER_LINES:
            destination = clip_path(line)
            if not destination.exists():
                voice = sarvam.TTS(
                    model="bulbul:v4-flash",
                    target_language_code=LANGUAGE_CODES[line.language],
                    speaker=CALLER_VOICES[line.language],
                    speech_sample_rate=SAMPLE_RATE,
                    min_buffer_size=30,
                    output_audio_codec="linear16",
                    api_key=settings.sarvam_api_key.get_secret_value(),
                    http_session=http_session,
                )
                try:
                    async with voice.synthesize(line.text) as stream:
                        audio = await stream.collect()
                    destination.write_bytes(audio.to_wav_bytes())
                finally:
                    await voice.aclose()
                print(
                    f"Generated {destination.relative_to(ROOT)} "
                    f"({audio.duration:.1f}s, {line.language}, male voice).",
                    flush=True,
                )
            _wav_duration(destination)
            created_manifest.append(
                {
                    "file": line.filename,
                    "language": line.language,
                    "voice": CALLER_VOICES[line.language],
                    "text": line.text,
                }
            )
    MANIFEST_PATH.write_text(
        json.dumps(created_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _read_records(path: Path) -> list[dict[str, Any]]:
    """Return complete JSONL records, ignoring a final line still being flushed."""
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                records.append(item)
    return records


async def _wait_for_record(
    path: Path,
    predicate: Any,
    timeout_seconds: float,
) -> bool:
    """Wait until a JSONL record matches a predicate, or return false on timeout."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if any(predicate(row) for row in _read_records(path)):
            return True
        await asyncio.sleep(0.1)
    return any(predicate(row) for row in _read_records(path))


async def wait_for_worker(process: subprocess.Popen[bytes], log_path: Path) -> None:
    """Wait for the new dev worker to register, failing with only its log file location."""
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"Agent stopped during startup; inspect {log_path.relative_to(ROOT)}"
            )
        try:
            output = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            output = ""
        if "registered worker" in output:
            return
        await asyncio.sleep(0.25)
    raise TimeoutError(
        f"Agent did not register within 60 seconds; inspect {log_path.relative_to(ROOT)}"
    )


async def wait_for_agent_participant(room: rtc.Room, timeout_seconds: float = 30) -> None:
    """Wait until LiveKit has dispatched and connected the callsathi agent participant."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if any(
            getattr(participant, "identity", "").startswith("agent-")
            for participant in room.remote_participants.values()
        ):
            return
        await asyncio.sleep(0.1)
    raise TimeoutError("The agent participant did not join the caller's room within 30 seconds")


class AudioPlaybackMonitor:
    """Detect agent speech on its subscribed remote track and await complete playback."""

    def __init__(self, quiet_seconds: float = 1.2) -> None:
        """Initialize the speech burst counter and its audio reader condition."""
        self.quiet_seconds = quiet_seconds
        self.burst_count = 0
        self.last_speech_at: float | None = None
        self._condition = asyncio.Condition()
        self._stream: rtc.AudioStream | None = None

    async def consume(self, track: rtc.RemoteAudioTrack) -> None:
        """Read agent audio frames and record each voiced frame's monotonic time."""
        self._stream = rtc.AudioStream(
            track,
            sample_rate=SAMPLE_RATE,
            num_channels=1,
            frame_size_ms=20,
        )
        try:
            async for event in self._stream:
                peak = max((abs(value) for value in event.frame.data), default=0)
                now = time.monotonic()
                async with self._condition:
                    if peak > 80:
                        if (
                            self.last_speech_at is None
                            or now - self.last_speech_at >= self.quiet_seconds
                        ):
                            self.burst_count += 1
                        self.last_speech_at = now
                    self._condition.notify_all()
        finally:
            if self._stream is not None:
                await self._stream.aclose()
                self._stream = None

    async def wait_for_playout_after(self, previous_bursts: int, timeout_seconds: float) -> bool:
        """Wait for new voiced audio followed by silence, or return false at the deadline."""
        deadline = time.monotonic() + timeout_seconds
        async with self._condition:
            while True:
                now = time.monotonic()
                if (
                    self.burst_count > previous_bursts
                    and self.last_speech_at is not None
                    and now - self.last_speech_at >= self.quiet_seconds
                ):
                    return True
                remaining = deadline - now
                if remaining <= 0:
                    return False
                if self.burst_count > previous_bursts and self.last_speech_at is not None:
                    quiet_remaining = self.quiet_seconds - (now - self.last_speech_at)
                    remaining = min(remaining, max(quiet_remaining, 0.01))
                try:
                    await asyncio.wait_for(self._condition.wait(), timeout=remaining)
                except TimeoutError:
                    continue


async def _send_pcm_file(
    source: rtc.AudioSource,
    path: Path,
    *,
    expected_sample_rate: int = SAMPLE_RATE,
) -> None:
    """Publish PCM audio to the room at the sample rate used to create its source."""
    with wave.open(str(path), "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        data = wav.readframes(wav.getnframes())
    if sample_width != 2 or sample_rate != expected_sample_rate or channels not in {1, 2}:
        raise ValueError(
            f"{path.name} must be mono/stereo, 16-bit PCM at {expected_sample_rate} Hz"
        )
    samples_per_frame = sample_rate * FRAME_MS // 1000
    frame_bytes = samples_per_frame * channels * sample_width
    for offset in range(0, len(data), frame_bytes):
        chunk = data[offset : offset + frame_bytes]
        sample_count = len(chunk) // (channels * sample_width)
        if sample_count:
            await source.capture_frame(rtc.AudioFrame(chunk, sample_rate, channels, sample_count))
    await source.wait_for_playout()


async def _send_silence(
    source: rtc.AudioSource,
    *,
    channels: int = 1,
    sample_rate: int = SAMPLE_RATE,
) -> None:
    """Publish exactly the configured silence gap as microphone frames."""
    sample_count = sample_rate * FRAME_MS // 1000
    silence = bytes(sample_count * channels * 2)
    frames = int(SILENCE_SECONDS * 1000 / FRAME_MS)
    for _ in range(frames):
        await source.capture_frame(rtc.AudioFrame(silence, sample_rate, channels, sample_count))
    await source.wait_for_playout()


def _start_agent(
    run_id: str,
    *,
    start_language: str | None = None,
    stt_rotate_minutes: float | None = None,
) -> tuple[subprocess.Popen[bytes], Path, Any]:
    """Start one isolated LiveKit development worker and keep output in a private log file."""
    settings = load_settings()
    AGENT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = AGENT_LOG_DIR / f"fake_caller_agent_{run_id}.log"
    environment = os.environ.copy()
    environment["SCENARIO"] = "presale"
    environment["LIVEKIT_URL"] = settings.livekit_url
    environment["LIVEKIT_API_KEY"] = settings.livekit_api_key.get_secret_value()
    environment["LIVEKIT_API_SECRET"] = settings.livekit_api_secret.get_secret_value()
    environment["SARVAM_API_KEY"] = settings.sarvam_api_key.get_secret_value()
    if settings.backup_llm_api_key is not None:
        environment["BACKUP_LLM_API_KEY"] = settings.backup_llm_api_key.get_secret_value()
    environment["START_LANGUAGE"] = start_language or settings.start_language
    environment["STT_ROTATE_MINUTES"] = str(stt_rotate_minutes or settings.stt_rotate_minutes)
    log_file = log_path.open("wb")
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", "src.main", "dev"],
            cwd=ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
    finally:
        log_file.close()
    return process, log_path, settings


def _short_lived_token(settings: Any, room_name: str, identity: str) -> str:
    """Mint a ten-minute caller JWT scoped to one new room and one callsathi dispatch."""
    return (
        api.AccessToken(
            settings.livekit_api_key.get_secret_value(),
            settings.livekit_api_secret.get_secret_value(),
        )
        .with_identity(identity)
        .with_name("CallSathi fake caller")
        .with_ttl(timedelta(minutes=10))
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True,
            )
        )
        .with_room_config(
            api.RoomConfiguration(
                name=room_name,
                empty_timeout=60,
                departure_timeout=1,
                agents=[api.RoomAgentDispatch(agent_name="callsathi")],
            )
        )
        .to_jwt()
    )


def stop_agent(process: subprocess.Popen[bytes]) -> None:
    """Stop the isolated development process cleanly, escalating only after a grace period."""
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            process.send_signal(signal.SIGINT)
        process.wait(timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


async def run_phase35_caller(
    process: subprocess.Popen[bytes],
    agent_log_path: Path,
    settings: Any,
    run_id: str,
    caller_number: int,
    duration_seconds: float,
    *,
    languages: tuple[str, ...] = ("en", "hi"),
) -> dict[str, Any]:
    """Join one room, loop through clean Phase 33 clips until time expires, and leave safely."""
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive")
    clips = load_phase33_clips(languages)
    room_name = f"phase35-{run_id}-{caller_number:02d}"
    caller_identity = f"phase35-caller-{caller_number:02d}-{uuid4().hex[:6]}"
    jsonl_path = LOG_DIR / f"{room_name}.jsonl"
    final_path = LOG_DIR / f"{room_name}.json"
    monitor = AudioPlaybackMonitor()
    room: rtc.Room | None = None
    source: rtc.AudioSource | None = None
    track: rtc.LocalAudioTrack | None = None
    audio_tasks: set[asyncio.Task[None]] = set()
    sent_turns = 0
    timed_out_turns: list[int] = []
    run_errors: list[dict[str, object]] = []
    connected_at: float | None = None
    connected_at_iso: str | None = None

    def on_track_subscribed(
        remote_track: rtc.Track,
        _publication: rtc.RemoteTrackPublication,
        participant: rtc.Participant,
    ) -> None:
        """Start consuming the agent's audio to detect when each reply finishes."""
        if not participant.identity.startswith("agent-") or not isinstance(
            remote_track, rtc.RemoteAudioTrack
        ):
            return
        task = asyncio.create_task(monitor.consume(remote_track))
        audio_tasks.add(task)
        task.add_done_callback(audio_tasks.discard)

    try:
        await wait_for_worker(process, agent_log_path)
        room = rtc.Room()
        room.on("track_subscribed", on_track_subscribed)
        await room.connect(
            settings.livekit_url,
            _short_lived_token(settings, room_name, caller_identity),
        )
        connected_at = time.monotonic()
        connected_at_iso = datetime.now(UTC).isoformat()
        deadline = connected_at + duration_seconds
        await wait_for_agent_participant(room)
        if not await monitor.wait_for_playout_after(0, timeout_seconds=30):
            raise TimeoutError("Agent greeting audio was not detected within 30 seconds")

        source = rtc.AudioSource(PHASE33_SAMPLE_RATE, 1, queue_size_ms=1000)
        track = rtc.LocalAudioTrack.create_audio_track("phase35-caller-microphone", source)
        await room.local_participant.publish_track(
            track,
            rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE),
        )
        clip_index = 0
        while time.monotonic() < deadline:
            clip = clips[clip_index % len(clips)]
            remaining = deadline - time.monotonic()
            if remaining < clip.duration_seconds + 5:
                await asyncio.sleep(max(0, remaining))
                break
            turn_number = sent_turns + 1
            previous_bursts = monitor.burst_count
            await _send_pcm_file(source, clip.path, expected_sample_rate=clip.sample_rate)
            sent_turns += 1
            clip_index += 1
            reply_wait = min(PHASE35_REPLY_TIMEOUT_SECONDS, max(0, deadline - time.monotonic()))
            got_reply = await monitor.wait_for_playout_after(previous_bursts, reply_wait)
            if not got_reply:
                timed_out_turns.append(turn_number)
                run_errors.append(
                    {
                        "turn_number": turn_number,
                        "error": "assistant_reply_audio_timeout",
                        "clip_id": clip.clip_id,
                    }
                )
                break
            recorded = await _wait_for_record(
                jsonl_path,
                lambda row, current_turn=turn_number: (
                    row.get("record_type") == "turn"
                    and row.get("role") == "assistant"
                    and row.get("turn_number") == current_turn
                ),
                timeout_seconds=5,
            )
            if not recorded:
                run_errors.append(
                    {
                        "turn_number": turn_number,
                        "error": "assistant_turn_record_missing",
                        "clip_id": clip.clip_id,
                    }
                )
            if time.monotonic() + PHASE35_SILENCE_SECONDS < deadline:
                await _send_silence(source, sample_rate=clip.sample_rate)

        if connected_at is not None and time.monotonic() < deadline:
            await asyncio.sleep(deadline - time.monotonic())
        if room is not None and track is not None:
            await room.local_participant.unpublish_track(track.sid)
        if room is not None:
            room.off("track_subscribed", on_track_subscribed)
            await room.disconnect()
            room = None
        if source is not None:
            await source.aclose()
            source = None
        final_deadline = time.monotonic() + 30
        while not final_path.exists() and time.monotonic() < final_deadline:
            if process.poll() is not None:
                break
            await asyncio.sleep(0.2)
        records = _read_records(jsonl_path)
        return summarize_phase35_call(
            records,
            room_name,
            sent_turns,
            timed_out_turns,
            run_errors,
            connected_at,
            connected_at_iso,
            final_path,
        )
    finally:
        if room is not None and room.isconnected():
            room.off("track_subscribed", on_track_subscribed)
            await room.disconnect()
        if source is not None:
            await source.aclose()
        for task in tuple(audio_tasks):
            task.cancel()
        if audio_tasks:
            await asyncio.gather(*audio_tasks, return_exceptions=True)


def summarize_phase35_call(
    records: list[dict[str, Any]],
    room_name: str,
    sent_turns: int,
    timed_out_turns: list[int],
    run_errors: list[dict[str, object]],
    connected_at: float | None,
    connected_at_iso: str | None,
    final_path: Path,
) -> dict[str, Any]:
    """Summarize per-call turns, replies, latency and cleanup for a result artifact."""
    turn_rows = [row for row in records if row.get("record_type") == "turn"]
    user_turns = [row for row in turn_rows if row.get("role") == "user"]
    assistant_turns = [row for row in turn_rows if row.get("role") == "assistant"]
    latencies = [
        float(row["e2e_latency_ms"])
        for row in assistant_turns
        if isinstance(row.get("e2e_latency_ms"), int | float)
    ]
    end_record = next((row for row in records if row.get("record_type") == "call_end"), {})
    final_record: dict[str, Any] = {}
    if final_path.is_file():
        try:
            loaded = json.loads(final_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                final_record = loaded
        except (OSError, json.JSONDecodeError):
            final_record = {}
    ended_reason = end_record.get("ended_reason", final_record.get("ended_reason"))
    ended_at = time.monotonic()
    return {
        "caller_id": room_name,
        "sent_turns": sent_turns,
        "recorded_caller_turns": len(user_turns),
        "recorded_assistant_replies": max(0, len(assistant_turns) - 1),
        "reply_timeouts": sorted(set(timed_out_turns)),
        "latency_count": len(latencies),
        "latency_median_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "missing_caller_turns": max(0, sent_turns - len(user_turns)),
        "errors": run_errors,
        "ended_reason": ended_reason,
        "ended_normally": ended_reason == "caller_left" and not run_errors,
        "duration_seconds": final_record.get("duration_seconds")
        or (max(0, ended_at - connected_at) if connected_at is not None else None),
        "started_at": connected_at_iso,
        "record_jsonl": str((LOG_DIR / f"{room_name}.jsonl").relative_to(ROOT)),
        "record_json": str(final_path.relative_to(ROOT)) if final_path.is_file() else None,
        "final_record_written": final_path.is_file(),
    }


def _percentile(values: list[float], percentile: float) -> float | None:
    """Return a nearest-rank percentile in milliseconds, or None when no values exist."""
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile / 100 * len(ordered)) - 1)
    return round(ordered[index], 2)


def write_phase35_result(prefix: str, run_id: str, result: dict[str, Any]) -> Path:
    """Persist a sanitized JSON result artifact under docs/results for one run."""
    destination = ROOT / "docs" / "results" / f"phase35_{prefix}_{run_id}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination


async def run_fake_call(run_id: str) -> tuple[Path, dict[str, object]]:
    """Start an agent, send all cached caller clips, and wait for the call record to close."""
    process, agent_log_path, settings = _start_agent(run_id)
    room: rtc.Room | None = None
    source: rtc.AudioSource | None = None
    audio_monitor = AudioPlaybackMonitor()
    audio_tasks: set[asyncio.Task[None]] = set()
    room_name = f"fake-caller-{run_id}"
    caller_identity = f"fake-caller-{uuid4().hex[:8]}"
    jsonl_path = LOG_DIR / f"{room_name}.jsonl"
    final_path = LOG_DIR / f"{room_name}.json"
    timed_out_turns: list[int] = []
    sent_turns = 0

    def on_track_subscribed(
        track: rtc.Track, _publication: rtc.RemoteTrackPublication, participant: rtc.Participant
    ) -> None:
        """Start reading the remote audio stream published by the callsathi agent."""
        if not participant.identity.startswith("agent-") or not isinstance(
            track, rtc.RemoteAudioTrack
        ):
            return
        task = asyncio.create_task(audio_monitor.consume(track))
        audio_tasks.add(task)
        task.add_done_callback(audio_tasks.discard)

    try:
        await wait_for_worker(process, agent_log_path)
        room = rtc.Room()
        room.on("track_subscribed", on_track_subscribed)
        token = _short_lived_token(settings, room_name, caller_identity)
        await room.connect(settings.livekit_url, token)
        await wait_for_agent_participant(room)
        greeting_played = await audio_monitor.wait_for_playout_after(0, timeout_seconds=30)
        if not greeting_played:
            raise TimeoutError(
                "The assistant greeting audio was not heard within 30 seconds; "
                f"inspect {agent_log_path.relative_to(ROOT)}"
            )

        source = rtc.AudioSource(SAMPLE_RATE, 1, queue_size_ms=1000)
        track = rtc.LocalAudioTrack.create_audio_track("fake-caller-microphone", source)
        await room.local_participant.publish_track(
            track,
            rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE),
        )
        for line in CALLER_LINES:
            print(
                f"Publishing turn {line.index:02d}/20 ({line.language}) microphone clip.",
                flush=True,
            )
            previous_bursts = audio_monitor.burst_count
            await _send_pcm_file(source, clip_path(line))
            sent_turns += 1
            got_reply = await audio_monitor.wait_for_playout_after(
                previous_bursts, timeout_seconds=TURN_TIMEOUT_SECONDS
            )
            if not got_reply:
                timed_out_turns.append(line.index)
                print(
                    f"Turn {line.index:02d}: no completed assistant audio detected in "
                    f"{TURN_TIMEOUT_SECONDS:.0f}s; continuing after the timeout.",
                    flush=True,
                )
            else:
                await _wait_for_record(
                    jsonl_path,
                    lambda row, turn=line.index: (
                        row.get("record_type") == "turn"
                        and row.get("role") == "assistant"
                        and row.get("turn_number") == turn
                    ),
                    timeout_seconds=3,
                )
            await _send_silence(source)

        await room.local_participant.unpublish_track(track.sid)
        room.off("track_subscribed", on_track_subscribed)
        await room.disconnect()
        room = None
        if source is not None:
            await source.aclose()
            source = None
        deadline = time.monotonic() + 30
        while not final_path.exists() and time.monotonic() < deadline:
            if process.poll() is not None:
                break
            await asyncio.sleep(0.2)
        records = _read_records(jsonl_path)
        result = validate_call_records(records, sent_turns, timed_out_turns)
        result["agent_log"] = str(agent_log_path.relative_to(ROOT))
        result["record_jsonl"] = str(jsonl_path.relative_to(ROOT))
        result["record_json"] = str(final_path.relative_to(ROOT)) if final_path.exists() else None
        if not final_path.exists():
            result["cleanup_complete"] = False
            result["failure"] = "The agent did not finish its final call record after hang-up."
        return jsonl_path, result
    finally:
        if room is not None and room.isconnected():
            room.off("track_subscribed", on_track_subscribed)
            await room.disconnect()
        if source is not None:
            await source.aclose()
        for task in tuple(audio_tasks):
            task.cancel()
        if audio_tasks:
            await asyncio.gather(*audio_tasks, return_exceptions=True)
        await asyncio.to_thread(stop_agent, process)


def validate_call_records(
    records: list[dict[str, Any]], sent_turns: int, timed_out_turns: list[int]
) -> dict[str, object]:
    """Compare caller and assistant turn records and summarize missing or timed-out replies."""
    caller_turns = {
        row.get("turn_number")
        for row in records
        if row.get("record_type") == "turn" and row.get("role") == "user"
    }
    assistant_records = [
        row
        for row in records
        if row.get("record_type") == "turn"
        and row.get("role") == "assistant"
        and isinstance(row.get("turn_number"), int)
    ]
    assistant_turns = {row.get("turn_number") for row in assistant_records}
    expected = set(range(1, 21))
    missing_caller = sorted(expected - caller_turns)
    missing_assistant = sorted(expected - assistant_turns)
    interrupted_turns = sorted(
        {
            int(row["turn_number"])
            for row in assistant_records
            if row.get("turn_number") in expected and row.get("interrupted") is True
        }
    )
    return {
        "sent_clips": sent_turns,
        "caller_turns_recorded": len(caller_turns),
        "assistant_replies_recorded": len(assistant_turns & expected),
        "missing_caller_turns": missing_caller,
        "missing_assistant_replies": missing_assistant,
        "interrupted_turns": interrupted_turns,
        "reply_timeouts": sorted(set(timed_out_turns)),
        "all_turns_completed": (
            sent_turns == 20
            and not missing_caller
            and not missing_assistant
            and not interrupted_turns
        ),
        "cleanup_complete": True,
    }


def print_estimate_only() -> None:
    """Print the next-run charge estimate and cumulative budget without making API calls."""
    estimate = estimate_cost()
    cumulative = sum(float(row["estimated_inr"]) for row in read_cost_ledger())
    print(
        f"Next run estimate: Rs {estimate.total_inr:.2f}; "
        f"cumulative estimate after it: Rs {cumulative + estimate.total_inr:.2f}/"
        f"Rs {MAX_ESTIMATED_SPEND_INR:.2f}."
    )
    if _missing_clip_characters():
        print(f"Caller TTS characters to synthesize once: {_missing_clip_characters()}.")


def main(argv: list[str] | None = None) -> int:
    """Estimate a live Phase 33 clip loop and run only when explicit approval is supplied."""
    parser = argparse.ArgumentParser(description="Run a timed CallSathi Phase 33 fake caller.")
    parser.add_argument(
        "--duration-minutes",
        type=float,
        default=3.0,
        help="room duration; use 3 for the required trial",
    )
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="print Sarvam and LiveKit estimates without connecting",
    )
    parser.add_argument(
        "--approve-live-run",
        action="store_true",
        help="confirm the printed estimate before starting a paid LiveKit call",
    )
    args = parser.parse_args(argv)
    try:
        estimate = estimate_phase35_cost(args.duration_minutes)
        clips = load_phase33_clips()
    except (OSError, ValueError) as exc:
        print(f"Invalid Phase 33 clip setup: {exc}", file=sys.stderr)
        return 2
    print_phase35_estimate(estimate)
    print(f"Phase 33 clips available: {len(clips)} clean clips from clips_script.csv.")
    if args.estimate_only or not args.approve_live_run:
        if not args.estimate_only:
            print("Not run: wait for approval, then add --approve-live-run.")
        return 0

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:6]
    process: subprocess.Popen[bytes] | None = None
    result_path: Path | None = None
    try:
        process, agent_log_path, settings = _start_agent(
            run_id, start_language="en", stt_rotate_minutes=25
        )
        result = asyncio.run(
            run_phase35_caller(
                process,
                agent_log_path,
                settings,
                run_id,
                1,
                args.duration_minutes * 60,
            )
        )
        result["estimated_sarvam_inr"] = round(estimate.sarvam_total_inr, 2)
        result["livekit_estimate"] = {
            "agent_session_minutes": estimate.livekit_agent_session_minutes,
            "caller_participant_minutes": estimate.livekit_caller_participant_minutes,
        }
        result_path = write_phase35_result("fake_caller", run_id, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print(f"Result saved to {result_path.relative_to(ROOT)}.")
    except (SettingsError, OSError, RuntimeError, TimeoutError, ValueError) as exc:
        logging.error("phase35 fake caller stopped: %s", type(exc).__name__)
        print(
            f"Fake caller failed: {type(exc).__name__}; inspect the run log under scratch/output."
        )
        return 1
    finally:
        if process is not None:
            awaitable = asyncio.to_thread(stop_agent, process)
            asyncio.run(awaitable)
    return 0 if result.get("ended_normally") else 2


if __name__ == "__main__":
    raise SystemExit(main())
