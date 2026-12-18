"""Run repeatable English and Hindi voice turns through the live CallSathi agent.

Caller audio is synthesized once and retained under tests/data/caller_clips. Each run starts a
temporary development worker, joins a fresh LiveKit room with a short-lived caller token, and
publishes the clips through a microphone track. Estimated Sarvam costs are recorded before a
paid run so the cumulative budget can be enforced without reading or displaying credentials.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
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
MANIFEST_PATH = CLIP_DIR / "manifest.json"
LOG_DIR = ROOT / "logs"
AGENT_LOG_DIR = ROOT / "scratch" / "output"
COST_LEDGER = AGENT_LOG_DIR / "fake_caller_cost_estimates.jsonl"
TURN_TIMEOUT_SECONDS = 15.0
SILENCE_SECONDS = 1.5
SAMPLE_RATE = 24_000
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


async def _send_pcm_file(source: rtc.AudioSource, path: Path) -> None:
    """Publish a WAV file to the room at its native sample rate in real-time 10 ms frames."""
    with wave.open(str(path), "rb") as wav:
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        data = wav.readframes(wav.getnframes())
    if sample_width != 2 or sample_rate != SAMPLE_RATE or channels not in {1, 2}:
        raise ValueError(f"{path.name} must be mono/stereo, 16-bit PCM at {SAMPLE_RATE} Hz")
    samples_per_frame = sample_rate * FRAME_MS // 1000
    frame_bytes = samples_per_frame * channels * sample_width
    for offset in range(0, len(data), frame_bytes):
        chunk = data[offset : offset + frame_bytes]
        sample_count = len(chunk) // (channels * sample_width)
        if sample_count:
            await source.capture_frame(rtc.AudioFrame(chunk, sample_rate, channels, sample_count))
    await source.wait_for_playout()


async def _send_silence(source: rtc.AudioSource, *, channels: int = 1) -> None:
    """Publish exactly the configured silence gap as microphone frames."""
    sample_count = SAMPLE_RATE * FRAME_MS // 1000
    silence = bytes(sample_count * channels * 2)
    frames = int(SILENCE_SECONDS * 1000 / FRAME_MS)
    for _ in range(frames):
        await source.capture_frame(rtc.AudioFrame(silence, SAMPLE_RATE, channels, sample_count))
    await source.wait_for_playout()


def _start_agent(run_id: str) -> tuple[subprocess.Popen[bytes], Path, Any]:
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
    environment["START_LANGUAGE"] = settings.start_language
    environment["STT_ROTATE_MINUTES"] = str(settings.stt_rotate_minutes)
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
    """Estimate costs or run one complete 20-turn voice call, returning a useful status code."""
    parser = argparse.ArgumentParser(description="Run the CallSathi live fake caller.")
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="print estimated charges without starting the agent or calling Sarvam",
    )
    args = parser.parse_args(argv)
    if args.estimate_only:
        print_estimate_only()
        return 0

    try:
        run_id, estimate = print_and_reserve_estimate()
        asyncio.run(synthesize_missing_clips())
        jsonl_path, result = asyncio.run(run_fake_call(run_id))
    except BudgetExceededError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except (SettingsError, OSError, RuntimeError, TimeoutError, ValueError) as exc:
        # Error strings from settings name keys but never include their values.
        logging.error("fake caller stopped: %s", exc)
        print(f"Fake caller failed: {exc}", file=sys.stderr)
        return 1

    result["estimated_sarvam_inr"] = round(estimate.total_inr, 2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if jsonl_path.exists():
        assistant_chars = sum(
            len(str(row.get("text", "")))
            for row in _read_records(jsonl_path)
            if row.get("record_type") == "turn" and row.get("role") == "assistant"
        )
        print(f"Assistant transcript characters recorded: {assistant_chars}.")
    return 0 if result.get("all_turns_completed") and result.get("cleanup_complete") else 2


if __name__ == "__main__":
    raise SystemExit(main())
