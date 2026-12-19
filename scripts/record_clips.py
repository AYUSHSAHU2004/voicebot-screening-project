"""Record the human speech clips used to measure CallSathi's speech recognition."""

import argparse
import json
import sys
import wave
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.prepare_public_stt_clips import prepare_public_clips
from src.stt_accuracy import SAMPLE_RATE, ClipSpec, load_clip_specs

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRIPT = ROOT / "tests" / "data" / "clips_script.csv"
DEFAULT_CLIPS_DIR = ROOT / "tests" / "data" / "microphone_stt_clips"
MANIFEST_PATH = DEFAULT_CLIPS_DIR / "recordings.jsonl"
SPEAKER_IDS = ("S1", "S2", "S3", "S4")


def read_manifest(path: Path = MANIFEST_PATH) -> dict[str, dict[str, Any]]:
    """Return the latest recording metadata for each clip id in a JSONL manifest."""
    latest: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return latest
    with path.open(encoding="utf-8") as manifest:
        for line in manifest:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            clip_id = row.get("clip_id")
            if isinstance(clip_id, str):
                latest[clip_id] = row
    return latest


def record_take(device: int | None = None) -> bytes:
    """Capture signed 16-bit mono audio until the recorder presses Enter to stop."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "Microphone recording needs sounddevice; install project requirements first."
        ) from exc

    chunks: list[bytes] = []

    def collect(indata: Any, frames: int, time_info: Any, status: Any) -> None:
        """Copy each PortAudio input buffer while the microphone stream is active."""
        del frames, time_info, status
        chunks.append(indata.copy().tobytes())

    input("Press Enter to start. Read the displayed line, then press Enter to stop recording.")
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        device=device,
        callback=collect,
    ):
        input("Recording now. Press Enter when you finish the sentence.")
    pcm = b"".join(chunks)
    if not pcm:
        raise RuntimeError("No audio was captured; check the selected microphone.")
    return pcm


def play_take(pcm: bytes) -> None:
    """Play a recorded take so the speaker can accept it or record it again."""
    try:
        import numpy as np
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("Review playback needs NumPy and sounddevice.") from exc
    sd.play(np.frombuffer(pcm, dtype=np.int16), samplerate=SAMPLE_RATE)
    sd.wait()


def write_wav(path: Path, pcm: bytes) -> None:
    """Write raw samples as a 16 kHz mono 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(pcm)


def append_manifest(path: Path, metadata: dict[str, Any]) -> None:
    """Append accepted recording metadata and flush it so progress survives interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as manifest:
        manifest.write(json.dumps(metadata, ensure_ascii=False) + "\n")
        manifest.flush()


def prompt_speaker(requested: str | None) -> str:
    """Return a valid pseudonymous speaker id, prompting when the command omitted one."""
    speaker_id = requested
    while speaker_id not in SPEAKER_IDS:
        speaker_id = input("Speaker ID (S1, S2, S3 or S4): ").strip().upper()
    return speaker_id


def record_speaker_clips(
    specs: list[ClipSpec],
    speaker_id: str,
    clips_dir: Path,
    manifest_path: Path,
    *,
    device: int | None = None,
    noise_condition: str = "quiet",
) -> int:
    """Record the clean reference sentences through the optional microphone route."""
    latest = read_manifest(manifest_path)
    recorded = 0
    selected = [spec for spec in specs if spec.noise_condition == "clean"]
    for index, spec in enumerate(selected, start=1):
        print(f"\n[{index}/{len(selected)}] {spec.clip_id} ({spec.language})")
        print(f"Noise condition: {spec.noise_condition}")
        print(spec.reference_text)
        wav_path = clips_dir / f"{spec.clip_id}.wav"
        existing = latest.get(spec.clip_id)
        if wav_path.exists() and existing is not None:
            choice = input("Already recorded. Enter keeps it; r re-records; s skips; q quits: ")
            if choice.strip().lower() == "q":
                break
            if choice.strip().lower() != "r":
                continue
        while True:
            try:
                pcm = record_take(device)
                play_take(pcm)
            except (OSError, RuntimeError) as exc:
                print(f"Recording stopped: {exc}", file=sys.stderr)
                return recorded
            choice = input("Keep this take? Enter accepts; r re-records; s skips; q quits: ")
            choice = choice.strip().lower()
            if choice == "r":
                continue
            if choice == "q":
                return recorded
            if choice == "s":
                break
            write_wav(wav_path, pcm)
            previous = latest.get(spec.clip_id, {})
            metadata = {
                "clip_id": spec.clip_id,
                "language": spec.language,
                "current_language": spec.current_language,
                "speaker_id": speaker_id,
                "noise_condition": noise_condition,
                "reference_text": spec.reference_text,
                "wav_path": str(wav_path.relative_to(ROOT)).replace("\\", "/"),
                "sample_rate": SAMPLE_RATE,
                "channels": 1,
                "sample_width_bits": 16,
                "take_number": int(previous.get("take_number", 0)) + 1,
                "recorded_at": datetime.now(UTC).isoformat(),
            }
            append_manifest(manifest_path, metadata)
            latest[spec.clip_id] = metadata
            recorded += 1
            break
    return recorded


def main(argv: list[str] | None = None) -> int:
    """Prepare public FLEURS audio by default or record the same references with a microphone."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--microphone",
        action="store_true",
        help="use the optional local microphone route instead of public FLEURS audio",
    )
    parser.add_argument(
        "--speaker", choices=SPEAKER_IDS, help="speaker pseudonym for microphone mode"
    )
    parser.add_argument(
        "--noise-condition",
        choices=("quiet", "background"),
        default="quiet",
        help="label the microphone environment when --microphone is set",
    )
    parser.add_argument("--script", type=Path, default=DEFAULT_SCRIPT)
    parser.add_argument("--clips-dir", type=Path, default=DEFAULT_CLIPS_DIR)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "tests" / "data" / "stt_clips")
    parser.add_argument("--device", type=int, help="sounddevice microphone id")
    parser.add_argument(
        "--overwrite", action="store_true", help="replace prepared public dataset clips"
    )
    args = parser.parse_args(argv)

    if not args.microphone:
        rows = prepare_public_clips(args.dataset_dir, args.script, overwrite=args.overwrite)
        print(f"Prepared {len(rows)} public FLEURS clean/noisy items; no API request was made.")
        print("Use --microphone --speaker S1 for the optional manual recording route.")
        print(f"Recording folder: {args.dataset_dir}")
        return 0

    speaker_id = prompt_speaker(args.speaker)
    if not args.script.exists():
        prepare_public_clips(args.dataset_dir, args.script)
    specs = load_clip_specs(args.script)
    manifest_path = args.clips_dir / "recordings.jsonl"
    try:
        recorded = record_speaker_clips(
            specs,
            speaker_id,
            args.clips_dir,
            manifest_path,
            device=args.device,
            noise_condition=args.noise_condition,
        )
    except (OSError, ValueError) as exc:
        print(f"Could not read the clip script or recording data: {exc}", file=sys.stderr)
        return 2
    print(f"Saved {recorded} new takes for {speaker_id}; no API request was made.")
    print(f"Recording folder: {args.clips_dir}")
    print("Run this command for S1, S2, S3, and S4 to collect all assigned clips.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
