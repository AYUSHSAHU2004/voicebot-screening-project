"""Prepare a reproducible 100-utterance FLEURS evaluation with synthetic fan-noise variants."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import wave
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "tests" / "data" / "stt_clips"
CSV_PATH = ROOT / "tests" / "data" / "clips_script.csv"
DATASET_ID = "google/fleurs"
DATASET_LICENSE = "CC BY 4.0"
DATASET_URL = "https://huggingface.co/datasets/google/fleurs"
DATASET_REVISION = "main"
SAMPLE_RATE = 16_000
NOISE_SNR_DB = 10.0
NOISY_CLIPS_PER_LANGUAGE = {"en": 13, "hi": 12}
LANGUAGE_CONFIGS = {"en": "en_us", "hi": "hi_in"}
GENDER_LABELS = {0: "male", 1: "female", 2: "other"}
PRESALE_TERMS = {
    "appointment",
    "calendar",
    "call",
    "clinic",
    "customer",
    "demo",
    "doctor",
    "meeting",
    "patient",
    "reminder",
    "schedule",
    "अपॉइंटमेंट",
    "कैलेंडर",
    "कॉल",
    "क्लिनिक",
    "डेमो",
    "डॉक्टर",
    "मीटिंग",
    "मरीज़",
    "रिमाइंडर",
}
NUMBER_TERMS = {
    "one",
    "two",
    "three",
    "five",
    "ten",
    "hundred",
    "thousand",
    "एक",
    "दो",
    "तीन",
    "पाँच",
    "पांच",
    "दस",
    "सौ",
    "हज़ार",
    "हजार",
}
NAME_TERMS = {
    "asha",
    "rahul",
    "meera",
    "neha",
    "amit",
    "riya",
    "ravi",
    "delhi",
    "mumbai",
    "pune",
    "jaipur",
    "lucknow",
    "आशा",
    "राहुल",
    "मीरा",
    "नेहा",
    "अमित",
    "रिया",
    "रवि",
    "दिल्ली",
    "मुंबई",
    "पुणे",
    "जयपुर",
    "लखनऊ",
}


def presale_relevance_score(text: str) -> int:
    """Rank text by presale vocabulary, names, dates, numbers, and questions."""
    folded = text.casefold()
    words = set(re.findall(r"[\w\u0900-\u097f]+", folded))
    score = 3 * sum(term in words for term in PRESALE_TERMS)
    score += 2 * sum(term in words for term in NAME_TERMS)
    score += 2 * any(character.isdigit() for character in text)
    score += 2 * any(term in words for term in NUMBER_TERMS)
    score += 2 * ("?" in text or "؟" in text or "क्या" in text)
    score += 1 * any(
        month in words
        for month in (
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        )
    )
    score += min(len(words), 30) // 10
    return score


def transcript_key(text: str) -> str:
    """Return the WER-normalized key used to exclude duplicate utterances."""
    from src.stt_accuracy import normalize_transcript

    return normalize_transcript(text)


def load_fleurs_candidates(language: str) -> list[dict[str, Any]]:
    """Stream one public FLEURS test configuration and retain a relevance-ranked gender mix."""
    from datasets import Audio, load_dataset

    config = LANGUAGE_CONFIGS[language]
    dataset = load_dataset(DATASET_ID, config, split="test", streaming=True)
    dataset = dataset.cast_column("audio", Audio(decode=False))
    by_gender: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in dataset:
        audio_bytes = row["audio"].get("bytes")
        reference = (row.get("raw_transcription") or row.get("transcription") or "").strip()
        if not audio_bytes or not reference:
            continue
        gender = GENDER_LABELS.get(row.get("gender"), "unknown")
        audio_path = row.get("audio", {}).get("path")
        source_id = Path(audio_path).stem if audio_path else str(row["id"])
        candidate = {
            "source_id": source_id,
            "reference_text": reference,
            "audio_bytes": audio_bytes,
            "duration_seconds": float(row.get("num_samples", 0)) / SAMPLE_RATE,
            "speaker_gender": gender,
            "score": presale_relevance_score(reference),
            "audio_path": audio_path,
        }
        by_gender[gender].append(candidate)
        by_gender[gender].sort(
            key=lambda item: (-item["score"], item["duration_seconds"], item["source_id"])
        )
        del by_gender[gender][120:]
    if not by_gender:
        raise RuntimeError(f"No audio rows were available from {DATASET_ID}/{config}/test.")
    selected: list[dict[str, Any]] = []
    selected_texts: set[str] = set()
    groups = [items for _gender, items in sorted(by_gender.items())]
    for group in groups:
        group.sort(key=lambda item: (-item["score"], item["duration_seconds"], item["source_id"]))
    while len(selected) < 50:
        progressed = False
        for group in groups:
            while group:
                candidate = group.pop(0)
                key = transcript_key(candidate["reference_text"])
                if key in selected_texts:
                    continue
                selected.append(candidate)
                selected_texts.add(key)
                progressed = True
                break
            if len(selected) == 50:
                break
        if not progressed:
            break
    if len(selected) != 50:
        raise RuntimeError(f"FLEURS {config} supplied {len(selected)} usable examples, not 50.")
    return selected


def wav_payload(audio_bytes: bytes, source_id: str) -> tuple[bytes, int]:
    """Decode an embedded FLEURS audio file and return mono 16 kHz PCM samples."""
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as audio_file:
            channels = audio_file.getnchannels()
            sample_width = audio_file.getsampwidth()
            sample_rate = audio_file.getframerate()
            frames = audio_file.readframes(audio_file.getnframes())
        if channels == 1 and sample_rate == SAMPLE_RATE and sample_width == 2:
            return frames, sample_width
    except (wave.Error, EOFError):
        pass
    try:
        import av

        decoded_frames: list[bytes] = []
        with av.open(io.BytesIO(audio_bytes)) as container:
            if not container.streams.audio:
                raise ValueError("No audio stream was present.")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
            for frame in container.decode(audio=0):
                decoded_frames.extend(
                    converted.to_ndarray().reshape(-1).astype("<i2").tobytes()
                    for converted in resampler.resample(frame)
                )
            decoded_frames.extend(
                converted.to_ndarray().reshape(-1).astype("<i2").tobytes()
                for converted in resampler.resample(None)
            )
        pcm = b"".join(decoded_frames)
    except Exception as exc:
        raise ValueError(f"FLEURS source {source_id} audio could not be decoded.") from exc
    if not pcm:
        raise ValueError(f"FLEURS source {source_id} decoded to empty audio.")
    return pcm, 2


def fan_noise_variant(pcm: bytes, source_id: str) -> bytes:
    """Mix deterministic synthetic fan hum and low-frequency noise at 10 dB SNR using NumPy."""
    signal = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    signal_rms = float(np.sqrt(np.mean(np.square(signal))))
    if signal_rms == 0.0:
        raise ValueError(f"FLEURS source {source_id} contains silence.")
    seed = int(hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:8], 16)
    generator = np.random.default_rng(seed)
    white = generator.standard_normal(signal.size)
    low_frequency = np.cumsum(white)
    low_frequency -= low_frequency.mean()
    low_rms = float(np.sqrt(np.mean(np.square(low_frequency)))) or 1.0
    low_frequency /= low_rms
    times = np.arange(signal.size, dtype=np.float64) / SAMPLE_RATE
    hum = np.sin(2.0 * math.pi * 100.0 * times) + 0.25 * np.sin(2.0 * math.pi * 200.0 * times)
    background = 0.8 * low_frequency + 0.2 * hum
    background_rms = float(np.sqrt(np.mean(np.square(background)))) or 1.0
    target_noise_rms = signal_rms / (10.0 ** (NOISE_SNR_DB / 20.0))
    mixed = signal + background * (target_noise_rms / background_rms)
    return np.rint(np.clip(mixed, -32768, 32767)).astype("<i2").tobytes()


def write_wav(path: Path, pcm: bytes) -> None:
    """Write mono 16 kHz signed 16-bit PCM samples to a WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(pcm)


def prepare_public_clips(
    output_dir: Path = OUTPUT_DIR,
    csv_path: Path = CSV_PATH,
    *,
    overwrite: bool = False,
) -> list[dict[str, str]]:
    """Download 50 clips per language and create clean and 25 noisy WAV test items."""
    if not overwrite and csv_path.is_file():
        with csv_path.open(encoding="utf-8-sig", newline="") as csv_file:
            cached_rows = list(csv.DictReader(csv_file))
        if len(cached_rows) == 125 and all(
            (output_dir / f"{row['clip_id']}.wav").is_file() for row in cached_rows
        ):
            return cached_rows
    selected = {language: load_fleurs_candidates(language) for language in ("en", "hi")}
    rows: list[dict[str, str]] = []
    noisy_positions = {
        language: {
            item["source_id"]
            for item in sorted(
                selected[language],
                key=lambda item: (-item["score"], item["duration_seconds"], item["source_id"]),
            )[:noise_count]
        }
        for language, noise_count in NOISY_CLIPS_PER_LANGUAGE.items()
    }
    for language in ("en", "hi"):
        for index, item in enumerate(selected[language], start=1):
            clean_id = f"{language.upper()}{index:03d}_clean"
            existing_clean = output_dir / f"{clean_id}.wav"
            if existing_clean.exists() and not overwrite:
                with wave.open(str(existing_clean), "rb") as clean_file:
                    clean_pcm = clean_file.readframes(clean_file.getnframes())
                    if (
                        clean_file.getframerate() != SAMPLE_RATE
                        or clean_file.getnchannels() != 1
                        or clean_file.getsampwidth() != 2
                    ):
                        raise ValueError(f"{existing_clean}: invalid clean clip format.")
            else:
                clean_pcm, _sample_width = wav_payload(item["audio_bytes"], item["source_id"])
                write_wav(existing_clean, clean_pcm)
            opposite_language = "hi" if language == "en" else "en"
            current_language = language if index % 2 else opposite_language
            base = {
                "language": language,
                "current_language": current_language,
                "speaker_id": "not_disclosed_by_dataset",
                "speaker_gender": item["speaker_gender"],
                "dataset": DATASET_ID,
                "dataset_config": LANGUAGE_CONFIGS[language],
                "split": "test",
                "source_id": item["source_id"],
                "reference_text": item["reference_text"],
                "source_audio_sha256": hashlib.sha256(item["audio_bytes"]).hexdigest(),
                "dataset_license": DATASET_LICENSE,
                "dataset_url": DATASET_URL,
                "dataset_revision": DATASET_REVISION,
                "selection_score": str(item["score"]),
            }
            rows.append(
                {
                    "clip_id": clean_id,
                    "noise_condition": "clean",
                    "noise_snr_db": "",
                    **base,
                }
            )
            if item["source_id"] in noisy_positions[language]:
                noisy_id = f"{language.upper()}{index:03d}_fan10db"
                noisy_path = output_dir / f"{noisy_id}.wav"
                if not noisy_path.exists() or overwrite:
                    write_wav(noisy_path, fan_noise_variant(clean_pcm, item["source_id"]))
                rows.append(
                    {
                        "clip_id": noisy_id,
                        "noise_condition": "synthetic_fan_10db",
                        "noise_snr_db": f"{NOISE_SNR_DB:.1f}",
                        **base,
                    }
                )
    fields = [
        "clip_id",
        "language",
        "current_language",
        "noise_condition",
        "noise_snr_db",
        "speaker_id",
        "speaker_gender",
        "dataset",
        "dataset_config",
        "split",
        "source_id",
        "dataset_revision",
        "reference_text",
        "source_audio_sha256",
        "dataset_license",
        "dataset_url",
        "selection_score",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    expected_wavs = {f"{row['clip_id']}.wav" for row in rows}
    for existing_path in output_dir.glob("*.wav"):
        if existing_path.name not in expected_wavs and re.fullmatch(
            r"(?:EN|HI)\d{3}_(?:clean|fan10db)\.wav", existing_path.name
        ):
            existing_path.unlink()
    return rows


def main(argv: list[str] | None = None) -> int:
    """Prepare the public FLEURS corpus and print only counts and artifact sizes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        rows = prepare_public_clips(args.output_dir, args.csv, overwrite=args.overwrite)
    except Exception as exc:
        message = " ".join(str(exc).split())
        print(
            f"Dataset preparation failed ({type(exc).__name__}): {message}",
            file=sys.stderr,
        )
        return 2
    total_bytes = sum(path.stat().st_size for path in args.output_dir.glob("*.wav"))
    counts = {
        "items": len(rows),
        "clean": sum(row["noise_condition"] == "clean" for row in rows),
        "synthetic_fan_10db": sum(row["noise_condition"] == "synthetic_fan_10db" for row in rows),
        "audio_bytes": total_bytes,
    }
    print(json.dumps(counts, indent=2))
    print(f"Audio folder: {args.output_dir}")
    print(f"Clip index: {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
