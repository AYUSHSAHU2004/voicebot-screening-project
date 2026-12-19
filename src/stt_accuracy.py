"""Record, normalize, and evaluate human speech clips for Phase 33."""

import argparse
import asyncio
import csv
import json
import math
import re
import sys
import unicodedata
import wave
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from livekit.agents import stt

from config.scenario import ScenarioConfig, load_scenario
from src.language_detector import decide_language
from src.stt_engine import build_stt

SAMPLE_RATE = 16_000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2
FRAME_MS = 100
TRAILING_SILENCE_MS = 1_200
TRANSCRIPT_TIMEOUT_SECONDS = 10.0
SARVAM_STT_INR_PER_MINUTE = 0.49
LANGUAGE_DETECTION_MULTIPLIER = 1.10
DEFAULT_THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.90)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRIPT_PATH = PROJECT_ROOT / "tests" / "data" / "clips_script.csv"
DEFAULT_CLIPS_DIR = PROJECT_ROOT / "tests" / "data" / "stt_clips"
DEFAULT_RESULT_PATH = PROJECT_ROOT / "docs" / "results" / "accuracy.json"

PHRASE_TRANSLITERATIONS = {
    "कॉल साथी": "callsathi",
    "कॉल-साथी": "callsathi",
    "कॉलसाथी": "callsathi",
    "गूगल कैलेंडर": "google calendar",
    "डेंटल क्लिनिक": "dental clinic",
}
TOKEN_TRANSLITERATIONS = {
    "कॉल": "call",
    "कॉल्स": "calls",
    "कैलेंडर": "calendar",
    "डेमो": "demo",
    "डॉक्टर": "doctor",
    "डॉक्टर्स": "doctors",
    "अपॉइंटमेंट": "appointment",
    "अपॉइंटमेंट्स": "appointments",
    "रीशेड्यूल": "reschedule",
    "रीशेड्यूलिंग": "rescheduling",
    "कैंसल": "cancel",
    "कैंसिल": "cancel",
    "बुक": "book",
    "बुकिंग": "booking",
    "रीमाइंडर": "reminder",
    "रिमाइंडर": "reminder",
    "रिमाइंडर्स": "reminders",
    "टीम": "team",
    "रिसेप्शनिस्ट": "receptionist",
    "रिसेप्शनिस्ट्स": "receptionists",
    "पेशेंट": "patient",
    "पेशेंट्स": "patients",
    "फोन": "phone",
    "क्लिनिक": "clinic",
    "सर्विस": "service",
    "डिस्काउंट": "discount",
    "डिस्काउंट्स": "discounts",
    "प्राइस": "price",
    "मीटिंग": "meeting",
    "शेड्यूल": "schedule",
    "शेड्यूलिंग": "scheduling",
    "फॉलोअप": "followup",
    "गूगल": "google",
    "इंग्लिश": "english",
    "हिंदी": "hindi",
    "हिन्दी": "hindi",
    "सोमवार": "monday",
    "मंगलवार": "tuesday",
    "बुधवार": "wednesday",
    "गुरुवार": "thursday",
    "शुक्रवार": "friday",
    "शनिवार": "saturday",
    "रविवार": "sunday",
    "जनवरी": "january",
    "फ़रवरी": "february",
    "फरवरी": "february",
    "मार्च": "march",
    "अप्रैल": "april",
    "मई": "may",
    "जून": "june",
    "जुलाई": "july",
    "अगस्त": "august",
    "सितंबर": "september",
    "अक्टूबर": "october",
    "नवंबर": "november",
    "दिसंबर": "december",
    "आशा": "asha",
    "राहुल": "rahul",
    "मीरा": "meera",
    "नेहा": "neha",
    "जयपुर": "jaipur",
    "पुणे": "pune",
    "दिल्ली": "delhi",
    "लखनऊ": "lucknow",
}
ENGLISH_NUMBER_WORDS = {
    "zero": 0,
    "oh": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
HINDI_NUMBER_WORDS = {
    "शून्य": "zero",
    "एक": "one",
    "दो": "two",
    "तीन": "three",
    "चार": "four",
    "पाँच": "five",
    "पांच": "five",
    "छह": "six",
    "छः": "six",
    "सात": "seven",
    "आठ": "eight",
    "नौ": "nine",
    "दस": "ten",
    "ग्यारह": "eleven",
    "बारह": "twelve",
    "तेरह": "thirteen",
    "चौदह": "fourteen",
    "पंद्रह": "fifteen",
    "पन्द्रह": "fifteen",
    "सोलह": "sixteen",
    "सत्रह": "seventeen",
    "अठारह": "eighteen",
    "उन्नीस": "nineteen",
    "बीस": "twenty",
    "इक्कीस": "twenty one",
    "बाईस": "twenty two",
    "बाइस": "twenty two",
    "तेईस": "twenty three",
    "चौबीस": "twenty four",
    "पच्चीस": "twenty five",
    "छब्बीस": "twenty six",
    "सत्ताईस": "twenty seven",
    "अट्ठाईस": "twenty eight",
    "उनतीस": "twenty nine",
    "तीस": "thirty",
    "इकतीस": "thirty one",
    "बत्तीस": "thirty two",
    "तैंतीस": "thirty three",
    "चौंतीस": "thirty four",
    "पैंतीस": "thirty five",
    "छत्तीस": "thirty six",
    "सैंतीस": "thirty seven",
    "अड़तीस": "thirty eight",
    "उनतालीस": "thirty nine",
    "चालीस": "forty",
    "इकतालीस": "forty one",
    "बयालीस": "forty two",
    "तैंतालीस": "forty three",
    "चवालीस": "forty four",
    "पैंतालीस": "forty five",
    "छियालीस": "forty six",
    "सैंतालीस": "forty seven",
    "अड़तालीस": "forty eight",
    "उनचास": "forty nine",
    "पचास": "fifty",
    "इक्यावन": "fifty one",
    "बावन": "fifty two",
    "तिरेपन": "fifty three",
    "चौवन": "fifty four",
    "पचपन": "fifty five",
    "छप्पन": "fifty six",
    "सत्तावन": "fifty seven",
    "अट्ठावन": "fifty eight",
    "उनसठ": "fifty nine",
    "साठ": "sixty",
    "इकसठ": "sixty one",
    "बासठ": "sixty two",
    "तिरसठ": "sixty three",
    "चौंसठ": "sixty four",
    "पैंसठ": "sixty five",
    "छियासठ": "sixty six",
    "सड़सठ": "sixty seven",
    "अड़सठ": "sixty eight",
    "उनहत्तर": "sixty nine",
    "सत्तर": "seventy",
    "इकहत्तर": "seventy one",
    "बहत्तर": "seventy two",
    "तिहत्तर": "seventy three",
    "चौहत्तर": "seventy four",
    "पचहत्तर": "seventy five",
    "छिहत्तर": "seventy six",
    "सतहत्तर": "seventy seven",
    "अठहत्तर": "seventy eight",
    "उनासी": "seventy nine",
    "अस्सी": "eighty",
    "इक्यासी": "eighty one",
    "बयासी": "eighty two",
    "तिरासी": "eighty three",
    "चौरासी": "eighty four",
    "पचासी": "eighty five",
    "छियासी": "eighty six",
    "सतासी": "eighty seven",
    "अट्ठासी": "eighty eight",
    "नवासी": "eighty nine",
    "नब्बे": "ninety",
    "इक्यानवे": "ninety one",
    "बानवे": "ninety two",
    "तिरानवे": "ninety three",
    "चौरानवे": "ninety four",
    "पचानवे": "ninety five",
    "छियानवे": "ninety six",
    "सत्तानवे": "ninety seven",
    "अट्ठानवे": "ninety eight",
    "निन्यानवे": "ninety nine",
    "सौ": "hundred",
    "हज़ार": "thousand",
    "हजार": "thousand",
}
DEVANAGARI_ENGLISH_NUMBERS = {
    "ज़ीरो": "zero",
    "जीरो": "zero",
    "वन": "one",
    "टू": "two",
    "थ्री": "three",
    "फोर": "four",
    "फाइव": "five",
    "सिक्स": "six",
    "सेवन": "seven",
    "एट": "eight",
    "नाइन": "nine",
    "टेन": "ten",
    "इलेवन": "eleven",
    "ट्वेल्व": "twelve",
    "थर्टीन": "thirteen",
    "फोर्टीन": "fourteen",
    "फिफ्टीन": "fifteen",
    "सिक्स्टीन": "sixteen",
    "सेवेंटीन": "seventeen",
    "एटीन": "eighteen",
    "नाइन्टीन": "nineteen",
    "ट्वेंटी": "twenty",
    "थर्टी": "thirty",
    "फोर्टी": "forty",
    "फिफ्टी": "fifty",
    "सिक्स्टी": "sixty",
    "सेवंटी": "seventy",
    "एटी": "eighty",
    "नाइंटी": "ninety",
    "हंड्रेड": "hundred",
    "हन्ड्रेड": "hundred",
    "थाउज़ंड": "thousand",
    "थाउजंड": "thousand",
}
MONTHS = {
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
}
NORMALIZATION_RULES = [
    "Apply Unicode NFKC and case-folding before comparison.",
    "Ignore punctuation and normalize all whitespace to single spaces.",
    "Convert Devanagari digits to ASCII digits.",
    "Map listed English loanwords written in Devanagari to their English spellings.",
    "Map listed Hindi and Devanagari-transliterated English number words to numeric values.",
    "Treat English ordinal suffixes as formatting and canonicalize day-month dates to month-day.",
    "Keep all other words unchanged; do not silently remove filler words or paraphrases.",
]


@dataclass(frozen=True)
class ClipSpec:
    """One prescribed spoken sentence and the experimental labels assigned to it."""

    clip_id: str
    language: Literal["en", "hi"]
    current_language: Literal["en", "hi"]
    speaker_id: str
    noise_condition: str
    reference_text: str
    speaker_gender: str = "unknown"
    dataset: str = ""
    dataset_config: str = ""
    split: str = ""
    source_id: str = ""
    dataset_revision: str = ""
    dataset_license: str = ""
    dataset_url: str = ""
    source_audio_sha256: str = ""
    noise_snr_db: float | None = None
    selection_score: int | None = None

    @property
    def expected_reply_language(self) -> Literal["en", "hi"]:
        """Return the known FLEURS language label used to score language detection."""
        return self.language


@dataclass(frozen=True)
class ClipResult:
    """Recognition output and measurements for a single recorded human utterance."""

    spec: ClipSpec
    wav_path: str | None
    duration_seconds: float | None
    billed_seconds: int | None
    transcript: str | None
    detected_language: str | None
    language_confidence: float | None
    status: Literal["complete", "missing", "error", "not_run"]
    error_type: str | None = None
    attempt_count: int = 0


def load_clip_specs(path: Path = DEFAULT_SCRIPT_PATH) -> list[ClipSpec]:
    """Read and validate the 100 clean FLEURS clips and 25 noisy variants."""
    specs: list[ClipSpec] = []
    with path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {
            "clip_id",
            "language",
            "current_language",
            "speaker_id",
            "noise_condition",
            "reference_text",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: CSV needs columns {', '.join(sorted(required))}")
        for row in reader:
            language = row["language"].strip().lower()
            current_language = row["current_language"].strip().lower()
            noise_condition = row["noise_condition"].strip().lower()
            noise_snr_text = row.get("noise_snr_db", "").strip()
            if language not in {"en", "hi"}:
                raise ValueError(f"{path}: unsupported language in {row['clip_id']}")
            if current_language not in {"en", "hi"}:
                raise ValueError(f"{path}: invalid current language in {row['clip_id']}")
            if noise_condition not in {"clean", "synthetic_fan_10db"}:
                raise ValueError(f"{path}: invalid noise condition in {row['clip_id']}")
            text = row["reference_text"].strip()
            if not text:
                raise ValueError(f"{path}: empty reference_text in {row['clip_id']}")
            specs.append(
                ClipSpec(
                    clip_id=row["clip_id"].strip(),
                    language=language,  # type: ignore[arg-type]
                    current_language=current_language,  # type: ignore[arg-type]
                    speaker_id=row["speaker_id"].strip(),
                    noise_condition=noise_condition,
                    reference_text=text,
                    speaker_gender=row.get("speaker_gender", "unknown").strip().lower(),
                    dataset=row.get("dataset", "").strip(),
                    dataset_config=row.get("dataset_config", "").strip(),
                    split=row.get("split", "").strip(),
                    source_id=row.get("source_id", "").strip(),
                    dataset_revision=row.get("dataset_revision", "").strip(),
                    dataset_license=row.get("dataset_license", "").strip(),
                    dataset_url=row.get("dataset_url", "").strip(),
                    source_audio_sha256=row.get("source_audio_sha256", "").strip(),
                    noise_snr_db=float(noise_snr_text) if noise_snr_text else None,
                    selection_score=int(row.get("selection_score", 0) or 0),
                )
            )
    if len(specs) != 125:
        raise ValueError(f"{path}: expected 125 clean/noisy test items; found {len(specs)}")
    if len({spec.clip_id for spec in specs}) != len(specs):
        raise ValueError(f"{path}: clip_id values must be unique")
    language_counts = {
        language: sum(
            spec.language == language and spec.noise_condition == "clean" for spec in specs
        )
        for language in ("en", "hi")
    }
    if language_counts != {"en": 50, "hi": 50}:
        raise ValueError(f"{path}: expected 50 clean clips per language; got {language_counts}")
    noisy = [spec for spec in specs if spec.noise_condition == "synthetic_fan_10db"]
    if len(noisy) != 25:
        raise ValueError(f"{path}: expected 25 fan-noise variants; found {len(noisy)}")
    clean_source_ids = {
        spec.source_id for spec in specs if spec.noise_condition == "clean" and spec.source_id
    }
    if any(not spec.source_id or spec.source_id not in clean_source_ids for spec in noisy):
        raise ValueError(f"{path}: every noisy variant must link to an existing clean source_id")
    return specs


def normalize_transcript(text: str) -> str:
    """Normalize surface formatting, supported loanwords, numbers, and month-day order."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = re.sub(r"(?<=\d),(?=\d)", "", normalized)
    for source, target in sorted(PHRASE_TRANSLITERATIONS.items(), key=lambda item: -len(item[0])):
        normalized = normalized.replace(source, target)
    normalized = re.sub(r"\b(i'm|im)\b", "i am", normalized)
    normalized = re.sub(r"\b(we're|were)\b", "we are", normalized)
    normalized = re.sub(r"\b(don't|dont)\b", "do not", normalized)
    normalized = re.sub(r"\b(can't|cant)\b", "can not", normalized)
    normalized = "".join(
        str(unicodedata.digit(character)) if unicodedata.category(character) == "Nd" else character
        for character in normalized
    )
    tokens = re.findall(r"[a-z]+|[0-9]+|[\u0900-\u097f]+", normalized)
    expanded: list[str] = []
    for token in tokens:
        alias = (
            TOKEN_TRANSLITERATIONS.get(token)
            or HINDI_NUMBER_WORDS.get(token)
            or DEVANAGARI_ENGLISH_NUMBERS.get(token)
        )
        if alias is None:
            expanded.append(token)
        else:
            expanded.extend(re.findall(r"[a-z]+|[0-9]+", alias))
    expanded = _canonicalize_number_words(expanded)
    expanded = _canonicalize_dates(expanded)
    return " ".join(expanded)


def _canonicalize_number_words(tokens: list[str]) -> list[str]:
    """Convert contiguous English number words, including Hindi aliases, into digits."""
    output: list[str] = []
    index = 0
    while index < len(tokens):
        parsed = _parse_number_words(tokens, index)
        if parsed is None:
            token = (
                re.sub(r"(st|nd|rd|th)$", "", tokens[index])
                if tokens[index].isdigit()
                else tokens[index]
            )
            output.append(token)
            index += 1
        else:
            number, index = parsed
            output.append(str(number))
    return output


def _parse_number_words(tokens: list[str], start: int) -> tuple[int, int] | None:
    """Parse an English-style cardinal number phrase from a sequence of tokens."""
    total = 0
    current = 0
    index = start
    consumed = False
    while index < len(tokens):
        token = tokens[index]
        if (
            token == "and"
            and consumed
            and index + 1 < len(tokens)
            and _is_number_word(tokens[index + 1])
        ):
            index += 1
            continue
        if token in ENGLISH_NUMBER_WORDS:
            value = ENGLISH_NUMBER_WORDS[token]
            current += value
            consumed = True
        elif token == "hundred" and consumed:
            current = max(current, 1) * 100
        elif token == "thousand" and consumed:
            total += max(current, 1) * 1000
            current = 0
        else:
            break
        index += 1
    if not consumed:
        return None
    return total + current, index


def _is_number_word(token: str) -> bool:
    """Return whether a token begins a number phrase accepted by the normalizer."""
    return token in ENGLISH_NUMBER_WORDS or token in {"hundred", "thousand"}


def _canonicalize_dates(tokens: list[str]) -> list[str]:
    """Put day-month dates into the same month-day order as English references."""
    normalized = list(tokens)
    for index in range(1, len(normalized)):
        if normalized[index] in MONTHS and normalized[index - 1].isdigit():
            normalized[index - 1], normalized[index] = normalized[index], normalized[index - 1]
    return normalized


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute jiwer WER after applying the Phase 33 text normalizer to both strings."""
    try:
        from jiwer import wer
    except ImportError as exc:
        raise RuntimeError("Install jiwer from requirements.txt to score WER.") from exc
    return float(wer(normalize_transcript(reference), normalize_transcript(hypothesis)))


def load_recording_manifest(clips_dir: Path = DEFAULT_CLIPS_DIR) -> dict[str, dict[str, Any]]:
    """Load the last saved metadata entry for each clip from the recording manifest."""
    manifest_path = clips_dir / "recordings.jsonl"
    latest: dict[str, dict[str, Any]] = {}
    if not manifest_path.exists():
        return latest
    with manifest_path.open(encoding="utf-8") as manifest:
        for line in manifest:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            clip_id = row.get("clip_id")
            if isinstance(clip_id, str):
                latest[clip_id] = row
    return latest


def missing_or_invalid_recordings(
    specs: list[ClipSpec], clips_dir: Path = DEFAULT_CLIPS_DIR
) -> list[str]:
    """List any public dataset clip without a valid mono 16 kHz WAV file."""
    invalid: list[str] = []
    for spec in specs:
        path = clips_dir / f"{spec.clip_id}.wav"
        if not path.is_file():
            invalid.append(spec.clip_id)
            continue
        try:
            read_clip_wav(path)
        except (OSError, ValueError, wave.Error):
            invalid.append(spec.clip_id)
    return invalid


def read_clip_wav(path: Path) -> tuple[bytes, float]:
    """Read a recorded clip and require the prescribed mono, 16 kHz, 16-bit WAV format."""
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frames = wav_file.getnframes()
        pcm = wav_file.readframes(frames)
    if channels != CHANNELS or sample_width != SAMPLE_WIDTH_BYTES or sample_rate != SAMPLE_RATE:
        raise ValueError(f"{path}: expected 16 kHz mono 16-bit PCM WAV")
    if not pcm:
        raise ValueError(f"{path}: WAV has no audio samples")
    return pcm, frames / sample_rate


def estimate_live_cost(
    clips_dir: Path = DEFAULT_CLIPS_DIR, specs: list[ClipSpec] | None = None
) -> dict[str, float | int]:
    """Estimate realtime STT charges from actual WAV lengths plus per-clip endpoint silence."""
    selected = specs if specs is not None else load_clip_specs()
    billed_seconds = 0
    audio_seconds = 0.0
    missing: list[str] = []
    for spec in selected:
        path = clips_dir / f"{spec.clip_id}.wav"
        if not path.is_file():
            missing.append(spec.clip_id)
            continue
        _pcm, duration = read_clip_wav(path)
        audio_seconds += duration
        billed_seconds += max(1, math.ceil(duration + TRAILING_SILENCE_MS / 1000))
    minutes = billed_seconds / 60
    base_cost = minutes * SARVAM_STT_INR_PER_MINUTE
    total_cost = base_cost * LANGUAGE_DETECTION_MULTIPLIER
    return {
        "clip_count": len(selected),
        "recorded_clip_count": len(selected) - len(missing),
        "missing_clip_count": len(missing),
        "audio_seconds": round(audio_seconds, 2),
        "billed_seconds_estimate": billed_seconds,
        "base_stt_inr_estimate": round(base_cost, 2),
        "language_detection_inr_estimate": round(total_cost - base_cost, 2),
        "total_inr_estimate": round(total_cost, 2),
    }


def estimate_projected_cost(
    specs: list[ClipSpec] | None = None,
    *,
    speaking_rate_wpm: float = 120,
) -> dict[str, float | int]:
    """Estimate all clip charges from sentence lengths before the recordings exist."""
    if speaking_rate_wpm <= 0:
        raise ValueError("speaking_rate_wpm must be positive")
    selected = specs or load_clip_specs()
    audio_seconds = 0.0
    billed_seconds = 0
    for spec in selected:
        word_count = len(re.findall(r"[a-zA-Z]+|[\u0900-\u097f]+|[0-9]+", spec.reference_text))
        duration = word_count * 60 / speaking_rate_wpm
        audio_seconds += duration
        billed_seconds += max(1, math.ceil(duration + TRAILING_SILENCE_MS / 1000))
    base_cost = billed_seconds / 60 * SARVAM_STT_INR_PER_MINUTE
    return {
        "clip_count": len(selected),
        "speaking_rate_wpm": speaking_rate_wpm,
        "speech_seconds_estimate": round(audio_seconds, 2),
        "billed_seconds_estimate": billed_seconds,
        "total_inr_estimate_including_language_detection": round(
            base_cost * LANGUAGE_DETECTION_MULTIPLIER, 2
        ),
    }


def _language_base(language: str | None) -> str | None:
    """Reduce an STT language tag to en or hi and treat Urdu as Hindi."""
    if not language:
        return None
    base = language.lower().replace("_", "-").split("-", maxsplit=1)[0]
    if base in {"hi", "hindi", "ur", "urdu"}:
        return "hi"
    if base in {"en", "english"}:
        return "en"
    return None


async def _transcribe_one(engine: Any, spec: ClipSpec, clips_dir: Path) -> ClipResult:
    """Stream a WAV in paced 100 ms audio frames and return Sarvam's final transcript."""
    from livekit import rtc

    wav_path = clips_dir / f"{spec.clip_id}.wav"
    pcm, duration = read_clip_wav(wav_path)
    billed_seconds = math.ceil(duration + TRAILING_SILENCE_MS / 1000)
    stream = engine.stream(language="auto")
    loop = asyncio.get_running_loop()
    final_event: asyncio.Future[stt.SpeechEvent] = loop.create_future()

    async def collect_events() -> None:
        """Capture the stream's first final transcript or propagate an event-stream error."""
        try:
            async for event in stream:
                if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT and event.alternatives:
                    if not final_event.done():
                        final_event.set_result(event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not final_event.done():
                final_event.set_exception(exc)

    event_task = asyncio.create_task(collect_events())
    samples_per_frame = SAMPLE_RATE * FRAME_MS // 1000
    frame_bytes = samples_per_frame * SAMPLE_WIDTH_BYTES
    try:
        for offset in range(0, len(pcm), frame_bytes):
            chunk = pcm[offset : offset + frame_bytes]
            frame = rtc.AudioFrame(
                data=chunk,
                sample_rate=SAMPLE_RATE,
                num_channels=CHANNELS,
                samples_per_channel=len(chunk) // SAMPLE_WIDTH_BYTES,
            )
            stream.push_frame(frame)
            await asyncio.sleep(frame.samples_per_channel / SAMPLE_RATE)
        silence_frame = bytes(frame_bytes)
        for _ in range(TRAILING_SILENCE_MS // FRAME_MS):
            stream.push_frame(
                rtc.AudioFrame(
                    data=silence_frame,
                    sample_rate=SAMPLE_RATE,
                    num_channels=CHANNELS,
                    samples_per_channel=samples_per_frame,
                )
            )
            await asyncio.sleep(FRAME_MS / 1000)
        event = await asyncio.wait_for(final_event, timeout=TRANSCRIPT_TIMEOUT_SECONDS)
        alternative = event.alternatives[0]
        metadata = alternative.metadata or {}
        raw_confidence = metadata.get("language_confidence")
        confidence = (
            float(raw_confidence)
            if isinstance(raw_confidence, (int, float)) and not isinstance(raw_confidence, bool)
            else None
        )
        return ClipResult(
            spec=spec,
            wav_path=str(wav_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            duration_seconds=round(duration, 3),
            billed_seconds=billed_seconds,
            transcript=alternative.text,
            detected_language=str(alternative.language),
            language_confidence=confidence,
            status="complete",
            attempt_count=1,
        )
    finally:
        stream.end_input()
        await stream.aclose()
        if not event_task.done():
            event_task.cancel()
        await asyncio.gather(event_task, return_exceptions=True)


def _transcribe_error(spec: ClipSpec, error: Exception, clips_dir: Path) -> ClipResult:
    """Describe a failed clip without serializing provider messages or credential data."""
    path = clips_dir / f"{spec.clip_id}.wav"
    duration: float | None = None
    billed_seconds: int | None = None
    try:
        _pcm, duration = read_clip_wav(path)
        billed_seconds = math.ceil(duration + TRAILING_SILENCE_MS / 1000)
    except (OSError, ValueError, wave.Error):
        pass
    return ClipResult(
        spec=spec,
        wav_path=str(path.relative_to(PROJECT_ROOT)).replace("\\", "/") if path.exists() else None,
        duration_seconds=round(duration, 3) if duration is not None else None,
        billed_seconds=billed_seconds,
        transcript=None,
        detected_language=None,
        language_confidence=None,
        status="error",
        error_type=type(error).__name__,
        attempt_count=1,
    )


async def transcribe_recordings(
    specs: list[ClipSpec],
    clips_dir: Path = DEFAULT_CLIPS_DIR,
    *,
    api_key: str | None = None,
) -> list[ClipResult]:
    """Transcribe all available recordings, stopping after the first failed live request."""
    scenario = load_scenario()
    engine = build_stt(scenario, api_key=api_key)
    results: list[ClipResult] = []
    try:
        for index, spec in enumerate(specs):
            try:
                result = await _transcribe_one(engine, spec, clips_dir)
            except Exception as exc:
                results.append(_transcribe_error(spec, exc, clips_dir))
                results.extend(
                    ClipResult(
                        spec=remaining,
                        wav_path=str(
                            (clips_dir / f"{remaining.clip_id}.wav").relative_to(PROJECT_ROOT)
                        ).replace("\\", "/"),
                        duration_seconds=None,
                        billed_seconds=None,
                        transcript=None,
                        detected_language=None,
                        language_confidence=None,
                        status="not_run",
                    )
                    for remaining in specs[index + 1 :]
                )
                break
            results.append(result)
            print(f"Transcribed {index + 1}/{len(specs)}: {spec.clip_id}")
    finally:
        await engine.aclose()
    return results


def _wer_for_results(results: list[ClipResult]) -> float | None:
    """Return aggregate WER for complete results, or None when the group has no transcripts."""
    complete = [result for result in results if result.status == "complete" and result.transcript]
    if not complete:
        return None
    try:
        from jiwer import wer
    except ImportError as exc:
        raise RuntimeError("Install jiwer from requirements.txt to score WER.") from exc
    references = [normalize_transcript(result.spec.reference_text) for result in complete]
    hypotheses = [normalize_transcript(result.transcript or "") for result in complete]
    return float(wer(references, hypotheses))


def _wer_summary(results: list[ClipResult]) -> dict[str, Any]:
    """Build overall, per-language, per-speaker, and cross-group WER summaries."""
    completed = [result for result in results if result.status == "complete" and result.transcript]

    def metrics(group: list[ClipResult]) -> dict[str, Any]:
        """Summarize the sample count and normalized WER for one group."""
        wer_value = _wer_for_results(group)
        return {
            "clip_count": len(group),
            "word_error_rate": wer_value,
            "word_accuracy_1_minus_wer": None if wer_value is None else 1 - wer_value,
        }

    by_language = {
        language: metrics([result for result in completed if result.spec.language == language])
        for language in ("en", "hi")
    }
    by_language_and_condition = {
        f"{language}_{condition}": metrics(
            [
                result
                for result in completed
                if result.spec.language == language and result.spec.noise_condition == condition
            ]
        )
        for language in ("en", "hi")
        for condition in ("clean", "synthetic_fan_10db")
    }
    by_gender = {
        gender: metrics([result for result in completed if result.spec.speaker_gender == gender])
        for gender in sorted({result.spec.speaker_gender for result in completed})
    }
    return {
        "completed_clip_count": len(completed),
        "overall": metrics(completed),
        "by_language": by_language,
        "by_language_and_condition": by_language_and_condition,
        "by_dataset_gender": by_gender,
        "speaker_level_metrics": None,
        "speaker_level_metrics_note": "FLEURS does not expose speaker IDs on its rows.",
    }


def _detection_summary(results: list[ClipResult]) -> dict[str, Any]:
    """Count language predictions against each clip's intended reply language."""
    matrix = {
        actual: {predicted: 0 for predicted in ("en", "hi", "unknown")} for actual in ("en", "hi")
    }
    evaluated = 0
    correct = 0
    for result in results:
        if result.status != "complete":
            continue
        expected = result.spec.language
        detected = _language_base(result.detected_language)
        prediction = detected or "unknown"
        matrix[expected][prediction] += 1
        evaluated += 1
        correct += prediction == expected
    return {
        "label_policy": "English FLEURS references target en; Hindi FLEURS references target hi.",
        "evaluated_clip_count": evaluated,
        "correct_clip_count": correct,
        "accuracy": correct / evaluated if evaluated else None,
        "confusion_matrix": matrix,
    }


def threshold_sweep(
    results: list[ClipResult],
    *,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    minimum_word_count: int = 3,
) -> list[dict[str, int | float]]:
    """Count wrong and missed language switches for each candidate confidence threshold."""
    rows: list[dict[str, int | float]] = []
    for threshold in thresholds:
        wrong_switches = 0
        missed_switches = 0
        asks = 0
        evaluated = 0
        for result in results:
            if result.status != "complete" or not result.transcript:
                continue
            evaluated += 1
            expected = result.spec.expected_reply_language
            current = result.spec.current_language
            decision = decide_language(
                result.transcript,
                result.detected_language,
                result.language_confidence,
                current,
                confidence_threshold=threshold,
                minimum_word_count=minimum_word_count,
            )
            switched_correctly = (
                decision.action == "switch" and decision.target_language == expected
            )
            if decision.action == "ask":
                asks += 1
            if decision.action == "switch" and (
                current == expected or decision.target_language != expected
            ):
                wrong_switches += 1
            if current != expected and not switched_correctly:
                missed_switches += 1
        rows.append(
            {
                "threshold": threshold,
                "evaluated_clips": evaluated,
                "wrong_switches": wrong_switches,
                "missed_switches": missed_switches,
                "clarification_asks": asks,
            }
        )
    return rows


def _recommend_threshold(sweep: list[dict[str, int | float]]) -> float | None:
    """Choose the threshold with fewest switch errors, preferring the Phase 11 value on ties."""
    if not sweep or not any(row["evaluated_clips"] for row in sweep):
        return None
    baseline = 0.8
    best = min(
        sweep,
        key=lambda row: (
            int(row["wrong_switches"]) + int(row["missed_switches"]),
            abs(float(row["threshold"]) - baseline),
            -float(row["threshold"]),
        ),
    )
    return float(best["threshold"])


def _result_dict(result: ClipResult) -> dict[str, Any]:
    """Serialize a clip result with original and normalized text for review."""
    row = asdict(result)
    row["spec"]["expected_reply_language"] = result.spec.expected_reply_language
    row["normalized_reference"] = normalize_transcript(result.spec.reference_text)
    row["normalized_transcript"] = (
        normalize_transcript(result.transcript) if result.transcript is not None else None
    )
    row["language_detection_correct"] = (
        _language_base(result.detected_language) == result.spec.expected_reply_language
        if result.status == "complete"
        else None
    )
    return row


def build_accuracy_report(
    results: list[ClipResult], *, thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS
) -> dict[str, Any]:
    """Build the detailed JSON accuracy report, including every attempted or pending clip."""
    scenario: ScenarioConfig = load_scenario()
    sweep = threshold_sweep(
        results,
        thresholds=thresholds,
        minimum_word_count=scenario.language_detection.minimum_word_count,
    )
    complete_count = sum(result.status == "complete" for result in results)
    failed_count = sum(result.status == "error" for result in results)
    not_run_count = sum(result.status in {"not_run", "missing"} for result in results)
    attempted_count = complete_count + failed_count
    status = "complete" if complete_count == len(results) == 125 else "incomplete"
    if len(results) == 125 and attempted_count == 125 and failed_count:
        status = "complete_with_errors"
    if complete_count == 0 and all(result.status in {"missing", "not_run"} for result in results):
        status = (
            "awaiting_transcription"
            if any(result.wav_path for result in results)
            else "awaiting_audio"
        )
    return {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "status": status,
        "normalization_rules": NORMALIZATION_RULES,
        "summary": {
            "clip_count": len(results),
            "recorded_clip_count": sum(result.wav_path is not None for result in results),
            "transcribed_clip_count": complete_count,
            "attempted_clip_count": attempted_count,
            "failed_clip_count": failed_count,
            "not_run_clip_count": not_run_count,
            "word_error_rate": _wer_summary(results),
            "language_detection": _detection_summary(results),
            "confidence_threshold_sweep": sweep,
            "recommended_confidence_threshold": _recommend_threshold(sweep),
        },
        "clips": [_result_dict(result) for result in results],
    }


def write_accuracy_report(report: dict[str, Any], path: Path = DEFAULT_RESULT_PATH) -> None:
    """Write the full report atomically as UTF-8 JSON with readable Devanagari text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary_path.replace(path)


def pending_clip_results(
    specs: list[ClipSpec] | None = None, clips_dir: Path = DEFAULT_CLIPS_DIR
) -> list[ClipResult]:
    """Create per-clip pending entries before the public audio is transcribed."""
    selected = specs or load_clip_specs()
    results: list[ClipResult] = []
    for spec in selected:
        path = clips_dir / f"{spec.clip_id}.wav"
        if not path.is_file():
            results.append(ClipResult(spec, None, None, None, None, None, None, "missing"))
            continue
        try:
            _pcm, duration = read_clip_wav(path)
        except (OSError, ValueError, wave.Error):
            results.append(
                ClipResult(
                    spec,
                    str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    None,
                    None,
                    None,
                    None,
                    None,
                    "error",
                    "InvalidWav",
                )
            )
            continue
        results.append(
            ClipResult(
                spec=spec,
                wav_path=str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                duration_seconds=round(duration, 3),
                billed_seconds=math.ceil(duration + TRAILING_SILENCE_MS / 1000),
                transcript=None,
                detected_language=None,
                language_confidence=None,
                status="not_run",
            )
        )
    return results


def load_saved_results(specs: list[ClipSpec], path: Path = DEFAULT_RESULT_PATH) -> list[ClipResult]:
    """Restore a prior per-clip report so a live run resumes without repeating successes."""
    selected = pending_clip_results(specs)
    results_by_id = {result.spec.clip_id: result for result in selected}
    if not path.is_file():
        return selected
    payload = json.loads(path.read_text(encoding="utf-8"))
    for row in payload.get("clips", []):
        clip_id = row.get("spec", {}).get("clip_id")
        base = results_by_id.get(clip_id)
        if base is None:
            continue
        status = row.get("status")
        if status not in {"complete", "missing", "error", "not_run"}:
            continue
        results_by_id[clip_id] = ClipResult(
            spec=base.spec,
            wav_path=row.get("wav_path") or base.wav_path,
            duration_seconds=row.get("duration_seconds") or base.duration_seconds,
            billed_seconds=row.get("billed_seconds") or base.billed_seconds,
            transcript=row.get("transcript"),
            detected_language=row.get("detected_language"),
            language_confidence=row.get("language_confidence"),
            status=status,
            error_type=row.get("error_type"),
            attempt_count=int(
                row.get("attempt_count", 1 if status in {"complete", "error"} else 0)
            ),
        )
    return [results_by_id[spec.clip_id] for spec in specs]


def make_live_test_results(
    specs: list[ClipSpec], clips_dir: Path = DEFAULT_CLIPS_DIR
) -> list[ClipResult]:
    """Return pending entries with WAV metadata for every script row before any live request."""
    return pending_clip_results(specs, clips_dir)


def main(argv: list[str] | None = None) -> int:
    """Print a no-API cost estimate or write all 125 pending result entries."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--estimate-cost", action="store_true", help="estimate cost from existing WAVs"
    )
    mode.add_argument(
        "--projected-estimate", action="store_true", help="estimate from sentence lengths"
    )
    mode.add_argument("--write-pending", action="store_true", help="write all 125 report entries")
    parser.add_argument("--clips-dir", type=Path, default=DEFAULT_CLIPS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULT_PATH)
    args = parser.parse_args(argv)
    specs = load_clip_specs()
    if args.write_pending:
        report = build_accuracy_report(pending_clip_results(specs, args.clips_dir))
        write_accuracy_report(report, args.output)
        print(
            f"Wrote {len(report['clips'])} per-clip entries to {args.output}; "
            "no API request was made."
        )
        return 0
    if args.estimate_cost:
        estimate = estimate_live_cost(args.clips_dir)
        print(json.dumps(estimate, indent=2))
        if estimate["missing_clip_count"]:
            print(
                "Estimate covers present WAVs only; record all assigned clips "
                "for a full-run estimate."
            )
        print("No API request was made.")
        return 0
    rates = (90, 120, 150) if args.projected_estimate else (120,)
    for rate in rates:
        print(json.dumps(estimate_projected_cost(specs, speaking_rate_wpm=rate), indent=2))
    print(
        "Projection adds 1.2 s endpoint silence per clip; recorded WAV lengths "
        "give a better estimate."
    )
    print("No API request was made.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
