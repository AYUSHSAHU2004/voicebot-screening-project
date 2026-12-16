r"""Generate voice samples for Phase 2.

Run: .venv\Scripts\python.exe scratch\voice_samples.py

Three female voice pairs on bulbul:v4-flash each speak the same five lines, English voice in en-IN
and Hindi voice in hi-IN. WAV files go to scratch/output/ as <pair>_<language>_<nn>_<line>.wav.
Files that already exist are skipped, so a second run sends nothing to Sarvam and costs nothing.
Sarvam bills text to speech by input character, so the script prints the characters it sends.
"""

import asyncio
import os
import sys

import aiohttp
from dotenv import load_dotenv
from livekit.plugins import sarvam

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "output")
MODEL = "bulbul:v4-flash"
RUPEES_PER_1000_CHARS = 2.0

# pair name -> (English speaker, Hindi speaker)
PAIRS = {
    "simran": ("simran_en_customer", "simran_hi_conversation"),
    "ishita": ("ishita_en_customer", "ishita_hi_banking"),
    "shalini": ("shalini_en_customer", "shalini_hi_companion"),
}

LANGUAGE_CODES = {"en": "en-IN", "hi": "hi-IN"}

# (file label, English text, Hindi text). All three voices are female, so Hindi verbs are feminine.
LINES = [
    (
        "01_greeting",
        "Hello, thank you for calling CallSathi. How can I help you today?",
        "नमस्ते, CallSathi में कॉल करने के लिए धन्यवाद। मैं आपकी क्या मदद कर सकती हूँ?",
    ),
    (
        "02_calls",
        "We get 500 calls a day, and every one of them matters.",
        "हमें हर दिन 500 कॉल आती हैं, और हर कॉल ज़रूरी है।",
    ),
    (
        "03_meeting",
        "Your meeting is booked for Friday, 18 December, at 3:30 PM.",
        "आपकी मीटिंग शुक्रवार, 18 दिसंबर को दोपहर 3:30 बजे तय है।",
    ),
    (
        "04_mixed",
        "जी हाँ, the Pro plan includes CRM integration and WhatsApp follow-ups, "
        "and setup takes just one day.",
        "जी हाँ, Pro plan में CRM integration और WhatsApp follow-up दोनों शामिल हैं, "
        "और setup सिर्फ़ एक दिन में हो जाता है।",
    ),
    (
        "05_apology",
        "I'm sorry, I didn't catch that. Could you please say it again?",
        "माफ़ कीजिए, मैं ठीक से सुन नहीं पाई। क्या आप एक बार फिर बता सकते हैं?",
    ),
]


def planned_files() -> list[tuple[str, str, str, str]]:
    """List every sample as (file name, speaker, language code, text), sorted by file name."""
    files = []
    for pair, (en_speaker, hi_speaker) in PAIRS.items():
        for label, en_text, hi_text in LINES:
            files.append((f"{pair}_en_{label}.wav", en_speaker, LANGUAGE_CODES["en"], en_text))
            files.append((f"{pair}_hi_{label}.wav", hi_speaker, LANGUAGE_CODES["hi"], hi_text))
    return sorted(files)


async def synthesize_wav(
    session: aiohttp.ClientSession, speaker: str, language: str, text: str
) -> bytes:
    """Call Sarvam TTS once through the LiveKit plugin and return the audio as WAV bytes."""
    tts = sarvam.TTS(
        model=MODEL,
        target_language_code=language,
        speaker=speaker,
        output_audio_codec="wav",
        http_session=session,
    )
    frame = await tts.synthesize(text).collect()
    return frame.to_wav_bytes()


def write_atomically(path: str, data: bytes) -> None:
    """Write via a temporary file, so a failed run never leaves a half file that gets skipped."""
    tmp_path = path + ".part"
    with open(tmp_path, "wb") as f:
        f.write(data)
    os.replace(tmp_path, path)


async def main() -> int:
    """Generate missing samples, print characters sent per file and in total, return exit code."""
    load_dotenv(os.path.join(HERE, "..", ".env"))
    if not os.environ.get("SARVAM_API_KEY"):
        print("SARVAM_API_KEY is missing from .env")
        return 1
    os.makedirs(OUT_DIR, exist_ok=True)

    files = planned_files()
    sent_chars = 0
    all_chars = 0
    failures = 0
    async with aiohttp.ClientSession() as session:
        for name, speaker, language, text in files:
            chars = len(text)
            all_chars += chars
            path = os.path.join(OUT_DIR, name)
            if os.path.exists(path):
                print(f"skip  {name:<34} exists")
                continue
            try:
                wav = await synthesize_wav(session, speaker, language, text)
            except Exception as e:  # report and carry on, so one bad voice does not block the rest
                failures += 1
                print(f"FAIL  {name:<34} {type(e).__name__}: {e}")
                continue
            write_atomically(path, wav)
            sent_chars += chars
            print(f"made  {name:<34} {chars:>4} chars")

    print()
    sent_rupees = sent_chars * RUPEES_PER_1000_CHARS / 1000
    all_rupees = all_chars * RUPEES_PER_1000_CHARS / 1000
    print(f"Characters sent this run: {sent_chars} (about Rs {sent_rupees:.2f})")
    print(f"Characters for all {len(files)} files: {all_chars} (about Rs {all_rupees:.2f})")
    print(f"Output: {OUT_DIR}")
    if failures:
        print(f"{failures} file(s) failed; run again to retry only those.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
