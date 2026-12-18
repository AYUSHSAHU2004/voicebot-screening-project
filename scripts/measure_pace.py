r"""Measure the English speaking rate and suggest a Sarvam pace for 150 to 160 words a minute.

Usage:
    .venv\Scripts\python.exe -m scripts.measure_pace            # the pace in the YAML
    .venv\Scripts\python.exe -m scripts.measure_pace --pace 1.1 # try a pace first

It speaks the 10 English sample replies in scripts/speech_samples.yaml with the call's voice,
after the same text preparation a call uses. Words are counted in the spoken text ("500" is
"five hundred", two words), and divided by the length of the audio Sarvam returns. Then it
suggests the pace that would bring the rate to 155. Put that value in languages.en.pace in the
scenario YAML and run this again to confirm. About 1,100 characters per run (a few rupees).
"""

import argparse
import asyncio
import sys

import aiohttp

from config.scenario import load_scenario
from config.settings import SettingsError
from scripts.sample_speech import load_samples, speak, use_sarvam_key

TARGET_LOW = 150
TARGET_HIGH = 160
TARGET = (TARGET_LOW + TARGET_HIGH) / 2
# bulbul:v4-flash accepts a pace from 0.5 to 2.0 (livekit.plugins.sarvam.tts _V4_PARAM_BOUNDS).
PACE_MIN = 0.5
PACE_MAX = 2.0


def words_per_minute(words: int, seconds: float) -> float:
    """Speaking rate from a word count and an audio length."""
    if seconds <= 0:
        raise ValueError("audio length must be above zero")
    return words * 60 / seconds


def suggest_pace(current_pace: float, measured_wpm: float) -> float:
    """The pace that would move the measured rate to 155, within the model's limits.

    The rate is taken as proportional to the pace, so this is a first estimate: measure again
    after changing it.
    """
    suggested = current_pace * TARGET / measured_wpm
    return round(min(PACE_MAX, max(PACE_MIN, suggested)), 2)


async def measure(pace: float | None) -> int:
    """Speak the English samples, print each rate and the total, and suggest a pace."""
    scenario = load_scenario()
    current_pace = pace if pace is not None else scenario.languages["en"].pace
    replies = load_samples()["en"]
    total_words = 0
    total_seconds = 0.0
    characters = 0
    print(f"Pace {current_pace} ({scenario.languages['en'].voice})")
    async with aiohttp.ClientSession() as http_session:
        for number, text in enumerate(replies, start=1):
            spoken, frame = await speak(text, "en", scenario, http_session, pace=pace)
            words = len(spoken.split())
            total_words += words
            total_seconds += frame.duration
            characters += len(spoken)
            rate = words_per_minute(words, frame.duration)
            print(f"{number:2d}. {words:3d} words, {frame.duration:5.2f} s, {rate:5.1f} wpm")
    overall = words_per_minute(total_words, total_seconds)
    in_range = TARGET_LOW <= overall <= TARGET_HIGH
    print(f"All: {total_words} words in {total_seconds:.1f} s = {overall:.1f} words a minute")
    print(f"Characters sent: {characters}")
    if in_range:
        print(f"In range ({TARGET_LOW} to {TARGET_HIGH}). Keep pace {current_pace}.")
    else:
        print(
            f"Outside {TARGET_LOW} to {TARGET_HIGH}. Suggested pace: "
            f"{suggest_pace(current_pace, overall)}. Try it with --pace, then set it in the YAML."
        )
    return 0


def main() -> int:
    """Parse --pace and run the measurement."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pace", type=float, help="try this pace instead of the YAML pace")
    pace = parser.parse_args().pace
    if pace is not None and not PACE_MIN <= pace <= PACE_MAX:
        parser.error(f"pace must be from {PACE_MIN} to {PACE_MAX} for bulbul:v4-flash")
    try:
        use_sarvam_key()
        return asyncio.run(measure(pace))
    except SettingsError as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
