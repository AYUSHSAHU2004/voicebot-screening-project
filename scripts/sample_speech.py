"""Shared by the Phase 30 scripts: load the sample replies and speak them as a call would."""

import os
from pathlib import Path

import aiohttp
import yaml
from livekit import rtc

from config.scenario import ScenarioConfig
from config.settings import load_settings
from src.speech_text import prepare_for_speech
from src.tts_engine import build_tts

SAMPLES_FILE = Path(__file__).resolve().parent / "speech_samples.yaml"


def load_samples(path: Path = SAMPLES_FILE) -> dict[str, list[str]]:
    """The sample replies per language ("en", "hi"), as the bot would write them."""
    with path.open(encoding="utf-8") as file:
        samples = yaml.safe_load(file)
    return {language: [str(line) for line in lines] for language, lines in samples.items()}


def use_sarvam_key() -> None:
    """Give the Sarvam plugin its key from .env, as src/main.py does for a call."""
    os.environ["SARVAM_API_KEY"] = load_settings().sarvam_api_key.get_secret_value()


async def speak(
    text: str,
    language: str,
    scenario: ScenarioConfig,
    http_session: aiohttp.ClientSession,
    *,
    pace: float | None = None,
) -> tuple[str, rtc.AudioFrame]:
    """Prepare text exactly as a call does, synthesize it, and return the spoken text and audio.

    The voice, pace and pronunciation dictionary come from the YAML, as in a call; pace, when
    given, overrides the YAML pace for a trial.
    """
    spoken = prepare_for_speech(text, language)
    voice = build_tts(language, scenario, http_session=http_session)
    if pace is not None:
        voice.update_options(pace=pace)
    async with voice.synthesize(spoken) as stream:
        frame = await stream.collect()
    return spoken, frame
