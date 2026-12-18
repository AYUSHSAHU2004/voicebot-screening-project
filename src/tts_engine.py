"""Build the Sarvam speech synthesizer for a configured scenario language."""

import aiohttp
from livekit.plugins import sarvam

from config.scenario import ScenarioConfig, load_scenario


def build_tts(
    language: str,
    scenario: ScenarioConfig | None = None,
    *,
    http_session: aiohttp.ClientSession | None = None,
) -> sarvam.TTS:
    """Create a Sarvam TTS instance using the scenario's voice for language.

    http_session is only for use outside a LiveKit job, such as the apology audio script.
    """
    selected_scenario = scenario or load_scenario()
    if language not in selected_scenario.languages:
        raise ValueError(f"Scenario {selected_scenario.scenario!r} has no {language!r} language")
    language_config = selected_scenario.languages[language]
    return sarvam.TTS(
        model="bulbul:v4-flash",
        target_language_code=language_config.code,
        speaker=language_config.voice,
        output_audio_codec="linear16",
        speech_sample_rate=24000,
        min_buffer_size=30,
        **({"http_session": http_session} if http_session is not None else {}),
    )
