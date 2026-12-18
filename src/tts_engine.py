"""Build the Sarvam speech synthesizer for a configured scenario language."""

from typing import Any

from livekit.plugins import sarvam

from config.scenario import ScenarioConfig, load_scenario


def build_tts(
    language: str,
    scenario: ScenarioConfig | None = None,
    *,
    http_session: Any | None = None,
) -> sarvam.TTS:
    """Create a Sarvam TTS instance using the scenario's voice for language.

    http_session is what the plugin connects with: a PacedSession in a call, or a plain
    aiohttp session outside a LiveKit job, such as in the apology audio script.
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
