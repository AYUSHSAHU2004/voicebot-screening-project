"""Build Sarvam realtime speech recognition for the selected scenario."""

from livekit.plugins import sarvam

from config.scenario import ScenarioConfig, load_scenario


def build_stt(scenario: ScenarioConfig | None = None) -> sarvam.STTRealtime:
    """Create the fast English Sarvam realtime recognizer with the product as a keyterm."""
    selected = scenario or load_scenario()
    return sarvam.STTRealtime(
        model="saaras:v4",
        stream_type="fast",
        mode="transcribe",
        language="en-IN",
        keyterms=[selected.product],
    )
