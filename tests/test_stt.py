"""Tests for speech to text handling (src/stt_engine.py)."""

from config.scenario import load_scenario
from src import stt_engine


def test_build_stt_uses_auto_language_and_sarvam_realtime_settings(monkeypatch) -> None:
    """Builds the fast recognizer with automatic language ID and the product keyterm."""
    captured: dict[str, object] = {}

    def fake_stt_realtime(**kwargs: object) -> object:
        """Capture Sarvam STT constructor options without creating a live client."""
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(stt_engine.sarvam, "STTRealtime", fake_stt_realtime)
    scenario = load_scenario("presale")

    stt_engine.build_stt(scenario)

    assert captured == {
        "model": "saaras:v4",
        "stream_type": "fast",
        "mode": "transcribe",
        "language": "auto",
        "keyterms": [scenario.product],
        "vad_sot_threshold": scenario.noise_handling.vad_sot_threshold,
        "vad_min_speech_ms": scenario.noise_handling.vad_min_speech_ms,
        "vad_min_silence_ms": scenario.noise_handling.vad_min_silence_ms,
    }
