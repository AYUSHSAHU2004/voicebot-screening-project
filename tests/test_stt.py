"""Tests for speech to text handling (src/stt_engine.py)."""

import pytest

from config.scenario import load_scenario
from src import stt_engine


@pytest.mark.parametrize(("language", "language_code"), [("en", "en-IN"), ("hi", "hi-IN")])
def test_build_stt_uses_sarvam_realtime_settings(monkeypatch, language, language_code) -> None:
    """Builds the fast recognizer with the configured language and product keyterm."""
    captured: dict[str, object] = {}

    def fake_stt_realtime(**kwargs: object) -> object:
        """Capture Sarvam STT constructor options without creating a live client."""
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(stt_engine.sarvam, "STTRealtime", fake_stt_realtime)
    scenario = load_scenario("presale")

    stt_engine.build_stt(scenario, language)

    assert captured == {
        "model": "saaras:v4",
        "stream_type": "fast",
        "mode": "transcribe",
        "language": language_code,
        "keyterms": [scenario.product],
    }
