"""Tests for scenario-selected speech synthesis settings."""

from config.scenario import load_scenario
from src import tts_engine


def test_build_tts_uses_the_configured_hindi_voice(monkeypatch) -> None:
    """Hindi synthesis receives the Hindi language code and matching configured speaker."""
    captured: dict[str, object] = {}

    def fake_tts(**kwargs: object) -> object:
        """Capture Sarvam TTS options without connecting to the service."""
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(tts_engine.sarvam, "TTS", fake_tts)
    scenario = load_scenario("presale")

    tts_engine.build_tts("hi", scenario)

    assert captured["target_language_code"] == "hi-IN"
    assert captured["speaker"] == "simran_hi_conversation"
