r"""Record the apology lines from the scenario YAML into WAV files, once (Phase 27).

The call plays these files straight to the caller when no voice service works, so they must
exist before a call. Run again only after changing `reliability.apology` in the YAML:

    .venv\Scripts\python.exe -m scripts.generate_apology_audio

It calls Sarvam once per language with the call's own voices and costs a few paise.
"""

import asyncio
import os
import sys
from pathlib import Path

import aiohttp

from config.scenario import load_scenario
from config.settings import SettingsError, load_settings
from src.tts_engine import build_tts

ROOT = Path(__file__).resolve().parents[1]


async def record_apologies() -> list[Path]:
    """Synthesize each language's apology with its configured voice and write the WAV files."""
    scenario = load_scenario()
    settings = load_settings()
    reliability = scenario.reliability
    lines = reliability.apology.model_dump()
    paths = reliability.apology_audio.model_dump()
    # The Sarvam plugin reads its key from the environment, as it does in a call (src/main.py).
    os.environ["SARVAM_API_KEY"] = settings.sarvam_api_key.get_secret_value()
    written: list[Path] = []
    async with aiohttp.ClientSession() as http_session:
        for language in scenario.languages:
            voice = build_tts(language, scenario, http_session=http_session)
            async with voice.synthesize(lines[language]) as stream:
                frame = await stream.collect()
            path = ROOT / paths[language]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(frame.to_wav_bytes())
            written.append(path)
            print(f"Wrote {path.relative_to(ROOT)} ({frame.duration:.1f} s, {language})")
    return written


def main() -> int:
    """Write both apology files; return 1 with a short message if .env is incomplete."""
    try:
        asyncio.run(record_apologies())
    except SettingsError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
