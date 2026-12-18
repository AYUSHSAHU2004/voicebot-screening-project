"""Validate configuration and start the CallSathi LiveKit agent."""

import os
import sys

from config.scenario import load_scenario
from config.settings import load_settings
from src.livekit_manager import run_agent
from src.logging_setup import configure_logging


def main() -> None:
    """Load the selected scenario and dispatch the requested agent CLI mode."""
    load_scenario()
    settings = load_settings()
    os.environ["LIVEKIT_URL"] = settings.livekit_url
    os.environ["LIVEKIT_API_KEY"] = settings.livekit_api_key.get_secret_value()
    os.environ["LIVEKIT_API_SECRET"] = settings.livekit_api_secret.get_secret_value()
    os.environ["SARVAM_API_KEY"] = settings.sarvam_api_key.get_secret_value()
    if settings.backup_llm_api_key is not None:
        os.environ["BACKUP_LLM_API_KEY"] = settings.backup_llm_api_key.get_secret_value()
    os.environ["START_LANGUAGE"] = settings.start_language
    os.environ["STT_ROTATE_MINUTES"] = str(settings.stt_rotate_minutes)
    # Once, before any call: on Windows LiveKit runs calls as threads of this one process, and
    # two calls setting the shared logger up at the same moment could add its handler twice.
    configure_logging()
    mode = sys.argv[1] if len(sys.argv) > 1 else "console"
    if mode not in {"console", "dev", "start"}:
        raise SystemExit("Usage: python -m src.main [console|dev|start]")
    run_agent(mode)


if __name__ == "__main__":
    main()
