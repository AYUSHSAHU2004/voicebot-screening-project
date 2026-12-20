# CallSathi presale voicebot

A voice agent on LiveKit Agents that talks to business callers in English and Hindi, using Sarvam
for speech to text, the LLM and text to speech.

## Setup so far (Windows, PowerShell)

1. Install Python 3.12 (3.11 or later works) and create the virtual environment:

   ```powershell
   py -3.12 -m venv .venv
   ```

2. Install the pinned dependencies:

   ```powershell
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and fill in your keys. Never commit `.env`.

   | Key | Required | Where to get it |
   | --- | --- | --- |
   | `LIVEKIT_URL` | yes | LiveKit Cloud project, Settings > API keys (`wss://<project>.livekit.cloud`) |
   | `LIVEKIT_API_KEY` | yes | same page |
   | `LIVEKIT_API_SECRET` | yes | same page |
   | `SARVAM_API_KEY` | yes | dashboard.sarvam.ai > API keys |
   | `BACKUP_LLM_API_KEY` | no | Google AI Studio > Get API key (Gemini backup LLM) |

4. Check that settings load. This names any missing key and never prints a value:

   ```powershell
   .venv\Scripts\python.exe -m config.settings
   ```

5. Optionally check each key against its service (one small request each):

   ```powershell
   .venv\Scripts\python.exe scratch\check_keys.py
   ```

## Run with Docker

Install Docker Desktop or Docker Engine, copy `.env.example` to `.env`, and fill in the service
credentials. Compose passes `.env` only at runtime. It keeps call logs and the SQLite data in named
volumes. The container runs as a non-root user and drains active calls for up to 90 seconds on
shutdown before saving their records.

Evaluator commands:

```powershell
docker compose up --build -d
docker compose logs -f callsathi
```

Container check: the LiveKit worker registered, and a short English smoke call heard the greeting
and a spoken reply. Its call JSON and JSONL files remained in the named logs volume after a Compose
restart. The image runs as a non-root user and has no `.env` file baked in.

## Development

Lint (PEP 8, import order, docstrings):

```powershell
.venv\Scripts\python.exe -m ruff check .
```

Tests (offline; tests marked `live` call real APIs and are skipped by default):

```powershell
.venv\Scripts\python.exe -m pytest
```

```powershell
.venv\Scripts\python.exe -m pytest --run-live
```

## Layout

| Path | What it holds |
| --- | --- |
| `src/` | The agent: `main.py` entry point (`python -m src.main`), LiveKit room, STT, LLM, TTS, language detection, conversation state, scope gates |
| `config/` | `settings.py` (keys from `.env`), `scenarios/` and `prompts/` (YAML, from Phase 4) |
| `tests/` | pytest suite |
| `logs/` | Runtime logs (ignored by git, except `.gitkeep`) |
| `docs/` | Architecture, setup, deployment and troubleshooting notes |
| `scratch/` | One-off scripts from the setup phases (key check, hello agent, voice samples) |
