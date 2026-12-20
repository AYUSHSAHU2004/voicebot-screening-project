# Troubleshooting

## `.venv` says `No Python at ...`

- **Symptom:** `.venv\Scripts\python.exe` cannot start and names a missing Python path.
- **Cause:** The virtual environment points to a Python installation that was removed or moved.
- **Fix:** Recreate the environment with Python 3.12, then reinstall dependencies. On Windows with
  uv available:

  ```powershell
  uv python install 3.12
  Remove-Item -LiteralPath .venv -Recurse -Force
  uv venv --python 3.12 .venv
  uv pip install --python .venv\Scripts\python.exe -r requirements.txt
  .venv\Scripts\python.exe -V
  ```

  The project history records this after the venv's base Python 3.12.10 was removed. See
  [Setup](SETUP.md) for installing Python if neither `py` nor `uv` is present.

## Startup says `ws_url is required`

- **Symptom:** LiveKit raises `ValueError: ws_url is required, or set LIVEKIT_URL environment
  variable`.
- **Cause:** `LIVEKIT_URL` is missing or empty, or the local worker is not using the project URL.
- **Fix:** Set `LIVEKIT_URL` in `.env` and use the matching project's API key and secret. Run
  `.venv\Scripts\python.exe -m config.settings` to check that required names are present; it does
  not print values.

## A LiveKit job says `Sarvam API key is required`

- **Symptom:** The worker registers, but a call job fails when it builds STT or TTS.
- **Cause:** `SARVAM_API_KEY` is missing, empty, or was not present in the worker environment.
- **Fix:** Set the key in `.env`, restart the worker, and check settings without displaying the
  file. `src.main` now passes the loaded settings to the child worker.

## LiveKit returns 401 or the worker ping times out

- **Symptom:** Key validation returns 401, or logs say `worker ping timed out waiting for LiveKit
  pong` and then retry.
- **Cause:** The project history first had a mismatched LiveKit key/secret pair. A later ping timeout
  was recorded without a confirmed root cause.
- **Fix:** Copy the URL, key and secret from one LiveKit project. Check that outbound WebSocket
  access to that project's URL is available. If the ping timeout continues, save the worker error
  and check the network and LiveKit project status; do not rotate keys blindly.

## Linux logs `Can't get local object 'create_server.<locals>.entrypoint'`

- **Symptom:** The image starts, but LiveKit cannot initialize a call process.
- **Cause:** An older build registered a nested function, which the Linux process worker could not
  import.
- **Fix:** Use the current module-level `run_agent_job` in `src/livekit_manager.py` and rebuild:
  `docker compose up --build -d`. The full test suite includes a process-pickling regression test.

## English caller receives a Hindi reply

- **Symptom:** The current turn is English, but the answer is Hindi.
- **Cause:** An older prompt placed the language instruction before the caller's latest words.
- **Fix:** Update to the current code. It adds the language instruction after the current caller
  turn and reads the current language for every reply. The regression tests are in `tests/test_llm.py`.

## An approved Calendar fact or ordinary frustration is redirected

- **Symptom:** An approved Google Calendar statement, conversational acknowledgement, or a phrase
  such as “I already told you that” receives an out-of-scope redirect.
- **Cause:** Older scope matching treated ordinary context words or shared Hindi words as evidence
  for a restricted topic.
- **Fix:** Update to the current scope validator and prompt. It keeps only meaningful trigger
  matches and allows ordinary words around approved facts. Run the related tests in
  `tests/test_output_guardrail.py` and `tests/test_scope_validator.py`.

## A saved call ends with `stt_unavailable`

- **Symptom:** The final call record has `ended_reason` set to `stt_unavailable`.
- **Cause:** One historical saved call ended this way; its saved report did not confirm the cause.
- **Fix:** Check that call's worker log for the provider error and close code, then check the
  network and Sarvam service. Keep the failed call in uptime counts. The project has not recorded a
  verified fix for that historical call.

## Local `SCENARIO` in `.env` does not select another YAML

- **Symptom:** A local Python run still loads presale after `SCENARIO` was added to `.env`.
- **Cause:** `src.main` calls `load_scenario()` before Pydantic loads `.env`; the scenario loader
  reads the process environment directly.
- **Fix:** Set `SCENARIO` in the shell that starts the local process. Docker Compose loads `.env`
  into the container before startup. The default is `presale`.
