# Setup

Use Python 3.12. The first call uses LiveKit and Sarvam services, so it needs working credentials
and an internet connection. Running a call can use paid API credits.

## Windows

1. Install Git and Python 3.12. On the Python installer, enable the Python launcher or add Python
   to `PATH`.
2. Clone the repository and open PowerShell in its folder.
3. Create a project environment and install the runtime dependencies:

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements-docker.txt
   ```

   If `py` is not available, install uv using its [official Windows instructions](https://docs.astral.sh/uv/getting-started/installation/), then run:

   ```powershell
   uv python install 3.12
   uv venv --python 3.12 .venv
   uv pip install --python .venv\Scripts\python.exe -r requirements-docker.txt
   ```

4. Copy `.env.example` to `.env` and edit `.env` in a text editor. In PowerShell:

   ```powershell
   Copy-Item .env.example .env
   ```

   Set `LIVEKIT_URL`,
   `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, and `SARVAM_API_KEY`. `BACKUP_LLM_API_KEY` is optional.
   Do not paste the file into chat or commit it.
5. Check that the required settings are present. The command prints status, not key values:

   ```powershell
   .venv\Scripts\python.exe -m config.settings
   ```

6. Start the worker:

   ```powershell
   .venv\Scripts\python.exe -m src.main start
   ```

7. In the LiveKit Cloud project matching `LIVEKIT_URL`, open **Agents**, select `callsathi`, and
   start a session from its console. Allow microphone access and speak. Keep the worker terminal
   open while you test.

## macOS

1. Install Git and Python 3.12 from [python.org](https://www.python.org/downloads/macos/) or use a
   Python 3.12 installation already available as `python3.12`.
2. Clone the repository and open Terminal in the project folder.
3. Create the virtual environment and install the runtime dependencies:

   ```sh
   python3.12 -m venv .venv
   .venv/bin/python -m pip install -r requirements-docker.txt
   ```

4. Copy `.env.example` to `.env` and fill in the required LiveKit and Sarvam values in a text
   editor. Keep `.env` private:

   ```sh
   cp .env.example .env
   ```
5. Check the settings and start the worker:

   ```sh
   .venv/bin/python -m config.settings
   .venv/bin/python -m src.main start
   ```

6. Join from **Agents → callsathi → Console** in the same LiveKit Cloud project. Allow microphone
   access and speak.

## Linux

1. Install Git, Python 3.12, and the Python `venv` package using your distribution's package
   manager. Confirm `python3.12` runs.
2. Clone the repository and open a terminal in the project folder.
3. Create the virtual environment and install the runtime dependencies:

   ```sh
   python3.12 -m venv .venv
   .venv/bin/python -m pip install -r requirements-docker.txt
   ```

4. Copy `.env.example` to `.env` and fill in the required LiveKit and Sarvam values in a text
   editor. Keep `.env` private:

   ```sh
   cp .env.example .env
   ```
5. Check the settings and start the worker:

   ```sh
   .venv/bin/python -m config.settings
   .venv/bin/python -m src.main start
   ```

6. Join from **Agents → callsathi → Console** in the same LiveKit Cloud project. Allow microphone
   access and speak.

## Development dependencies

To run the offline tests or use the dataset and analysis scripts, install the full pinned project
requirements instead of the runtime-only file:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
```

On macOS or Linux, use `.venv/bin/python` in place of the Windows interpreter path. Live API tests
are skipped by default. See [Deployment](DEPLOYMENT.md) to run the container.
