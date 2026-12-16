# Debugging time log

## Entry template

Copy this section for each debugging session:

### YYYY-MM-DD — short issue name

- **Phase:**
- **Problem:**
- **What I tried:**
- **Result / fix:**
- **Time spent:**

## Sessions

### 2026-12-16 — Phase 6 LiveKit room and greeting check

- **Phase:** 6 — The bot speaks
- **Problem:** The worker initially stopped because `LIVEKIT_URL` was not passed into its process.
  After startup settings were wired in, the worker registered, but LiveKit reported a ping timeout
  and the Playground remained waiting for an agent audio track.
- **What I tried:** Loaded the existing settings in `src.main`, restarted the worker, connected from
  the LiveKit Playground, and examined the worker registration and reconnect logs.
- **Status:** RESOLVED by the later live run recorded below.
- **Result / fix:** The settings handoff and subsequent Phase 6 fixes allowed the worker to complete the
  live greeting. The earlier ping timeout did not prevent the successful final run.
- **Time spent:** Not tracked during the session.

### 2026-12-17 — Sarvam key missing in LiveKit job process

- **Phase:** 6 — The bot speaks
- **Problem:** The job traceback says `Sarvam API key is required`; the LiveKit child process did not
  inherit `SARVAM_API_KEY` from the loaded settings.
- **What I tried:** Updated startup to export the configured Sarvam key into the worker environment and
  added a regression assertion. Full offline tests and Ruff checks pass.
- **Status:** UNRESOLVED pending a live restart and greeting check.
- **Time spent:** Not tracked.

### 2026-12-17 — Speech handle API mismatch

- **Phase:** 6 — The bot speaks
- **Problem:** The LiveKit 1.9.3 `SpeechHandle` has no `.wait()` method; the job crashed after TTS
  connected because the code awaited the wrong method. The log also showed a default TurnDetector
  warning despite Phase 6 having no listening pipeline.
- **What I tried:** Checked the installed SDK source. Changed the code to await
  `SpeechHandle.wait_for_playout()` and explicitly disabled turn detection while retaining `vad=None`.
- **Status:** RESOLVED by the live greeting check recorded below.
- **Time spent:** Not tracked.

### 2026-12-17 — Phase 6 live greeting confirmed

- **Phase:** 6 — The bot speaks
- **Problem:** Confirm the worker can deliver the configured greeting to a browser participant.
- **What I tried:** Restarted the worker after fixing the `SpeechHandle` method and connected from the
  LiveKit Agent Console.
- **Result / fix:** Sarvam TTS completed; the user confirmed hearing the greeting. Phase 6 live check
  passed. A chat-text warning appeared when testing input, which is outside this speak-only phase.
- **Status:** RESOLVED
- **Time spent:** Not tracked.
