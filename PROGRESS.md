# Progress

## Phase 1: accounts and keys (2026-12-16)

Built:
- `.gitignore`: .env, .venv, logs/*, scratch/output, recordings, console-recordings, Python caches.
- `.env.example`: LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET, SARVAM_API_KEY, BACKUP_LLM_API_KEY.
- `scratch/check_keys.py`: one request per service, prints OK or a one-line error with secrets scrubbed.
  - LiveKit: `room.list_rooms`.
  - Sarvam: 5-token chat completion on `sarvam-105b-conversations` at `/v1` (the endpoint the plugin uses for this model).
  - Gemini (backup LLM): list one model, key sent in the `x-goog-api-key` header, not the URL.
- `scratch/hello_agent.py`: English-only agent. STTRealtime saaras:v4, LLM sarvam-105b-conversations,
  TTS bulbul:v4-flash with speaker `shubh_en_narration_gentle`, `vad=None`, `turn_detection="stt"`.

Decisions:
- Backup LLM provider is Google Gemini.
- Python 3.12 (Astral build, `py -V:Astral/CPython3.12.16`). 3.14 is installed too but not tried.
- Turn detection is `"stt"`: with `vad=None`, Sarvam's server-side end-of-speech ends the turn.
- python-dotenv is installed alongside livekit-agents; it is not a livekit dependency.

Found in the 1.9.3 source:
- `python <file> console` is the deprecated legacy CLI but still works in 1.9.3. `lk agent console` and
  `python -m livekit.agents console` need the separate LiveKit `lk` CLI.
- STTRealtime defaults to `saaras:v3-realtime`, so `model="saaras:v4"` must always be passed.
- TTS defaults to `bulbul:v3`; v4-flash speakers are different names from v3 (e.g. no plain `shubh`).
- `livekit-plugins-openai` is pulled in because `sarvam.LLM` subclasses the OpenAI plugin's LLM.

Setup (later the same day):
- Rules moved into PLAN.md Part 1; rules.md deleted. No other file mentioned rules.md.
- `.venv` created with Python 3.12.16: livekit-agents 1.9.3, livekit-plugins-sarvam 1.9.3, python-dotenv 1.2.4.
- `.env` created from `.env.example`; keys still to be typed in by hand.
- `hello_agent.py` appends each reply's `e2e_latency` (caller stops speaking -> agent starts speaking,
  from the assistant ChatMessage metrics on `conversation_item_added`) to `scratch/output/latency.txt`.
  The greeting has no e2e_latency and is skipped. Tested offline with fake messages.

Live run (2026-12-16):
- check_keys: LiveKit, Sarvam and Gemini all OK (LiveKit first failed with 401 until the key/secret was fixed).
- Spoken exchange in console mode worked, reported by the user.
- e2e_latency over 4 replies: 0.981 s, 1.191 s, 1.031 s, 0.981 s (mean 1.05 s, max 1.19 s),
  all under the 1.5 s target. Console mode only, so no network hop to a LiveKit room.
- Not done: the LiveKit CLI (`lk`) 2.16.4+ from the Phase 1 checklist is not installed. It was not
  needed, because the legacy `console` command works without it.

Verified offline: Ruff clean; check_keys prints MISSING with no .env and a scrubbed auth error for each
service with fake keys; AgentSession builds with these options; console sees the mic and speakers.
Not verified: real keys, and a spoken conversation.

## Phase 2: choose the voices (2026-12-16)

Built:
- `scratch/voice_samples.py`: 3 female pairs on bulbul:v4-flash speak the same 5 lines
  (greeting, "500 calls a day", Friday 18 December 3:30 PM, Hindi-English business mix, apology).
  - Pairs: simran_en_customer + simran_hi_conversation, ishita_en_customer + ishita_hi_banking,
    shalini_en_customer + shalini_hi_companion. English in en-IN, Hindi in hi-IN.
  - Goes through the plugin's REST path (`sarvam.TTS(...).synthesize().collect()`, codec wav),
    the same speaker and model check the bot will use. Own aiohttp session, since there is no job context.
  - Output: `scratch/output/<pair>_<en|hi>_<nn>_<line>.wav`, mono 22,050 Hz. Existing files are
    skipped; files are written via `.part` and renamed, so a failed call never leaves a file that gets skipped.
  - Prints characters per file (Python `len`, i.e. Unicode code points) and the total, with a rupee estimate.

Decisions:
- Hindi is in Devanagari with business words (Pro plan, CRM integration, WhatsApp follow-up, setup)
  in Latin script. The English mixed line starts with "जी हाँ" in Devanagari, to hear how an en-IN
  voice handles a Hindi phrase.
- Hindi verbs are feminine (सकती, पाई) because all three voices are female.
- Sample lines live in the script, not YAML: they are a one-off test, not bot speech.

Run (2026-12-16):
- 30 files made, 2,115 characters sent (about Rs 4.23). Second run: 30 skipped, 0 characters.
- Every file has audio: 3.4 to 9.0 s, peaks near full scale.
- Ruff is not installed in .venv or on PATH, so only `py_compile` was run on the script.

Chosen (2026-12-16, by the user):
- English: `simran_en_customer` (en-IN). Hindi: `simran_hi_conversation` (hi-IN). Model bulbul:v4-flash.
- The voice is female, so every Hindi line where the bot speaks about itself uses feminine verbs
  (सकती हूँ, पाई, रही हूँ, करूँगी), never masculine (सकता, पाया, रहा, करूँगा).
  This applies to YAML text and to the LLM system prompt.
