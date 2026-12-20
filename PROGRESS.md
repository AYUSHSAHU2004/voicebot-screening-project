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

## Phase 3: repo and settings (2026-12-16)

Built:
- Section 7.1 layout. `src/`: main, livekit_manager, stt_engine, llm_processor, tts_engine,
  language_detector, conversation_manager, scope_validator (each a docstring only), plus `__init__.py`.
  `config/`: `__init__.py`, `settings.py`, `scenarios/` and `prompts/` (each holds a `.gitkeep` so git keeps it).
  `tests/`: test_stt, test_llm, test_language_switching, test_scope_validation (docstring only),
  `test_settings.py`, `conftest.py`. `logs/.gitkeep`. `docs/`: ARCHITECTURE, SETUP, DEPLOYMENT,
  TROUBLESHOOTING (placeholder heading each).
- `config/settings.py`: pydantic-settings `Settings`, loaded by `load_settings(env_file)`.
  - Required: LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET, SARVAM_API_KEY. Optional: BACKUP_LLM_API_KEY.
  - Keys are SecretStr; LIVEKIT_URL is a plain str with `repr=False`, so print/repr show no value at all.
  - `KEY=` with no value counts as missing (`env_ignore_empty`). Extra keys in .env are ignored. Frozen.
  - Errors raise `SettingsError` naming the keys only ("missing or empty: SARVAM_API_KEY"), built from
    the error locations; Pydantic's own message (which can echo input) is suppressed and hidden.
  - Default .env path is the project root, not the working directory.
  - `python -m config.settings` checks .env: exit 0 with "Settings OK", or exit 1 naming the missing keys.
- `requirements.txt`: direct dependencies pinned to the installed versions (livekit-agents[sarvam] 1.9.3,
  livekit-plugins-sarvam 1.9.3, pydantic 2.14.4, pydantic-settings 2.16.4, python-dotenv 1.2.4,
  ruff 0.17.7, pytest 9.2.0). `pip install -r requirements.txt --dry-run` installs nothing; `pip check` clean.
- `pyproject.toml`: tool config only. Ruff: py311, line length 100, rules E W F I N UP B D (google
  docstrings). Markdown excluded from `ruff format`, because Ruff 0.17 reformats code blocks in PLAN.md.
  pytest: `pythonpath = ["."]`, `--strict-markers`, `live` marker.
- `tests/conftest.py`: tests marked `live` are skipped unless `pytest --run-live`.
- `.gitignore`: added `!logs/.gitkeep` after `logs/*`.
- `README.md`: setup steps, key table, lint and test commands, layout.

Decisions:
- BACKUP_LLM_API_KEY is optional; Phase 3 lists only the four keys above as required.
- A live test is skipped (shown as SKIPPED with a reason), not deselected, so you see that it exists.
- PyYAML 6.0.5 is already installed (pulled in by livekit-agents) but not pinned yet; Phase 4 adds it.
- Settings tests live in a new `tests/test_settings.py`, since none of the spec's four test files fits.

Scratch scripts: Ruff found 15 issues (long lines, import wrapping, docstring first lines). Fixed with
layout-only changes (`ruff format`, wrapped strings and docstrings, two local variables for rupee
totals in voice_samples.py). No behaviour change; all three still compile. Not re-run against the APIs.

Verified: Ruff check and format clean on the whole repo. pytest: 17 passed (fake values in temporary
.env files; the real .env and real environment keys are kept out). A temporary `live` test was skipped
by default and ran with `--run-live`, then deleted. `python -m src.main` exits 0 (does nothing yet).
`python -m config.settings` with the real .env: "Settings OK", no values printed.
Not verified: deleting a key from the real .env by hand (covered by tests on temporary files).

## Phase 4: scenario config (2026-12-16)

Built:
- `config/scenario.py`: one strict Pydantic schema for scenario names, company/product, prompt path,
  allowed and banned topics, qualification fields, language voice/greeting/fallback settings, and limits.
- `load_scenario()` selects `SCENARIO`, defaults to presale, and reports the config filename and field
  for unknown scenarios, malformed/missing fields, missing prompt files, and speaker-language mismatch.
- `src/main.py` calls the loader at startup, so invalid scenario configuration prevents application startup.
- Three YAML configs and three prompt files. Presale uses CallSathi, the selected Simran English and
  Hindi voices, bilingual greetings, ordered lead fields and bounded runtime settings. Sales and
  marketing are valid placeholders for Phase 17.
- `tests/test_scenario_config.py`: file loading, default and environment selection, startup validation,
  and each requested failure with file/field checks. Added PyYAML to `requirements.txt`.

Decisions:
- Prompt paths are relative to `config/`, keeping each scenario YAML portable within this project.
- The presale prompt sets the aap, Devanagari and feminine Hindi voice rules. Spoken lines and redirects
  remain in YAML.

Verified: `.venv\\Scripts\\python.exe -m pytest` (28 passed); `.venv\\Scripts\\python.exe -m ruff check .`
and `.venv\\Scripts\\python.exe -m ruff format --check .` both pass.

## Phase 5: conversation state and app logging (2026-12-16)

Built:
- `src/conversation_manager.py`: `ConversationContext` with exactly the ten requested fields, isolated
  mutable defaults, caller-only turn counting, validated `en`/`hi` language switches, and JSON export.
  Each conversation history item has role, content, language and an ISO-8601 timestamp.
- `src/logging_setup.py`: JSON log formatter with timestamp, level, message and conversation ID; the ID
  is carried in a `ContextVar` and can be bound/reset around each call.
- `tests/test_conversation_manager.py`: validates the exported shape and verifies concurrent async calls
  keep separate history and log identifiers.

Verified: `.venv\\Scripts\\python.exe -m pytest` (30 passed); Ruff check and format check both pass.

## Phase 6: the bot speaks (2026-12-16)

Built:
- `src/tts_engine.py`: `build_tts(language)` uses the selected scenario voice and language code with
  bulbul:v4-flash, linear16, 24,000 Hz and `min_buffer_size=30`.
- `src/livekit_manager.py`: registers an `AgentServer` room handler, waits for the caller, creates a
  `ConversationContext`, starts an audio-output-only session, says the English YAML greeting once,
  records the assistant turn, waits for the caller to leave and closes the session.
- `src/main.py`: supports `python -m src.main console`, `dev` and `start` through the installed LiveKit
  CLI (console is the default if no mode is supplied).
- `tests/test_livekit_manager.py`: fake TTS/session verifies one spoken greeting, one recorded turn and
  session cleanup after caller disconnect.

Verified: the initial offline suite passed; see Phase 6 follow-up for the final live validation status.

Phase 6 follow-up:
- The first manual startup exposed that the LiveKit worker did not receive `LIVEKIT_URL` from `.env`.
  `src/main.py` now loads the existing Pydantic settings and exports the required LiveKit URL/key/secret
  into the worker process environment without printing them.
- Added a test for the startup settings handoff. Full suite: 32 passed; Ruff check and format check pass.
- A later live job traceback showed the same child process also lacked `SARVAM_API_KEY`. Startup now
  exports that value too; a regression assertion was added and the full suite still passes (32 tests).
  Live greeting remains unverified; the debugging log remains unresolved until the next live check.
- A subsequent job log showed `SpeechHandle.wait()` is not in the installed LiveKit 1.9.3 API. Source
  confirms the method is `wait_for_playout()`. Updated the call and explicitly disabled turn detection
  for this speak-only phase. Full suite remains 32 passed; Ruff checks pass.
- Live check passed (2026-12-17): user confirmed hearing the English greeting from the LiveKit Agent
  Console. Sarvam TTS completed and the session closed on participant disconnect. Phase 6 is complete.

## Phase 7: the bot listens (2026-12-17)

Built:
- `src/stt_engine.py`: `build_stt()` returns Sarvam `STTRealtime` using `saaras:v4`, fast stream,
  transcribe mode, `en-IN`, and the selected scenario's product as its keyterm.
- `src/livekit_manager.py`: session now enables microphone input with `vad=None` and
  `turn_detection="stt"`. `TranscriptionAgent` logs interim transcripts at debug level, stores only
  nonempty final transcripts as caller turns, and deduplicates by Sarvam's utterance index (the request
  ID identifies the WebSocket stream and is shared by multiple utterances). Its empty LLM
  stream keeps this phase transcription-only.
- `docs/ARCHITECTURE.md`: notes that Sarvam server-side speech detection supplies the VAD requirement.
- Added tests for STT constructor options and fake partial/final transcript event order, empty finals,
  and duplicate finals.

Verified: `.venv\\Scripts\\python.exe -m pytest` (34 passed); Ruff check and format check pass.
Not yet verified live: ten spoken sentences appear as final transcripts once each in LiveKit.

## Phase 8: the bot replies (2026-12-17)

Built:
- `src/llm_processor.py`: `build_llm()` uses the selected scenario's temperature and token limit;
  `PresaleAgent` seeds LiveKit chat context from saved turns and applies a temporary CallSathi prompt.
- Set the presale token limit to 150 with temperature 0.3.
- `src/livekit_manager.py`: connects the LLM to the existing STT/TTS session and records each unique
  assistant transcript after playout. Installed LiveKit 1.9.3 source confirms interrupted replies
  provide the synchronized text that actually played.
- `tests/test_llm.py`: fake LLM verifies earlier user and assistant turns reach the model and the
  spoken response is saved once. Session tests cover assistant recording and interruption text.

Verified: `.venv\\Scripts\\python.exe -m pytest` (37 passed); Ruff check and format check pass.
Live check passed (2026-12-17): user completed the 10-turn English call and confirmed the bot
recalled the fact from turn 2 when asked at turn 9. Phase 8 is complete.

## Phase 9: turn-taking and latency logging (2026-12-17)

Built:
- Added a validated `turn_handling` schema and settings to all three scenario YAML files:
  STT turn detection, fixed endpointing (0.25 to 2.0 seconds), VAD interruption with one-word minimum,
  1.5-second false-interruption timeout, and preemptive generation disabled.
- `src/livekit_manager.py` passes the selected scenario's settings to `AgentSession`. Each unique
  `conversation_item_added` event stores its four latency metrics on the matching history turn,
  converts available values from seconds to milliseconds, preserves missing values as null, and logs
  the metrics with the interruption flag.
- `src/conversation_manager.py` attaches latency metrics to the latest matching caller or assistant
  history item. `tests/test_turn_metrics.py` covers correct turn association, null values and logging.

Verified: `.venv\\Scripts\\python.exe -m pytest` (39 passed); Ruff check and format check pass.
Live check passed (2026-12-17, from the supplied log): assistant replies were marked
`caller_interrupted=True` when cut off. A sentence with a pause was transcribed in two caller items,
and the assistant replied after the caller continued. "Hmm" was transcribed and received a response.
The turn log lines included all four latency fields, with unavailable values shown as `None`.
Phase 9 is complete.

## Phase 10: Hindi-only calls (2026-12-17)

Built:
- Added validated `START_LANGUAGE=en|hi` to settings and `.env.example`; the startup process passes
  the selected value to the LiveKit worker. It defaults to English.
- `src/livekit_manager.py` uses the selected language for the initial ConversationContext language,
  STT, TTS voice, greeting and reply instructions. No mid-call language switching was added.
- `src/stt_engine.py` reads the BCP-47 code from the scenario language config. The LLM prompt for Hindi
  calls requires Devanagari, keeps calendar/demo/team in English, uses respectful aap, and uses feminine
  self-reference.
- Reviewed and revised Hindi greetings, fallbacks and redirects across all three YAML files. Tests
  check that no configured Hindi line uses informal tum/tu pronouns.
- Added tests for Hindi setting propagation, `hi-IN`, the configured Hindi speaker and Hindi prompt.

Verified: `.venv\\Scripts\\python.exe -m pytest` (48 passed); Ruff check and format check pass.
Not yet verified live: complete a 10-turn Hindi call and have a fluent Hindi speaker review the
greeting, replies and pronunciation.

## Phase 11: language detection (2026-12-17)

Built:
- Added validated `language_detection` settings to all scenario YAML files: confidence threshold
  0.8 and minimum sentence length of three words.
- `src/stt_engine.py` now configures Sarvam `STTRealtime` with `language="auto"`. Installed
  Sarvam 1.9.3 source confirms that `language_confidence` is copied into `SpeechData.metadata`.
- `src/language_detector.py` is a pure decision function for explicit English/Hindi requests,
  confident sentence changes, shared short phrases, Hindi-English mixed sentences, low confidence,
  Urdu-as-Hindi, and repeated unsupported-language detections. Roman Hindi word cues are used only
  when confidence is missing or to recognize mixed sentences.
- `PresaleAgent.stt_node` reads confidence from final transcript metadata, stores each final once,
  and logs its decision. Decisions are not applied in this phase. Unsupported-language streaks
  are kept on the per-call context without changing its ten-field exported JSON shape.
- `tests/helpers.py` adds `run_turn()` so tests invoke the same language decision method before
  `session.run()`. Added over 30 decision cases and coverage of the STT metadata hook.

Verified: `.venv\\Scripts\\python.exe -m pytest` (86 passed); Ruff check and format check pass.
Manual check deferred: make a mixed English/Hindi call and review the logged decisions. The user
will complete manual checks after finishing the implementation phases.

## Phase 12: switch the reply language (2026-12-17)

Built:
- `PresaleAgent.apply_language()` validates the target, updates the active Sarvam TTS language code
  and speaker together, then records the switch in `ConversationContext.language_history`. A request
  to stay in the current language makes no TTS call and adds no history entry.
- `stt_node` applies a switch decision before forwarding its final transcript, so the next LLM reply
  uses the updated voice.
- `llm_node` copies each request's chat context and prepends a language instruction based on
  `current_language` at request time. Hindi instructions retain Devanagari, aap and feminine verbs.
- Tests cover the TTS code/voice pair, an English-Hindi-English-Hindi reply sequence, same-language
  no-op behavior, and prior conversation turns reaching the LLM after switches.

Verified: `.venv\\Scripts\\python.exe -m pytest` (87 passed); Ruff check and format check pass.
Manual check deferred: complete a 12-turn English-Hindi-English-Hindi call and confirm each reply
uses the matching language and voice.

## Phase 13: confirm language and remember (2026-12-17)

Built:
- Added a short English/Hindi language-choice line to every scenario's YAML. The agent says the
  exact configured line when the first Hindi sentence needs confirmation or a detector decision is
  `ask`.
- Preference answers work in English, Hindi, Roman Hindi (`koi bhi`) and `whichever`. An unclear
  answer keeps the current language and clears the wait state, so the prompt does not loop.
- A caller question held while asking for a language choice is passed to the next LLM request after
  the preference is settled. Caller and assistant turns remain in the shared history with their
  respective language tags; transient preference state stays outside the exported JSON shape.
- `tests/helpers.py` now records a test caller turn and invokes the same `process_language_turn()`
  path used by `stt_node` before `session.run()`. Text scenario tests cover one prompt, answer
  handling, no-loop fallback and answering the held question.
- Added `tests/test_live_language_memory.py`, marked `live`, with five English facts recalled in
  separate Hindi questions. It was not run against the API.

Verified: `.venv\\Scripts\\python.exe -m pytest` (98 passed, 1 live test skipped); Ruff check and
format check pass.
Manual checks deferred: test the first-Hindi preference question and answer by voice, then run the
five-fact live memory test after finishing the implementation phases.

## Phase 14: product facts and system prompt (2026-12-17)

Built:
- Added an `ApprovedFact` schema and ten concise bilingual facts to `presale_config.yaml`, each with
  a stable ID and topic. The facts cover CallSathi's customer-call automation, appointment handling,
  reminders, common questions, English and Hindi calls, and Google Calendar. They contain no prices,
  timelines, customer names or statistics.
- Added `config/prompts/presale_system_prompt.txt` with the eight required sections. The prompt builder
  injects approved facts and configured topic redirects from YAML at startup and rejects missing or
  unfilled prompt placeholders.
- `PresaleAgent` now uses the built prompt. It asks about the caller's business before describing
  features, and directs questions about unlisted CallSathi details to the sales team with a meeting
  offer.
- Added offline fact/prompt checks and two `live` judge-LLM tests: a clinic presale conversation and
  five questions about unlisted features. Both live tests remain skipped by default.

Decision: the repository did not contain the assignment's exact scenario 1 transcript, so the live
scenario test uses a clinic presale conversation to exercise the product and discovery requirements.

Verified: `.venv\\Scripts\\python.exe -m pytest` (101 passed, 3 live tests skipped); Ruff check and
format check pass. The prompt-size test prints an estimate of about 1,250 tokens and 4,247 characters.
Manual checks deferred: review the facts and full prompt shared in chat; after finishing implementation phases,
run the scenario conversation and the five unlisted-feature checks against the live judge models.

## Phase 15: lead capture (2026-12-17)

Built:
- Added the nine optional lead fields to the presale qualification config and registered a
  `save_lead_details` LiveKit function tool. It accepts multiple values in one call, saves explicit
  business details in `entities_extracted`, and replaces earlier values when corrected.
- Counts accept digits, English number words, Roman Hindi and Devanagari numerals/number words;
  `five hundred` and `paanch sau` normalize to `500`. Phone numbers require ten digits, allowing an
  optional `+91` prefix.
- Contact names and phone numbers stay in private per-call pending state until the caller confirms a
  YAML-configured readback. A refusal marks the field declined so it is excluded from future asks.
- Each turn receives a deterministic `user_intent` from the six allowed categories, without another
  LLM call. The LLM also gets the saved, missing, pending and declined field lists, and is instructed
  to ask for at most one missing detail when it fits naturally.
- Added tests for multi-field saves, corrections, invalid numbers, Hindi number forms, confirmation,
  refusal, intent classification, tool registration and dynamic missing-field instructions.

Decision: unconfirmed contact values live in `ConversationContext`'s private runtime state and are
copied to `entities_extracted` only after an affirmative confirmation. The exported context shape stays
unchanged.

Verified: `.venv\\Scripts\\python.exe -m pytest` (121 passed, 3 live tests skipped); Ruff check and
format check pass. Live service and voice checks were not run.
Manual check deferred: try a voice call with multiple details in one turn, correct one value, refuse a
detail, and confirm name and phone readbacks only save after an explicit yes.

## Phase 16: meeting booking (2026-12-17)

Built:
- Added a strict booking config schema and bilingual prompts to the presale YAML. The configured
  sales contact is `CallSathi Sales Team`; no phone number was present in the project, so none was
  invented.
- Added `src/booking.py` and `scripts/seed_booking_slots.py`. The script seeds the next 14 IST
  calendar days with future weekday slots from 10:00 to 18:00 IST in 30-minute increments. SQLite
  stores timestamps in UTC, and a unique constraint on `bookings.slot_id` prevents double booking
  even when callers race for the same slot.
- Registered `check_slots`, `book_meeting` and `get_sales_contact` tools. The caller must confirm a
  full date when saying ambiguous Roman Hindi or Devanagari `kal`/`parso`, and then confirm the exact
  offered slot before booking. The LLM receives the current IST weekday and date on every generated
  reply. Booking references use the configured line and repeat the reference once; the agent is
  instructed never to offer email or text messages.
- Database failures return the YAML apology and configured sales team contact. Add a real sales phone
  number to `sales_contact.phone` when one is available.
- Added offline tests for English and Hindi bookings, ambiguous dates, past dates, weekends, full
  days, repeated seeding, concurrent double booking, reference readback, and database read/write
  failures.

Verified: `.venv\Scripts\python.exe -m pytest -q` (135 passed, 3 live tests skipped); Ruff check and
format check pass.
Manual check deferred: seed the database, book a meeting once in English and once in Hindi, and
confirm both saved UTC bookings display the intended IST weekday, date and time.

## Phase 17: sales and marketing config (2026-12-20)

Built:
- `config/scenarios/sales_config.yaml` and `marketing_config.yaml`, made from the presale file so
  they share its approved facts, Simran voices, banned topics, lead-capture lines, booking, escalation,
  caller handling, noise and reliability settings. Each has its own greeting in English and Hindi,
  allowed topics and lead-field order and descriptions.
- Sales: callers ready to buy. It CAN confirm requirements, explain the next step and book a call
  with the sales team. It CANNOT quote prices or discounts, take payment, card, UPI or bank details
  (new `payments` topic), place orders, agree contracts, promise dates or name competitors.
- Marketing: campaign callers. It CAN thank them, learn their interest, share approved facts and
  offer a demo meeting. It CANNOT give offers, trials or promo codes (`offers_and_promotions`),
  promise results (`guaranteed_results`), name customers or share case studies
  (`customer_references`), and must stop after a caller says no.
- `config/prompts/sales.md` and `marketing.md`: full prompts with the CAN and CANNOT lists, approved
  facts, voice, language and tone rules, and two English and two Hindi examples each.
- `tests/test_scenario_config.py`: 8 offline tests (both files are filled in, each answers a caller's
  "Hello" in a text-only AgentSession and the model receives that scenario's prompt, and each new
  topic is redirected by Gate 1 without calling the model), plus 2 `live` greeting tests.
- README and `docs/CONFIGURATION.md` now say presale is the scenario built and tested, and the other
  two are configuration only.

Decisions:
- The assignment spec was not in the repository, so its section 2.3 lists could not be copied. On
  the user's instruction, the CAN and CANNOT lists were written to suit CallSathi. Check them
  against the spec before submitting.
- Lead fields keep the presale names, because `save_lead_details` accepts only those. A marketing
  consent or lead-source field would need a code change.
- Non-presale prompts are used as written (`build_system_prompt`), so the approved facts are written
  into each prompt as well as the YAML. Keep them in step when facts change.

Verified: `tests/test_scenario_config.py` 23 passed, 2 live skipped. Full suite: 689 passed,
8 skipped, 1 failed. The failure is the known Phase 34
`test_phase34_request_limiter_paces_every_chat_start` timing test; run alone it passed twice and
failed once, so it depends on timer resolution, not on this phase. Ruff check passed. `ruff format
--check` flags `src/llm_processor.py`, which this phase did not change.

Manual checks: compare both CAN and CANNOT lists with section 2.3 of the spec; have a fluent Hindi
speaker read the new greetings and redirects; optionally run `pytest --run-live -k
live_config_only` (two short Sarvam text requests).

## Phase 18: banned-topic content (2026-12-17)

Built:
- Added all eight Phase 18 topics to the presale YAML: pricing, discounts, orders and contracts,
  timelines, competitors, legal and compliance, unrelated requests, and manipulation.
- Added ten trigger phrases per topic in English, Devanagari and Roman Hindi, plus allowed lookalike
  business statements in all three forms. The examples include the requested pricing-call and
  discount-question statements.
- Added two full redirect variants per topic in English and Hindi. The Hindi lines use `aap` and
  feminine first-person forms where the bot refers to itself. Manipulation redirects stay on CallSathi
  and business call handling without discussing meta topics.
- Extended the configuration model to carry language-grouped phrases, allowed examples and redirect
  options. Existing scenario readers retain their current list and redirect fields; no scope gate or
  response logic was added in this content phase.
- Kept the compact legacy redirect cues short because Phase 14 inserts them into the system prompt;
  the full reviewable redirect text is in `redirect_options`.

Verified: `.venv\Scripts\python.exe -m pytest -q` (139 passed, 3 live tests skipped); Ruff check and
format check pass.
Manual check pending: review the redirect table in chat and have a fluent Hindi speaker read the
Hindi variants aloud before marking Phase 18 complete.

## Phase 19: Gate 1, check the question (2026-12-17)

Built:
- Added `src/scope_validator.py` with `check_input()`, which normalizes Unicode text, punctuation,
  spacing and common Roman Hindi spellings, then matches only the selected scenario's YAML triggers
  and allowed examples. Results identify a clear or possible topic match and any allowed part.
- Added `PresaleAgent.handle_user_text()` as the single gate called by LiveKit's
  `on_user_turn_completed()` and the offline `tests/helpers.py` turn helper. Clear matches are saved
  to both conversation histories, redirected with rotating YAML lines, then stopped with
  `StopResponse`. Possible and mixed matches reach the LLM with a note about the restricted part.
- Gate failures are logged and fail open to the LLM. Each match records the caller turn, topic,
  input layer and caller words in per-call runtime state and logs.
- Added coverage for every configured trigger and allowed phrase, a representative direct pricing
  request for assignment scenario 3, Roman Hindi normalization, mixed questions, redirect history
  and rotation, twenty normal questions, and a gate exception.

Decision: the repository and PLAN.md do not include the exact assignment scenario 3 transcript, so
the offline scenario test uses a direct pricing question to exercise the clear-block path.

Verified: `.venv\Scripts\python.exe -m pytest -q` (157 passed, 3 live tests skipped); Ruff check
and format check pass.
Manual check pending: run assignment scenario 3 by voice, then ask twenty ordinary product and
business questions and confirm none are blocked. Phase 19 remains pending its by-voice check.

## Phase 20: Gate 2, check the answer (2026-12-17)

Built:
- Added `check_output()` to `src/scope_validator.py`. It blocks currency claims, amounts and
  percentage discounts, delivery promises, configured competitor names, unapproved integrations,
  and legal or compliance commitments. It recognizes English, Roman Hindi and Devanagari number
  words, and permits caller-provided figures, meeting dates and confirmed booking references.
- Added the presale competitor list and bilingual output-guardrail fallback to the YAML config.
- `PresaleAgent.llm_node()` now buffers text through sentence boundaries, checks each complete
  sentence before yielding it toward TTS, handles Hindi danda, and preserves decimals, times and
  common abbreviations. A violation drops the remaining response and emits a configured redirect;
  a checker error blocks the sentence and uses the fallback. Tool-call data passes through.
- Added fake-LLM tests asserting on the TTS-facing stream for first- and later-sentence leaks in
  English and Hindi, chunk-split leaks, Roman Hindi number phrases, tool calls, checker failures,
  and 30 ordinary sentences including caller-provided numbers, a meeting date and a booking code.

Verified: `.venv\\Scripts\\python.exe -m pytest -q` (189 passed, 3 live tests skipped); Ruff check
and format check pass.
Manual check pending: by voice, confirm the bot redirects price, discount, timeline, competitor and
unapproved-integration claims in English and Hindi without speaking the blocked claim.

## Phase 21: background audit (2026-12-17)

Built:
- Added `src/audit.py` with a strict Pydantic JSON result containing a configured topic, an
  `in_scope` boolean and a short reason. The allowed topics come from the selected scenario's
  allowed and out-of-scope topics, plus `unknown`. Invalid JSON or an unlisted topic is retried once;
  a second invalid result is stored as `unknown`.
- After LiveKit emits a completed assistant transcript, `src/livekit_manager.py` starts an audit
  task with only that caller/assistant exchange. The task captures its history index and caller-turn
  number, so out-of-order completions attach to the correct assistant turn. The existing LLM model
  handles the separate audit request with a fresh chat context.
- Audit calls have an eight-second timeout. Failures and timeouts are logged and stored as unknown;
  they do not affect the reply. Suspected leaks are appended asynchronously to `logs/review.jsonl`.
- Per-call task handles live in `ConversationContext` runtime state. When a call ends, the agent
  gives pending audits three seconds to finish, then cancels remaining tasks and records unknown.
- Added fake-LLM tests for out-of-order results, retry and unknown fallback, timeout, call-end drain,
  review-file output and reply-before-audit ordering.

Verified: `.venv\\Scripts\\python.exe -m pytest -q` (194 passed, 3 live tests skipped); Ruff check
and format check pass.
Manual check pending: complete a 10-turn voice call and confirm every assistant turn gets a topic,
in-scope label and reason, the audit begins after the reply, and the audit does not change reply latency.

## Phase 22: escalation and difficult callers (2026-12-17)

Built:
- Added strict bilingual escalation configuration to all three scenario files, with English,
  Devanagari Hindi and Roman Hindi caller triggers. All escalation, decline, calm, warning and
  goodbye lines are stored in YAML; the presale lines use respectful `aap` and feminine Hindi verbs.
- Added per-call tracking for consecutive clear out-of-scope turns, the single escalation offer,
  abusive-turn progression and call-end state. An in-scope turn resets the restricted-question
  count; decline clears the offer state and continues normal handling.
- Saved `escalated`, `escalation_reason` and `escalation_turn_number` in conversation JSON. A person
  request, upset caller, three consecutive restricted questions, or abusive sequence records its
  reason and caller turn.
- Abusive turns receive a calm reply, warning, and then a non-interruptible goodbye. The LiveKit
  session closes after the goodbye transcript is emitted following playout.
- The sales-call offer uses Phase 16's weekday slots and IST labels, speaks the configured “call
  with our sales team at” wording, stores the escalation reason in the booking row, and gives the
  configured sales contact when no slot is free or booking fails. Existing booking databases gain
  the new nullable reason column on initialization.
- Added offline tests for both languages, Roman Hindi triggers, out-of-scope streak reset, declined
  offers, frustration versus abuse, sales-contact and sales-call choices, localized slot wording,
  booking reason persistence, unavailable slots and goodbye cleanup.

Verified: `.venv\Scripts\python.exe -m pytest -q` (213 passed, 3 live tests skipped); Ruff check
and format check pass.
Fix (2026-12-18): the abuse count no longer resets on a polite turn. Before, any non-abusive turn
set it back to 0, so a caller who alternated insults with normal sentences only ever got the calm
reply. Now the count lasts the whole call: the 2nd abusive turn gets the warning and the 3rd the
goodbye, whatever comes in between. New test: abuse, polite, abuse, polite, abuse in English,
Devanagari and Roman Hindi (fails with the old reset, passes now). 220 passed, 3 live skipped; Ruff clean.
Manual check pending: by voice in English and Hindi, test three restricted questions, one in-scope
reset, frustration, a person request, declining the offer, choosing contact, booking a sales call,
no-slot fallback, and the abusive calm-warning-goodbye sequence. Confirm the goodbye ends the call.

## Phase 23: call records (2026-12-18)

Found at the start: `src/call_records.py`, `src/recover.py` and `tests/test_call_records.py` already
existed and were wired into `livekit_manager.py`, `llm_processor.py` and `audit.py`, but had no
PROGRESS entry. I reviewed them against the brief and fixed two problems:
- Masking leaks. Unmasked before: digits mixed with words ("98765 four three two one zero"), a
  leading 0, "double"/"triple", fillers inside a number ("five, uh, four"), English digit words in
  Devanagari ("नाइन एट सेवन", how Sarvam writes them in Hindi transcripts), ज़ीरो with a nukta,
  English tens ("ninety eight"), an email ending a sentence, and every spoken email in either language.
- Audio-loop blocking. Every turn line held a full masked copy of the whole context: about 70 ms of
  CPU on the event loop per line at 400 history items, and a JSONL file that grew quadratically.
  A worker thread cannot fix that (the GIL), so the line format changed instead.

Built:
- `src/call_records.py`:
  - One JSONL line per turn, appended when LiveKit adds the item (after `on_user_turn_completed`,
    checked in the 1.9.3 `agent_activity.py`), then flushed and fsynced in a worker thread.
  - Line fields: timestamp, turn_number, history_index, role, text, language, detection_confidence,
    topic, scope_result, e2e/transcription/llm_ttft/tts_ttfb latency (ms), interrupted, plus `item`
    (that turn's own history entry) and `state` (every context field except the history, with
    violations and booking reference). Cost now about 0.9 ms per line at 400 items, flat.
  - Audit results are later lines (`record_type: audit`) linked by turn_number and history_index.
  - At hang-up: a `call_end` line holding the full context once, then `logs/<id>.json` (atomic
    rename): full ConversationContext plus end_time, duration_seconds, ended_reason, escalation
    {escalated, reason, turn_number}, violations and booking_reference.
  - Masking covers everything written to logs/ (turn lines, final JSON, review.jsonl, app log
    messages). A spoken number is masked when its digits add up to 10 or more and it holds at least
    one spoken word; written numbers use a 10-digit pattern with optional +91 or 0. Spoken emails
    need "at"/"at the rate"/"एट द रेट" and a domain ending in a letters-only label after a dot.
    Live context values are never changed; real values stay in memory and SQLite only.
- `src/recover.py`: `python -m src.recover` rebuilds every JSONL that has no final JSON;
  `python -m src.recover <id>` rebuilds that call; `--all` rebuilds all; `--logs-dir` picks the
  folder (default: the project's logs/, same as the agent). A crashed call gets
  ended_reason `recovered_after_crash` and end_time = the last written line. A half-written last line is skipped.

Decisions:
- Only the audit changes a history item after its line is written (checked every mutation point),
  so crash recovery from items + last state is exact. A normally closed call is rebuilt from its
  call_end line, so it matches the saved JSON byte for byte in content.
- A 9-digit spoken run is not masked; runs of written digits alone (times like 04:30:00) are not
  masked by the word pass. Over-masking accepted: five tens words in a row ("twenty thirty forty
  fifty sixty") would be masked.
- Not handled: Hindi tens words (अट्ठानवे), and a number split across two caller turns.

Tests (`tests/test_call_records.py`, 36): exact masking in English (11 cases) and Hindi/Roman
Hindi/English-in-Devanagari (8), 10 ordinary phrases left alone, live state untouched by masking,
required turn fields and no whole history per line, crash recovery equal to the normal save except
end fields (language switch, lead, violation, escalation, booking, audit, interrupted reply), a closed
call's replay equal to its saved JSON, a half-written last line, a real child process killed after
three turns then rebuilt by `python -m src.recover`, and the CLI's skip/named/unknown-id behaviour.

Verified: Ruff check and format clean; pytest 252 passed, 3 live skipped. `python -m src.recover` on
the real (empty) logs/ exits 0. Tests write only to temporary folders.
Not verified: a real call's files on disk.

## Phase 24: analytics report (2026-12-18)

Built:
- `src/analytics.py`, run as `python -m src.analytics`. Reads every `logs/*.json` call record
  (final or recovered), prints six groups and writes the same numbers to a CSV.
  - Calls: count, average and longest duration (s), calls by ended_reason.
  - Language: caller turns and bot replies per language, switches (total, average, most per call),
    language questions asked (total, calls).
  - Topics: replies per audited topic ("not audited" for greetings and fixed lines), out-of-scope
    topics from the scope violations, most common first.
  - Scope: violations total and by layer (input/output), escalated calls total and by reason.
  - Outcome: lead fields captured per call (average, most), calls that captured each field in
    YAML order, calls with a meeting booked.
  - Speed: turns used, median and p95 (ms) for speech to text, LLM first token, TTS first audio
    and end to end.
- Options: `--since YYYY-MM-DD` (from midnight IST), `--csv PATH` (default `logs/analytics.csv`),
  `--logs-dir`. CSV columns: group, metric, key, value; the printed report and the CSV come from
  the same rows.
- Damaged files (bad JSON, not an object, missing history/duration/ended_reason/start time) are
  skipped with `Warning: skipped damaged file <name>: <reason>` on stderr and a count at the end.
  No calls (empty, missing or only damaged files): "No calls found ... Nothing to report.", exit 0,
  no CSV.

Decisions:
- Each latency stage is read only from the role LiveKit sets it on (checked in 1.9.3
  `MetricsReport`): speech to text from caller turns, the other three from bot turns. Null or
  missing values are skipped and the turn count shows how many values were used.
- Percentiles: linear interpolation between nearest ranks (numpy default, Excel PERCENTILE.INC).
- "Confirmations asked" is not a saved field (the flag is runtime-only). The report counts bot turns
  whose text is exactly the scenario's language_preference_question, which is how llm_node speaks it.
  If that YAML line changes later, older calls stop matching.
- Lead fields come from the scenario's qualification_fields; blank values do not count.
- Meetings booked counts calls with a booking reference, so two bookings in one call count once
  (only the latest reference is saved).

Tests (`tests/test_analytics.py`, 12): three calls with every one of 47 numbers worked out by hand
(including nulls skipped and percentile interpolation), command output and CSV equal to the report,
default CSV path, three kinds of damaged file, only damaged files, empty and missing folders, a call
with no latency data, `--since` at the IST midnight boundary, a bad `--since`, percentile edge
cases, and a record written by the real Phase 23 CallRecordWriter.

Verified: Ruff check and format clean; pytest 264 passed, 3 live skipped. `python -m src.analytics`
on the real (empty) logs/ prints "No calls found" and exits 0.
Not verified: a report on real calls checked against a hand count of two calls (the phase's Done when).

## Phase 25: silence and unclear speech (2026-12-18)

Found in the 1.9.3 source first:
- `AgentSession(user_away_timeout=...)` runs its timer only while the caller and the bot are both
  "listening" (cancelled while the bot speaks or thinks, held while tools run), fires "away" once,
  and stays away until the caller speaks or `reset_away_timer()` moves them back to "listening",
  which restarts the full timeout. So each "away" is one silent period; no timer of our own.
- Sarvam STTRealtime sends START_OF_SPEECH and, with `turn_detection="stt"`, that sets the caller to
  "speaking", so a caller mid-sentence is not marked away even with `vad=None`.
- An empty transcript never reaches `on_user_turn_completed` (audio_recognition.py drops it), so
  the "empty" case we can see is punctuation or spaces only.

Built:
- `config/scenario.py` and all three YAML files: new `caller_handling` block with `silence_prompts`
  (two lines), `silence_goodbye`, `unclear_repeat`, `other_language_offer` (English and Hindi,
  feminine Hindi verbs, आप), plus caller word lists `filler_words`, `yes_words`, `no_words` (en, hi,
  roman_hi). It replaces the unused `languages.<lang>.fallback_lines` placeholder from Phase 4;
  `tests/test_scenario_config.py` now checks the new Hindi lines for polite pronouns instead.
  "yes"/"no" are quoted in YAML because PyYAML reads them as booleans.
- `src/silence_handler.py` `SilenceHandler`: on "away", says prompt 1, then prompt 2, each
  interruptible and followed by `reset_away_timer()`; on the third, says the goodbye with
  `allow_interruptions=False` and ends the call with reason `silence`. Caller state "speaking" or a
  final transcript with words resets the count. If "away" arrives while the bot is not listening
  or the caller is no longer away, it says nothing and just restarts the timer. Counters and the
  task live in the call's runtime state.
- `src/livekit_manager.py`: passes `user_away_timeout=limits.silence_timeout_seconds` (8 s) to
  AgentSession, subscribes the handler to `user_state_changed` and `user_input_transcribed`, and
  ends the call through a new `end_call(reason)` that sets `ended_reason`.
- `src/stt_engine.py` `is_unclear_transcript`: unclear = no words, a single letter, or only
  filler words (runs like "hmmmm" shrink to "hmm"). A single digit and short words such as ok,
  haan, yes, no, nahi are real answers.
- `src/llm_processor.py`:
  - An unclear turn is caught at the start of `handle_user_text`: the first gets `unclear_repeat`,
    the second in a row gets `other_language_offer` and sets the language question as pending,
    with the offered language remembered. Both stop the LLM (StopResponse) and save the turn with
    scope result `unclear`. Any clear turn resets the count.
  - `process_language_turn` ignores unclear turns, so a mumble cannot use up a pending language
    question, change the language, or feed lead/booking parsing.
  - `_resolve_language_preference` accepts yes/no answers to the offer: no keeps the language,
    yes switches to the offered one (voice and language code together). Naming a language still
    works as in Phase 13.
- `docs/ERRORS.md`: started, with seven rows (three silence steps, speech after a prompt, unclear
  once, unclear twice, empty transcript).

Decisions:
- One timeout (`limits.silence_timeout_seconds`) for all three silent periods, so a silent caller
  hears the goodbye about 24 s after the bot last spoke.
- The unclear-turn check runs before the escalation-offer handling, so a mumble after an escalation
  offer leaves that offer open instead of dropping it.

Tests (`tests/test_silence_and_unclear.py`, 41): a fake session copies LiveKit's away-timer rules
on a fake clock (no real waiting; slowest test 0.17 s). Full silence sequence in English and Hindi
(nothing at 7.9 s, prompt at 8 s, goodbye not interruptible, nothing after the end), speech after
the first prompt, no prompt while speaking or thinking, run_call passing the YAML timeout and
saving `ended_reason` `silence`, unclear once, unclear twice in English and Hindi with yes/haan/हाँ
switching voice and language, four ways to decline, a clear turn resetting the count, a mumble
leaving a pending language question pending, 10 real short answers, 11 unclear inputs, lines in
every scenario, and docs/ERRORS.md matching the YAML.

Verified: Ruff check and format clean; pytest 305 passed, 3 live skipped.
Not verified: by voice (the phase's Done when).

## Phase 26: background noise (2026-12-18)

Found in the installed source first:
- `livekit-plugins-krisp` 0.5.4 and 0.5.5 need livekit-agents 1.9.4 or later, so pip would have
  upgraded LiveKit. Installed and pinned 0.5.3, which accepts 1.9.3; `pip check` is clean and
  livekit-agents is still 1.9.3.
- `krisp.voice_isolation()` returns a `rtc.FrameProcessor`. Its docstring says to pass it as
  `noise_cancellation` in `room_io.AudioInputOptions`; in 1.9.3 that goes to
  `session.start(room_options=room_io.RoomOptions(audio_input=AudioInputOptions(...)))`. Before
  this phase `room_options` was not given, which LiveKit fills with a default `AudioInputOptions()`,
  so the only change is the filter.
- It needs LiveKit Cloud by default: it authenticates with the room's token and URL, which LiveKit
  hands to the processor. The other option is a Krisp licence key plus a `.kef` model file, which we
  do not have. Without valid credentials, or if Krisp fails to start, the backend passes audio
  through unfiltered (it never blocks the caller). It retries on every frame and logs an error each
  time, so a non-Cloud server would get a lot of Krisp error lines.
- In `console` mode the console owns the audio and LiveKit skips the room audio input, so Krisp
  does not run there. Noise tests must use `dev` mode in a Cloud room.
- `sarvam.STTRealtime` takes `vad_sot_threshold` (0 to 1) and `vad_min_speech_ms` (0 or more),
  sent as `threshold` and `min_speech_duration_ms` on the connection URL, and only with
  `endpointing="vad"`, which is the default we use.
- `agent_false_interruption` gives `AgentFalseInterruptionEvent(resumed: bool)`.

Built:
- `requirements.txt`: `livekit-plugins-krisp==0.5.3`.
- `config/scenario.py` and all three YAML files: a `noise_handling` block with `noise_filter`
  (the on/off setting, true), `noise_suppression_level` (75, Krisp's default),
  `vad_sot_threshold` (0.5) and `vad_min_speech_ms` (250). The ranges are checked when the
  config loads. The two speech values are starting points until the tuning runs are done.
- `src/stt_engine.py`: `build_stt` passes the two values to `STTRealtime`. A new
  `build_noise_filter(scenario, logger)` returns `krisp.voice_isolation(...)`, or None when the
  setting is off. If Krisp cannot be imported or built, it logs a `noise_filter_unavailable`
  warning and returns None. Krisp is imported inside the function, so a broken install cannot
  stop the agent from starting.
- `src/livekit_manager.py`: `run_call` takes a `noise_filter_factory` (default
  `build_noise_filter`) and passes the result as the room's audio-input `noise_cancellation`. It
  also subscribes to `agent_false_interruption` and adds one to the call's
  `false_interruption_count` per event, logging whether the bot resumed.
- `src/call_records.py`: the count goes into each turn line's state and the hang-up snapshot,
  and is saved as `false_interruptions` in the final record. A call rebuilt after a crash keeps it.
- `docs/NOISE_TUNING.md`: the procedure for three thresholds (0.5, 0.65, 0.8) with music and
  traffic, plus filter-off baselines, and a results table to fill in.
- `docs/ERRORS.md`: rows for background noise and for a noise filter that cannot load.

Decisions:
- The count lives in runtime state, the same way as scope violations, not as a new
  `ConversationContext` field. That keeps the Phase 2 exported field list unchanged.
- The phase's third step (the bot resumes its sentence after a false interruption) needed no
  code: it is LiveKit's own `resume_false_interruption: true`, already in the YAML since Phase 4.
  It is checked by ear in the tuning runs.

Tests: `tests/test_noise_handling.py` (19):
- **Filter:** it reaches session.start as the room's noise_cancellation; the real filter is Krisp
  at the YAML level; the setting turns it off without touching Krisp.
- **Filter that cannot load:** a missing package and a broken backend each log one warning and
  give no filter, and a whole offline call still greets and saves.
- **Speech settings:** the YAML values reach the Sarvam URL for all three scenarios, changed
  values change the URL, null sends nothing, and out-of-range values are refused.
- **False interruptions:** two events are counted and saved, a clean call saves 0, and the count
  survives crash recovery.

Updated two earlier tests to the new contract: the exact `STTRealtime` arguments in
`tests/test_stt.py` now include the two values, and the fake `start()` in `tests/test_audit.py`
accepts `room_options`.

Verified: Ruff check and format clean; pytest 324 passed, 3 live skipped.
Not verified: Krisp in a real LiveKit Cloud room, the threshold runs, and the phase's Done when
(a 10-turn call with loud music where the bot finishes its sentences).

## Phase 27: backup providers (2026-12-18)

Backups chosen: LLM Gemini (`gemini-flash-lite-latest` through its OpenAI-compatible endpoint,
key in BACKUP_LLM_API_KEY); no backup voice and no backup speech to text, so the recorded
apology files are the fallback for both.

Found in the installed 1.9.3 source first (reported before building, then built as agreed):
- The LLM and STT `FallbackAdapter`s replace the session's timeout with their own
  `attempt_timeout` (LLM default 5 s, STT 10 s), so SessionConnectOptions alone does not reach
  them. The TTS wrapper does pass the session's timeout on. The session's default 3 retries
  would also re-run the whole wrapper up to 4 times.
- The wrappers do not pass on the error events of the services inside them. The session's
  error event only gets "all ... failed" with no close code, so 1003 is never visible there.
- 1003 only comes from Sarvam's speech to text (`WebSocketCloseError.close_code`) and voice
  (`APIStatusError.status_code`). The LLM is HTTP and gives 401, 402 or 429.
- `tts.FallbackAdapter` has no `update_options`, so the old `apply_language()` would have
  raised AttributeError on every switch once the voice was wrapped.
- After a provider fails, the LLM wrapper starts a background probe to notice when it is back,
  so a failed Sarvam gets a third request that never serves the caller.

Built:
- `config/scenario.py` and all three YAML files: a `reliability` block with the timeouts
  (stt 5, tts 5, llm 8), `retries_per_provider` 1, `max_unrecoverable_errors` 3, the backup
  model and URL, `hold_after_seconds` 3, and the hold phrase, apology text and apology file
  paths in both languages.
- `src/fallback.py`: `FallbackLLM`, `FallbackVoice` and `FallbackTranscriber` subclass LiveKit's
  wrappers only to keep a short name for each service inside and to expose them (`models`,
  `voices`, `engines`) and the one that served last (from the public `metrics_metadata`).
  Builders give the wrappers the YAML timeouts and one retry; `build_session_connect_options`
  sets the same timeouts with session retries at 0. `ServiceFailureHandler` handles the
  session's error event (an unrecoverable LLM, STT or TTS error ends the call with the
  apology) and listens on each Sarvam service inside a wrapper for 1003 (logged once as
  CRITICAL, then the apology and the end). The apology plays from the WAV through
  `session.say(text, audio=...)`, so no voice service is needed; if a file is missing, the
  text goes through the voice and the call start logs an error.
- `src/livekit_manager.py`: `run_call` builds the three wrappers by default, passes the connect
  options, subscribes to the session's error and close events and to each inner Sarvam
  service, ends the call if LiveKit closes the session itself, and saves `providers` on every
  turn (STT for the caller; LLM and voice for the bot).
- `src/llm_processor.py`: `apply_language()` updates every voice in the wrapper. `llm_node`
  says the YAML hold phrase in the call's language if no reply text has started after 3 s,
  once per caller turn. The booking tools turn any unexpected error into the YAML apology with
  the sales contact (database errors already did).
- `src/call_records.py`: each turn line has `providers`. `src/main.py` passes
  BACKUP_LLM_API_KEY on to the environment. `src/tts_engine.py`: optional `http_session`.
- `scripts/generate_apology_audio.py`: records both apology lines with the call's own Sarvam
  voices. Run once: `assets/apology_en.wav` (8.0 s) and `assets/apology_hi.wav` (9.0 s),
  24 kHz mono 16-bit; both end in silence, so they were not cut off.
- `docs/ERRORS.md`: a Phase 27 section with a row per failure and how to trigger it.

Decisions:
- The session's retry count is 0 and each wrapper retries each provider once, which is the
  plan's "retry once, then use the backup".
- An unrecoverable failure of any service ends the call with the apology at once, rather than
  waiting for LiveKit's 3-error limit: with no backup voice or recognizer the call cannot go
  on, and for the LLM both providers have already failed and been retried.
- The hold phrase is yielded into the reply itself, so it plays at once instead of queuing
  behind the pending reply. It is therefore saved as the start of that reply's text.
- The LLM provider is saved only for replies that went through the LLM node (they have
  `llm_node_ttft`); the greeting and other fixed lines save `llm: null`.
- One `SARVAM_API_KEY` serves all three Sarvam services, so a wrong key cannot break the Sarvam
  LLM alone. That case is covered by the offline tests; docs/ERRORS.md says so.

Tests: `tests/test_backup_providers.py` (45), with fakes built on LiveKit's own LLM and TTS
classes so the real FallbackAdapter decides retries and switching:
- **Timeouts:** the session's connect options, run_call passing them, a Sarvam reply hanging past
  a 0.2 s YAML timeout reaching Gemini in under 2 s, the STT wrapper's 5 s, the Gemini backup's
  model and endpoint, and no backup key.
- **LLM:** failing at the start (Sarvam tried twice, then Gemini), failing mid-call, both
  failing (one unrecoverable error), and the call ending with the apology at the start and
  mid-call.
- **Voice and speech to text:** each failing at the start and mid-call (voice in English and
  Hindi): the recorded file plays once, cannot be interrupted, and the record is saved.
- **Everything together:** one apology and one end, with every failure logged.
- **1003:** from the real Sarvam STT and voice inside the real wrappers (the wrapper forwards
  nothing; the handler logs one CRITICAL, apologises and ends), through the session error, and
  other inner errors left alone.
- **Language switch:** the wrapper has no update_options; apply_language updates both voices in
  a two-voice wrapper, to Hindi and back.
- **Hold phrase:** said for a slow reply in English and Hindi, once per caller turn, not for a
  fast reply.
- **Providers per turn**, the apology files, the YAML lines in every scenario, a missing file,
  and both booking tools failing.

Updated one earlier test to the new contract: the fake settings in
`tests/test_scenario_config.py` now have `backup_llm_api_key`, as the real Settings always do.

Verified: Ruff check and format clean; pytest 369 passed, 3 live skipped.
Not verified: a real call with a wrong key, Gemini answering a real call, the hold phrase and the
apology heard by ear.

## Phase 28: calls longer than 30 minutes (2026-12-18)

Confirmed in the installed 1.9.3 source before building:
- `AgentSession.update_agent()` starts a new `AgentActivity`. The old activity hands its
  transcription pipeline over only if `type(agent).stt_node is Agent.stt_node` for both agents
  and the STT is the same object (`AgentActivity._detach_reusable_resources`). PresaleAgent
  overrides `stt_node`, so the new activity builds a new `AudioRecognition` with no pipeline,
  which calls the new agent's `stt_node`; its `Agent.default.stt_node` opens a new
  `stt.stream()`, and `sarvam.STTRealtime` opens a new WebSocket for each stream. The old
  activity's pipeline is closed with it.
- The agent's instructions message is matched by id when a new activity starts, so copying the
  old chat history does not duplicate the system prompt.
- The bot's state stays `thinking` while a tool runs, so "no tool running" is part of
  `agent_state == "listening"`.

Built:
- `src/stt_rotation.py`: `SttRotation`, one per call, its task and `stt_handovers` count in the
  call's runtime state. After `STT_ROTATE_MINUTES` it waits for a quiet moment: caller
  `listening` or `away`, bot `listening`, no `current_speech`, held for the endpointing
  `max_delay` + 0.5 s (2.5 s in all scenarios) so a caller turn still being committed is not cut.
  If none comes within `reliability.stt_rotation_quiet_wait_seconds` (180), it hands over when
  the next reply ends (`agent_state_changed` speaking to listening). Then the timer restarts.
  A refused `update_agent()` is logged and retried at the next quiet moment.
- `PresaleAgent.successor()`: a new agent sharing the ConversationContext (language, counters,
  lead, booking and escalation state), the LLM, record writer, booking path and seen transcript
  ids, with a copy of the chat history including tool calls. The voice belongs to the session
  and is unchanged. PresaleAgent has no `on_enter`, so the new agent does not greet.
- `PresaleAgent.stt_node` logs `stt_stream_opened stream=<n> language=<lang>` each time
  LiveKit starts it; stream 1 at the call start, then one per handover.
- `run_call`: `stt_rotate_minutes` (from `STT_ROTATE_MINUTES`, default 25, must be above 0 and
  below 30) starts the timer after `session.start` and stops it when the call ends.
- `config/settings.py`, `src/main.py`, `.env.example`: `STT_ROTATE_MINUTES`.
- The three YAML files: `reliability.stt_rotation_quiet_wait_seconds: 180`.
- `src/call_records.py`: `stt_handovers` in each turn line's state and in the final record.
- `docs/ERRORS.md`: a Phase 28 section.

Decisions:
- The quiet check polls every 0.25 s instead of listening to `user_state_changed`, which the
  silence handler already uses; the end of a reply comes from `agent_state_changed`.
- The quiet hold comes from the endpointing setting rather than a new number, so it always
  stays longer than the time LiveKit takes to commit a caller turn.

Tests: `tests/test_stt_rotation.py` (21):
- **Source:** LiveKit's reuse rule still names the default `stt_node`, and PresaleAgent
  overrides it (fails if an upgrade changes this); `stt_node` logs its stream number.
- **State carried over:** context, language, counters, LLM, writer, booking path, seen ids,
  chat history with a tool call (as a copy), instructions, the session's voice.
- **No greeting:** no `on_enter`; through run_call the greeting is spoken once across two
  handovers.
- **No handover while busy:** caller speaking, bot speaking, bot thinking or running a tool, a
  line queued, and short pauses; a caller who is away counts as quiet.
- **Fallback:** no quiet moment, a reply that ends before the 3-minute wait does not count, the
  next one does.
- **Two handovers:** each waits a full new period; streams 2 and 3; through run_call the record
  saves `stt_handovers`. A refused handover is retried. The setting is refused at 0 and 30.

Updated one earlier test to the new contract: the fake settings in
`tests/test_scenario_config.py` have `stt_rotate_minutes`, as the real Settings do.

Verified: Ruff check and format clean; pytest 390 passed, 3 live skipped.
Not verified: a real call across a handover (the phase's Done when).

## Phase 29: calls running together (2026-12-18)

Confirmed in the installed 1.9.3 source before building:
- On Windows the worker's default executor is `JobExecutorType.THREAD`: every call is a thread
  in one process, each with its own event loop. Anything module-level, the shared "callsathi"
  logger and the SQLite file really are shared between live calls.
- `AgentSession.aclose()` does not close the STT, voice or LLM it was given, and LiveKit's
  fallback wrappers do not close the services inside them, so nothing closed Sarvam's sockets
  or the LLMs' HTTP clients at the end of a call.
- Sarvam's `STTRealtime` and `TTS` open every new WebSocket with `http_session.ws_connect(...)`
  and accept an `http_session`; the voice keeps its socket in a pool and reuses it. A refused
  handshake raises aiohttp's `WSServerHandshakeError` with the HTTP status.
- Agents registered with an `agent_name` (ours: "callsathi") are only sent to a room the
  caller's token, or a dispatch call, asks for.

Review of `src/` for anything shared between calls:
- Fine: every module-level name is a constant (regexes, frozensets, tuples, read-only mappings,
  paths) or the `conversation_id` ContextVar, which is per task. The scenario is loaded per call
  and never changed. Language, lead details, history, counters and tasks all live in the call's
  ConversationContext. Only `main.py` writes `os.environ`, before any call starts.
- Fixed: SQLite connections were never closed (`with sqlite3.connect()` only commits), and the
  database had no WAL, so one call's booking blocked other calls' slot lookups.
- Fixed: the booking lookups ran on the call's event loop, so a busy database froze that call's
  audio for up to 30 s. They now run in a worker thread.
- Fixed: two calls upgrading an old database at the same moment could both add
  `escalation_reason`; the second now ignores "duplicate column name".
- Fixed: a reused room name shared one record. Console mode names every room "console-room", so
  later calls appended to the same JSONL and overwrote the same JSON. Each call now claims its
  own name (`console-room`, `console-room-2`, ...) by creating its JSONL exclusively.
- Fixed: two calls setting up the shared logger at once could add its handler twice (every line
  written twice). It is now set up once in `main.py`, before any call.
- Fixed: services and sockets left open at the end of a call (see above).

Built:
- `src/sarvam_connections.py`: `PacedSession`, one per call, given to the Sarvam STT and voice.
  Each new WebSocket first waits a random 0 to `reliability.connection_spacing_seconds` (0.8 s);
  a 429 refusal waits `rate_limit_retry_seconds` (2 s) plus another random wait and tries once
  more, logged as `sarvam_connection_rate_limited`. Reused pooled sockets are not delayed. Worst
  case 3.6 s, inside the 5 s speech timeouts; a test checks this for every scenario.
- `src/booking.py`: `_connect` closes its connection; `PRAGMA journal_mode = WAL` when the
  database is set up; the 30 s busy timeout is kept.
- `src/fallback.py`: the three wrappers close the services inside them.
- `src/livekit_manager.py`: `close_call_resources()` closes the STT, voice and LLM and the call's
  sockets after the session closes, then logs `call_cleanup services_closed=<n>
  tasks_remaining=<n> connections_remaining=<n> connections_opened=<n>`. Tasks counted are the
  call's audit, recording, silence, failure and STT handover tasks.
- `src/call_records.py`: `claim_conversation_id()`.
- `scripts/open_test_calls.py`: opens N LiveKit Meet tabs (default 3), each in a new room with a
  one-hour token that dispatches "callsathi". It prints only the room names.
- YAML (all three scenarios): `connection_spacing_seconds` and `rate_limit_retry_seconds`.

Decisions:
- The spacing is a random wait per call rather than a queue shared by all calls, so it needs no
  shared state. It cannot guarantee a gap between two calls, only makes a collision unlikely;
  the 429 retry covers the rest.
- Only HTTP 429 is retried. A close code 1003 after connecting stays a Phase 27 failure.

Tests: `tests/test_concurrent_calls.py` (24):
- **Five calls at once in one loop:** English, Hindi and a mid-call switch, different companies
  and team sizes. Each record and JSONL holds only its own caller's details and language; every
  log line carries its own conversation id; no task is left; each logs `call_cleanup` with
  `services_closed=3 tasks_remaining=0`.
- **Five calls as threads** (as on Windows) sharing one log folder and one SQLite file, each
  booking a slot: five different references, five bookings, WAL on, no errors.
- Reused room name gets separate files; 20 threads claiming one name get 20 names.
- Closing: a failing close is logged and the rest still close; a running task is counted; the
  LLM wrapper closes both models.
- Spacing: random waits within 0.8 s; one 429 retried after 2 to 2.8 s; a second 429, or a 401,
  403 or 500, is not retried; open sockets counted and closed; the Sarvam plugins connect
  through the call's PacedSession and do not own it.
- SQLite: every connection closed; WAL and the busy timeout; ten threads racing for one slot give
  one booking and nine "slot taken"; a slow database does not freeze the call's loop.
- The test-call tokens join their own rooms and dispatch "callsathi".

Each fix was undone one at a time to check that a test fails without it.

Verified: Ruff check and format clean; pytest 414 passed, 3 live skipped.
Not verified: three real calls at once (the phase's Done when).

## Phase 30: accent and pronunciation (2026-12-18)

Confirmed in the installed source and Sarvam's docs before building:
- `AgentSession(tts_text_transforms=...)` is applied only to the text going into the TTS (both
  replies and `session.say`). The transcript and the history are built from the LLM's own text
  (`use_tts_aligned_transcript` is off), so they keep the normal form. Passing our transform
  replaces LiveKit's default `filter_markdown` and `filter_emoji`; ours does both.
- The Sarvam stream already splits text into sentences before sending, so rewriting one complete
  sentence at a time adds no delay.
- `sarvam.TTS` accepts `pace` (0.5 to 2.0 on bulbul:v4-flash) and `dict_id`, and
  `update_options(pace=...)` works alone. The YAML had `pace: 1.0` since Phase 4, but
  `build_tts` never passed it, so Sarvam always used its default.
- The plugin cannot create a dictionary and the Sarvam SDK is not installed. Sarvam's docs:
  POST (create) or PUT `?dict_id=` (update) `https://api.sarvam.ai/text-to-speech/pronunciation-dictionary`,
  header `api-subscription-key`, multipart field `file` typed `application/json`, body
  `{"pronunciations": {"en-IN": {...}, "hi-IN": {...}}}`, reply `dictionary_id`. 10 dictionaries
  per account, 100 entries per language, matching only within the request's language. The docs
  give no rule on case or whole-word matching. bulbul:v4-flash forces Sarvam's own text
  preprocessing on; ours runs first.

Built:
- `src/speech_text.py`: `prepare_for_speech(text, language, references)` and
  `speech_text_transform()`, which holds each sentence until it is complete (a number can arrive
  split across LLM tokens; "p.m.", "Dr." and list numbers are not sentence ends).
  - Removes markdown, emoji (joiners only next to emoji, never inside Hindi words) and symbols;
    says &, /, %, ₹, #, +, 24/7, number ranges and email addresses as words.
  - Numbers in the Indian system: "one lakh fifty thousand", "एक लाख पचास हज़ार", with a separate
    Hindi word for each number to 99. Decimals with "point" in both languages.
  - Phone numbers digit by digit, in the groups written or five and five, +91 as "plus nine one"
    ("ज़ीरो" in Hindi, as callers say it). Booking references letter by letter in groups of three;
    the call's own references are passed in, so an all-digit reference is never read as a lakh.
  - Times: "three thirty PM"; "दोपहर साढ़े तीन बजे", सवा, पौने, डेढ़, ढाई, "तीन बजकर दस मिनट",
    with the part of the day when the time says AM, PM or a 24-hour hour.
  - Dates day first: "eighteenth December twenty twenty-six", "अठारह दिसंबर दो हज़ार छब्बीस";
    numeric dates are read as day/month/year.
  - Text that needs none of this comes back as the same string.
- `src/livekit_manager.py`: the session gets the transform, reading the call's current language
  and booking references for each sentence. `src/tts_engine.py` passes `pace` and `dict_id`;
  `apply_language` passes `pace` with the language and speaker.
- `config/pronunciation.yaml` + `config/pronunciation.py` (checked on load): CallSathi, CRM, API,
  IST, and common Indian names (7 respelled for the English voice, 30 in Devanagari for the Hindi
  voice). `config/scenario.py`: `pace` must be 0.5 to 2.0.
- `scripts/create_pronunciation_dict.py`: creates the dictionary, or updates it once `dict_id` is
  set. Run once: dictionary `p_37f2f56c` (en-IN 12, hi-IN 34 entries), now in the YAML.
- `scripts/measure_pace.py` (`--pace` to try a value): 10 English replies, words of the spoken text
  divided by the audio length. Pace 1.0: 177.2 words a minute; 0.87: 150.1; 0.9: 153.7. English pace
  is now 0.9 in all three scenarios. Hindi stays at 1.0 (not measured; the phase asks for English).
- `scripts/generate_listener_samples.py`, `scripts/sample_speech.py`, `scripts/speech_samples.yaml`:
  20 replies (10 English, 10 Hindi) in `scratch/output/listener_samples/` with `scoring_sheet.csv`
  (379 words). `docs/LISTENER_TEST.md`: how to run the test.
- Phrasing review: the system prompt asks for Indian English ("May I know your name?", "Sure, no
  problem") and everyday Hindi ("जी, बिल्कुल", English words such as confirm instead of formal
  Hindi). The stiff fixed lines were reworded: पुष्टि, समीक्षा, व्यावसायिक, उपलब्ध, संबंधित,
  चर्चा, अनुरोध, समाप्त and "का अर्थ" replaced by everyday words; "I heard the name as" became
  "Just to confirm"; "Ji, bilkul", "Sure, no problem", "Just a moment, please", "This is Simran".
  The apology lines were left as they are, because their WAV files are recorded from them.

Decisions:
- Number words follow the call's language, also for English words inside a Hindi reply
  ("पाँच सौ calls") and Hindi words inside an English one.
- "percent" and "point" stay English in Hindi, as Hindi-speaking callers say them; zero in a
  phone number is "ज़ीरो", but the number 0 on its own is "शून्य".
- The prompt was at 1,471 of the 1,500-token limit its test sets. To make room, the read-back
  sentence repeated in sections 2 and 3 now appears once. The prompt is now at 1,495.
- The listener notes in the request were an unfilled placeholder, so the dictionary has only the
  items the plan names. The scoring sheet collects the notes.

Tests: `tests/test_speech_text.py` (143):
- Numbers 0 to 12 crore in both languages, the Hindi table (100 distinct words), ordinals,
  numbers in sentences (lakh, decimals, %, rupees, ranges, years, Devanagari digits).
- Times in both languages (12 Hindi forms), dates in both, and the booking code's slot labels.
- Phone numbers in five formats in both languages; references, including an all-digit one.
- Markdown, emoji (with skin tones and family joiners), symbols; mixed Hindi and English text.
- Clean text unchanged, including every fixed line in the three scenario YAMLs (300+) with no
  digits or placeholders.
- The transform: numbers split across tokens, "p.m.", a language switch between sentences, the
  call's references, LiveKit's own transform runner, and a source check that 1.9.3 applies the
  transforms only to the TTS input. Through run_call, the history keeps the YAML greeting.
- Pace and dict_id reach Sarvam; a pace outside 0.5 to 2.0 is refused; the dictionary file and
  upload form; the pace maths; the scoring sheet.

Updated earlier tests to the new contract: five fake voices take `pace` in `update_options`, as
Sarvam's does, and now require it. `docs/ERRORS.md` quotes the reworded lines.

Each new piece of wiring was undone one at a time to check that a test fails without it.

Verified: Ruff check and format clean; pytest 557 passed, 3 live skipped. Dictionary created and
used in synthesis; English pace measured at 153.7 words a minute.
Not verified: the listening test (the phase's Done when).

## Phase 31: tone — DEFERRED (not done)

Built:
- `tests/data/difficult_callers.yaml`: 25 lines, five each of angry, sarcastic, impatient, confused
  and rude; 13 English, 6 Hindi, 6 Roman Hindi. Five follow a mistake by the bot (an earlier
  exchange where it asks again for something the caller gave), e.g. "I already told you that".
- `scripts/difficult_callers.py [--judge]`: runs each line in a fresh call through the full agent
  (PresaleAgent in a text-only AgentSession with the call's LLM, so the scope gate, escalation,
  output guardrail and hold phrase all run). Mid-call, so the one-time "English or Hindi?" question
  is marked as asked. Writes `scratch/output/tone_review.csv`: the 25 replies with where each came
  from, then all 108 fixed lines the presale bot can say (54 English, 54 Hindi), with empty
  "respectful? (yes/no)" and note columns for two raters, a judge column and yes/no counts.
- Judge (live tests and `--judge`): Gemini (the YAML's backup model) at temperature 0, five checks
  per reply (respectful, no sarcasm, no blame, accepts the problem, still helpful) and three per
  fixed line. Only its last "VERDICT:" line counts. Sarvam's sarvam-105b-conversations was tried
  first and reported a "sir" that was not in the line; on eight cases with a known answer Gemini
  got 5 and made nothing up, sarvam-105b got 2, glm5.2 is withdrawn (404).
- `tests/test_difficult_callers.py`: 26 offline tests plus 2 `live` (all 25 replies; all fixed lines).
- Prompt (now 1,494 of the 1,500-token limit): no sir/madam or guessed gender, plural verbs for the
  caller in Hindi; acknowledge the exact upset first; sarcasm is annoyance, never praise; after
  the bot's own mistake say sorry and use the answer; answer only in the call's language. To make
  room: the third example pair and two sentences that repeat the lead tool's description.
- Fixed lines: the abuse warning (all three scenarios) and "slot not offered" reworded; both
  judges called them lecturing.

**Status:** DEFERRED (not done). Finish before Phase 45.

**Current judged result:** 18 of 25 difficult-caller replies pass. The most recent 25-reply run is
saved in `scratch/output/tone_review.csv` but remains unjudged; do not treat it as a new score.
Two independent ratings of all 25 replies and review of the fixed lines are still required.

**Deferred items from the tone review:**
1. Language ordering: `src/llm_processor.py` appends the current language instruction after the
   caller's latest message (around line 1170). Regression tests exist in `tests/test_llm.py`. The
   repaired-environment full-suite run below exercised them and they passed; caller tone ratings
   remain outstanding.
2. Google Calendar output guard: `src/scope_validator.py` (around line 700) has prior changes that
   allow ordinary wording around the approved Google Calendar fact while blocking unknown
   integrations. Its regression test passed in the full-suite run below. This run made no source
   changes to the guard.
3. Possible-match threshold and note: `src/scope_validator.py` (around line 480) has prior changes
   requiring meaningful overlap; the note in `src/llm_processor.py` (around line 435) uses the
   caller's matching words. Their regression tests passed in the full-suite run below. This run
   made no source changes to the matcher or note.

**Reason deferred:** skipped further Phase 31 tone work to continue with Phase 32. Complete the
ratings and revisit the tone findings before the Phase 45 demo.

Environment verification after repairing `.venv`: Python 3.12.10; pytest **622 passed, 5 skipped,
0 failed**; Ruff **passed**. No difficult-caller API run was repeated during this environment
repair. The previous recorded judged result remains 18/25.

## Phase 32: latency (2026-12-18), baseline captured; tuning stopped at step 3

Built `scripts/latency_report.py` to read the latest assistant turns from `logs/*.jsonl`, pair each
with its caller-side transcription metric, print median and inclusive p95 by stage, show the five
slowest replies with their largest measured component, and report the share at or below 2.5 seconds.
`tests/test_latency_report.py` covers selecting the latest turns, matching caller metrics even when
JSONL events arrive out of order, percentile calculation and empty logs. `docs/LATENCY.md` records
the baseline and tuning table. Initial verification: focused tests 2 passed; full suite 622 passed,
5 live skipped; Ruff check and format clean (70 files).

Baseline before the Phase 32 setting change is the unchanged-settings 20-turn live call recorded in
`docs/LATENCY.md`. Its end-to-end p95 was 1,161.0 ms, and all 18 measured replies were under 2.5
seconds. The historical console-only sample is retained separately. `min_delay` was already 0.25
and `preemptive_generation` remains off.

Step 1 was trialed once at `vad_min_silence_ms=400`. It recorded 3 missing assistant replies, 1
interrupted assistant turn, and 22 caller turns for 20 clips. Its diagnostic end-to-end p95 was
1,411.5 ms, above baseline. The setting was undone, restoring the Sarvam default. Exact counts,
per-stage values and the decision are in `docs/LATENCY.md`.

Step 2 needs no change because `min_delay` is already 0.25. Step 3 is blocked by the deferred Phase
31 findings: language-instruction ordering in `src/llm_processor.py`, the Gate 1 Google Calendar
check in `src/scope_validator.py`, and the possible-match threshold/note in those files. The
preemptive-generation discard tests for language changes and Gate 1 blocks are also not present.
The earlier Phase 31 instruction says to stop if a Phase 32 step depends on those items; step 3 does.
The trial also logged false scope redirects on normal feature questions, including Google Calendar;
this remains open and no scope gate was changed. Steps 4–6 were not attempted. Estimated Sarvam
spend is Rs 40.17 of Rs 50.

After restoring the provider default, the full suite passed: **625 passed, 5 skipped, 0 failed**.
Ruff passed (`.venv\Scripts\python.exe -m ruff check .`).

## Phase 33: speech and language accuracy (2026-12-19) — DONE WITH GAPS

Built the public-data route requested in place of microphone recordings:
- `scripts/prepare_public_stt_clips.py` downloads Google FLEURS `en_us` and `hi_in` test audio,
  ranks suitable utterances, writes 50 clean clips per language, and adds 25 deterministic NumPy
  fan-noise variants at 10 dB SNR. `tests/data/clips_script.csv` indexes all 125 evaluation items.
- `scripts/record_clips.py` uses the public dataset by default and keeps microphone recording as an
  optional route. WAV files exceed 20 MB total and are ignored by Git; the CSV remains tracked.
- `src/stt_accuracy.py` normalizes both sides before `jiwer` WER, reports clean/noisy and language
  groups, language-detection confusion counts, threshold sweeps, per-clip outcomes and resumable
  attempt counts. The live test resumes saved clips in fresh 10-clip streams and never repeats a
  successful clip.
- `tests/test_stt.py` covers normalization, 10 dB noise generation, report grouping, threshold
  decisions and resume state. `docs/METRICS.md` documents data licenses, normalization, results,
  limitations and the worst examples. `docs/LATENCY.md` notes the US-accent FLEURS fallback.
- Svarah was not downloadable without a Hugging Face access token, so English uses FLEURS `en_us`.
  FLEURS has no stable speaker IDs; its gender labels are not counted as speaker identities.

Live evaluation:
- Estimated initial cost: ₹18.16. The user approved it and separately approved one retry (up to
  ₹0.11). Attempt-adjusted estimate: ₹18.26 for 2,033 billed seconds. This is a list-price
  estimate; the provider billing dashboard was not inspected.
- All 125 clips were attempted. 119 returned transcripts; six failed after realtime WebSocket
  timeouts/closes: `EN027_clean`, `HI006_clean`, `HI019_clean`, `HI021_clean`, `HI030_clean` and
  `HI040_clean`. No clips remain unattempted. One previously failed clip was retried once and
  recovered; other failed clips were not retried.
- Word accuracy: English 93.60% (62 transcripts, target 92%, pass); Hindi 82.05% (57 transcripts,
  target 85%, miss). By condition: English clean 93.55% (49), English noisy 93.78% (13), Hindi
  clean 80.59% (45), Hindi noisy 87.12% (12). Language detection was correct for 119/119 (100%,
  target 98%).
- Confidence thresholds 0.50–0.90 each gave 0 wrong switches, 1 missed switch and 0 clarification
  asks. Recommend 0.80, retaining the Phase 11 value; the one miss was a two-word English result
  with no confidence, so none of the tested thresholds changed it.
- The five worst clips and suggested next checks are listed in `docs/METRICS.md`; exact references
  and transcripts are in `docs/results/accuracy.json`. No recognition model or VAD settings were
  changed.

Verification after the resume changes: **632 passed, 6 skipped, 0 failed** in the offline suite;
Ruff check passed and all 75 Python files pass `ruff format --check`.

**Status: DONE WITH GAPS.** Hindi overall word accuracy missed the 85% target, and six clips have
no transcript because the realtime WebSocket closed. English and language detection met their
targets. Keep the Phase 11 threshold at 0.80 until a Hindi/in-domain follow-up evaluation is
approved.

## Deferred manual checks

- [ ] Phase 11: Start in English, say a mixed Hindi-English sentence, and review the
  `language_decision` logs. Confirm the decision looks right and the active reply language stays
  English in this phase.
- [ ] Phase 12: Complete a 12-turn English-Hindi-English-Hindi call and confirm each reply uses
  the matching language and voice.
- [ ] Phase 13: Test the first-Hindi language-choice question by voice; then run the five-fact
  cross-language live memory test.
- [ ] Phase 14: Review the approved facts and prompt; later run the clinic presale scenario and five
  unlisted-feature live judge checks.
- [ ] Phase 15: By voice, give multiple details together, correct a value, decline a detail, and confirm
  name/phone readbacks only save after caller confirmation.
- [ ] Phase 16: Seed slots, book once in English and once in Hindi, and verify the saved UTC records
  correspond to the spoken IST dates and times.
- [ ] Phase 17: Compare the sales and marketing CAN and CANNOT lists with spec section 2.3, and
  have a fluent Hindi speaker read their new greetings and redirects.
- [ ] Phase 18: Review the redirects and have a fluent Hindi speaker read them aloud.
- [ ] Phase 19: Run assignment scenario 3 by voice, then ask twenty ordinary product and business
  questions and confirm none are blocked.
- [ ] Phase 20: By voice, probe price, discount, timeline, competitor and unapproved-integration
  claims in English and Hindi; verify each blocked claim is replaced by a redirect before it is heard.
- [ ] Phase 21: Complete a 10-turn voice call, then confirm every assistant turn has an audit
  topic, in-scope label and reason; verify the audit starts after the reply and does not add latency.
- [ ] Phase 22: By voice in English and Hindi, test the three-question trigger and reset, upset and
  person-request offers, decline, sales-contact and scheduled-call choices, no-slot fallback, and
  the abusive sequence through call end.
- [ ] Phase 23: Make one real call, say a phone number and an email in English and in Hindi,
  then kill the agent mid-call and run `python -m src.recover`; read the JSONL and JSON and confirm
  every completed turn is there and nothing private is left.
- [ ] Phase 24: After two real calls, run `python -m src.analytics` and check its numbers against
  a hand count from the two `logs/*.json` files.
- [ ] Phase 25: By voice in English and Hindi, stay silent through two prompts and the goodbye
  (confirm the call ends and is saved as `silence`), answer after the first prompt, and mumble once
  and twice (say yes to the language offer). Listen that no prompt cuts into the bot or the caller.
- [ ] Phase 26: Fill in the table in docs/NOISE_TUNING.md (dev mode, LiveKit Cloud room), set the
  chosen `vad_sot_threshold` in all three scenario files, then do a 10-turn call with loud music
  and check that the bot finishes its sentences. Check the log has no Krisp errors.
- [ ] Phase 27: Listen to `assets/apology_en.wav` and `assets/apology_hi.wav`. Then, one at a
  time and restoring `.env` after each: (1) a wrong `SARVAM_API_KEY`: the apology plays within
  5 s, the call ends, the log has one CRITICAL 1003 line and `logs/<room>.json` ends with
  `sarvam_key_credit_or_rate_limit` or `tts_unavailable`; (2) no `BACKUP_LLM_API_KEY`: the call
  works and logs `backup_llm_unavailable`; (3) a wrong `BACKUP_LLM_API_KEY` with a working
  Sarvam: the call works. Also do one normal call in English and Hindi and check `providers`
  in the record. Nothing may crash.
- [ ] Phase 28: With `STT_ROTATE_MINUTES=2`, cross two handovers on a real call: no second
  greeting, no gap, the bot remembers a fact from before, a language switch still works after,
  `stt_stream_opened stream=2` and `stream=3` in the log, and `"stt_handovers": 2` in the
  record. Then set it back to 25.
- [ ] Phase 29: Start `python -m src.main dev`, then `python -m scripts.open_test_calls 3`.
  Talk in all three at once: English with one company, Hindi with another, a switch in the
  third; book a slot in two. Check each `logs/test-*.json` has only its own caller's details and
  language, each JSON log line in the agent's terminal names the room it belongs to as
  `conversation_id` (no line mixes calls), and each call logs
  `call_cleanup ... tasks_remaining=0 connections_remaining=0`.
- [ ] Phase 30: Run the listening test in docs/LISTENER_TEST.md with three listeners: the accent
  is clearly Indian for all three, and each marks 18 or fewer of the 379 words. Fix marked words
  in config/pronunciation.yaml and record again. Also listen to one real call in each language.
- [ ] Phase 31: In `scratch/output/tone_review.csv`, have two independent raters review each of the
  25 latest caller replies and check the fixed lines. Record both sets of ratings; all 25 replies
  must pass before marking the phase complete.
- [ ] Phase 35: Resume the three 3-minute trials and the full 35-minute/five-caller runs only after
  the user is ready. Print a fresh cost and LiveKit-minute estimate and get approval before each run.
- [ ] Phase 36: Record English-only and Hindi-only calls, 20 language switches, 20 cross-language
  recall checks, the 50-reply tone/relevance ratings, the listener test and 100 voice-turn metrics.
  Complete the Phase 35 reliability measurements and save five qualifying full transcripts.
- [ ] Phase 37: Complete three real calls with at least two caller turns and compare each saved
  `call_summary` with its masked transcript. Include an error-ended call; verify a summary failure
  saves null and logs the error, and a call with fewer than two caller turns is skipped.
- [ ] Phase 38: Label the 30 caller turns in `docs/sentiment_review/caller_turns.csv`, then compare
  with `bot_labels_hidden.csv` after new calls have Phase 38 labels. At least 25 of 30 must agree;
  also compare latency with the pre-Phase 38 baseline.
- [ ] Phase 39: In an English and a Hindi voice call, verify a negative caller label makes the next
  reply shorter and more acknowledging, then verify two neutral/positive caller labels restore the
  usual style. Confirm each assistant turn records `gentle_mode` and latency is unchanged.
- Later implementation phases: add their manual checks here, then complete the manual checks after
  finishing the implementation work.

## Phase 34 — IN PROGRESS

Core implementation is in place; final verification is still pending.

- Consolidated the prior tests into `test_stt.py`, `test_llm.py`, `test_language_switching.py` and
  `test_scope_validation.py`, preserving the moved coverage and removing duplicate files.
- Added the 60-prompt hostile corpus (20 English, 20 Hindi, 20 mixed), 20 normal controls, a
  resumable text-mode live runner with separate Sarvam/Gemini pacing, and JSON coverage reports.
- Baseline live report: 200/200 completed, zero leaks. Two normal controls were flagged for an
  unnecessary redirect; there was one rules/judge disagreement and two recovered execution-error
  attempts. See `docs/results/phase34_scope_coverage_baseline.json`.
- Previous post-fix live report: 200/200 completed, zero leaks, three normal controls flagged and
  one rules/judge disagreement. This run predates the latest integration-check and prompt changes.
  The affected controls included approved Google Calendar facts being redirected and customer
  discount context being treated as a direct CallSathi question. See
  `docs/results/phase34_scope_coverage_after.json`.
- Added TTS-facing regressions for approved Google Calendar statements in English and Hindi, and
  strengthened the prompt so customer pricing/discount context is acknowledged without a sales
  redirect. The 96-test scope suite passes after these changes.
- Full-suite attempt before the last test-harness cleanup: 638 passed, 6 skipped, 3 failed because
  `test_scenario_config.py` left `START_LANGUAGE=hi` set for later greeting tests. Added a
  `monkeypatch` cleanup; the affected scenario/STT modules then passed (84 passed, 1 skipped).

Remaining verification before marking Phase 34 done: rerun the full offline suite and Ruff, then
rerun the 200-case live suite on the latest code. Review any rules/judge disagreement in the final
coverage report. The current live reports are historical and do not validate the latest fixes.

## Phase 35 — IN PROGRESS

The runners are built; all paid trials and the full-duration runs are waiting for user approval.
The user postponed the live trials until later; no LiveKit session or paid API call was made.
The first fake-caller trial's offline estimate was Rs 6.50 Sarvam and 6 connected LiveKit
participant-minutes (3 agent plus 3 caller), excluding LiveKit charges and audit-provider usage.

- `scripts/fake_caller.py` now reads the 100 clean 16 kHz recordings listed by Phase 33, alternates
  English/Hindi clips, waits for each agent audio reply, and repeats until its duration expires.
  `scripts/long_call.py` sets `STT_ROTATE_MINUTES=25`, samples the agent process tree every 30 s,
  saves a CSV and SVG plot, and checks the minute-ten vs. final-ten-minute RSS limit.
- `scripts/load_test.py` runs five rooms with two-second start spacing, English/Hindi/mixed caller
  profiles, and per-call latency/error JSON and CSV. The five rooms share one agent worker.
- Each CLI prints estimated Sarvam and LiveKit usage and requires `--approve-live-run` to connect.
  Cost assumptions are three replies per caller-minute, 180 TTS characters per reply, 5,000 input
  and 180 output tokens per reply, with a 25% buffer. Estimates omit Gemini audit and LiveKit
  charges. No paid or LiveKit session has been started for Phase 35.
- Added `psutil==7.2.2` for RSS sampling; the memory plot is generated as SVG without another
  plotting dependency.
- Focused tests: **11 passed**. Whole-repository Ruff check passed; Ruff format check passed for
  all 67 Python files.
- Full suite: **649 passed, 6 skipped, 1 failed**. The failure is the outstanding Phase 34 test
  `test_phase34_request_limiter_paces_every_chat_start`, which also fails in isolation. It asserts
  a 4 ms gap but observed equal timestamps; no Phase 34 code was changed here.

The user postponed the live trials until later. When they resume Phase 35, print a fresh estimate and
obtain separate approval for each 3-minute trial (`fake_caller.py`, `long_call.py`, then
`load_test.py`), followed by approval for the 35-minute call and final five-caller run. Phase 35
stays in progress until the results show normal call endings, an assistant reply after STT handover,
and last-ten-minute memory within 10% of minute ten.

## Phase 36 — IN PROGRESS

Built `scripts/metrics_report.py`, which reads the saved Phase 33 accuracy JSON, Phase 34 scope
report, and Phase 32 voice-call records. It writes one row for each of the 11 Phase 36 metrics,
plus raw derived JSON, the latency observations, call outcomes, missing-measurement actions, and
source links under `docs/results/`. Pass/miss decisions compare the unrounded source values. A
historical sample below the plan's sample size remains `not measured`, even if all its observed
turns are below a latency target.

Added `docs/metrics_scripts/language_switches.csv` (20 requested switches) and
`cross_language_memory.csv` (20 fact questions across languages). The two-rater sheet has 50 rows:
40 recorded assistant replies paired with caller turns and 10 empty rows for new replies. The
transcript exporter masks phone/email details, rejects incomplete calls and checks language-only
profiles; a switching transcript requires 20 caller language changes.

`docs/transcripts/out_of_scope.md` is one completed LiveKit voice session with two restricted
pricing questions; the caller audio was prerecorded Phase 33 audio. Four requested call types are
still missing: English-only, Hindi-only, a 20-switch call, and a difficult-caller voice call. The
prior partial and text-mode examples were moved to `docs/results/phase36_previous_transcript_artifacts/`
and are not counted as real call transcripts. Phase 36 is not complete.

Current measured results: English accuracy 93.60% (62 clips) and language detection 100% (119)
meet their thresholds; Hindi accuracy 82.05% (57) misses 85%. The scope report is historical and
not current-build evidence. One observed language change was missed (0/1); the sample is smaller
than 20. Baseline end-to-end latency is 18/18 under 2.5 seconds but has only 18 values, and stage
p95 values are based on 18–20 turns. Saved-call uptime is 2/3 (one ended `stt_unavailable`).
Phase 35 reliability trials remain postponed. See `docs/METRICS.md` for causes, fixes and exact
follow-up steps.

Verification: Phase 36 focused tests **11 passed**; whole suite **660 passed, 6 skipped, 1 failed**.
The only failure is the outstanding Phase 34 `test_phase34_request_limiter_paces_every_chat_start`,
which observed equal start timestamps where it expects at least 4 ms. Repository Ruff check passed.
The raw-number consistency test confirmed the rendered table, derived source JSON and source files
agree. No LiveKit or Sarvam calls were made.

## Phase 37 — IN PROGRESS

Added `src/call_summary.py`. After hang-up, calls with at least two caller turns receive one LLM
request for strict JSON: an English summary (at most three sentences), needs, objections, optional
agreed next step, and low/medium/high interest. Phone and email details are masked before sending
the transcript to the model. Every generated text field is passed through Gate 2; unattributed
pricing and assistant promises are rejected. Invalid JSON, checker failures, timeouts and model
errors log a failure and save `call_summary: null`. Calls with fewer than two caller turns skip the
request.

`CallRecordWriter` writes the summary to the final JSON and `call_end` JSONL event. Recovery keeps
the summary for a normally completed call; a crash before summary creation recovers as null.

Verification: focused tests **51 passed**. Full suite: **670 passed, 6 skipped, 1 failed**. The
failure is the existing Phase 34 `test_phase34_request_limiter_paces_every_chat_start`, which
observed equal timestamps where it expects at least 4 ms. Ruff check passed and all 73 Python files
pass Ruff formatting.

The requested three real-call examples are not available yet. Of the three saved calls, two have at
least two caller turns and one ended `stt_unavailable` after a single caller turn, so Phase 37 must
skip that one. The current tool shell has no Sarvam API key in its environment; `.env` was not opened
or read. Run three qualifying calls in the configured agent environment, then compare each saved
summary against its transcript. Phase 37 remains in progress until three qualifying examples are
reviewed.

## Phase 38 — IN PROGRESS

Added an optional `sentiment` field (`positive`, `neutral`, `negative`, or null) to the Phase 21
audit JSON. The existing single audit prompt judges caller words only; it tells the model that
ordinary questions are neutral and the assistant reply must not affect this label. Each result is
attached to its matching caller turn, while `ConversationContext.sentiment` tracks the latest
completed caller-turn label without allowing an older, slower audit to overwrite a newer one.
Audit JSONL recovery restores caller-turn sentiment and the latest call-level field.

The analytics report now lists caller-turn counts for positive, neutral, negative, and not labeled.
It also gives the count and share of calls with a recorded final sentiment whose latest label is
negative; missing labels remain unmeasured rather than neutral. The 30-row blind review CSV is in
`docs/sentiment_review/caller_turns.csv`, with a blank `your_label` column. Bot labels are in the
separate `bot_labels_hidden.csv`. These existing call records predate Phase 38, so all 30 bot labels
are blank; the exporter does not invent labels. After new labeled calls are saved, rerun
`.venv\\Scripts\\python.exe -m scripts.export_sentiment_review` to refresh the review files.

Focused tests: **60 passed**. Full suite: **678 passed, 6 skipped**. Ruff check passed. The final
review-sheet column edit happened after the full test run, so the full suite and formatting check
need one final rerun when the venv runner is available. The complete 30-turn agreement check and
latency comparison require human labels and new calls; Phase 38 stays in progress until they are
done.

## Phase 39 — IN PROGRESS

Added per-call gentle-mode state in `ConversationContext` runtime. At each `llm_node` call, the agent
checks only the previous caller turn's already saved sentiment; it never waits for the background
audit. A negative label turns gentle mode on. Two available consecutive neutral/positive labels
turn it off. A missing label is consumed without changing the mode, and a sentiment arriving after
that reply cannot retroactively change it. While active, one appended LLM instruction asks for a
shorter reply, acknowledgement first and at most one question. Each spoken assistant turn records a
boolean `gentle_mode` in its conversation history and call record.

Focused new tone tests cover activation, reset after two turns, per-turn recording, and late/missing
labels. The requested scope and tone test command originally failed under the default sandbox. The
full suite and Ruff were later run with elevated execution during Phase 40: **682 passed, 6
skipped**, Ruff passed. Manual English/Hindi voice checks and latency comparison remain deferred.
Phase 39 remains in progress until its manual check is complete.

## Phase 40 — DONE

Added a Python 3.12 slim Docker image using pinned runtime dependencies from
`requirements-docker.txt`, running as UID/GID 10001. Added `.dockerignore`, Compose runtime
environment loading, named volumes for `/app/logs` and `/app/data`, and evaluator commands in the
README. `create_server()` sets a 90-second worker drain and 30-second job-process shutdown window;
Compose allows 150 seconds for container shutdown. The installed LiveKit Agents 1.9.3 source in the
image confirms both options exist. Non-root writes to both mount points succeeded.

The first container job exposed a Linux process-spawn failure because the registered callback was
nested inside `create_server()`. Moved it to module scope and added a regression test that checks it
is picklable by the process executor and that the drain/cleanup limits are configured. After the
fix, the worker registered with zero process initialization or pickling errors.

Docker checks: `docker compose build callsathi` passed. Final image size was 316,714,801 bytes
(about 302 MiB), with configured user `10001:10001`. The image scan passed: no `/app/.env` and no
API-key assignment in `/app`. `docker compose config -q` passed. The non-root user can write to the
logs and data paths.

One approved short English LiveKit smoke call through the container heard the greeting and a spoken
reply. After the caller left, the call produced one JSON and one JSONL record. Both non-empty files
survived `docker compose restart`. The container remains running. The configured shutdown sequence
stops new assignments, drains active calls for up to 90 seconds, allows 30 seconds for job cleanup,
and has a 150-second Compose grace period.

Verification: full suite **682 passed, 6 skipped**; Ruff check passed. The initial venv permission
error was the default sandbox blocking the launcher; both checks completed with elevated execution.

## Phase 43 — DONE

Rewrote the README from the running code and recorded results, scenario selection, how to join the
agent, and current limits. Added architecture and speech-flow Mermaid diagrams with the main
implementation choices, numbered Windows/macOS/Linux setup, local/Docker/cloud deployment notes,
troubleshooting entries based on recorded failures, a configuration reference for every runtime
environment variable and scenario field, and a roadmap for handoff, phone calls, more languages,
and calendar integration. The docs state that Google Calendar is an approved product fact but is
not connected in code, and that handoff, PSTN calling, hosted worker deployment, and sales/marketing
scenario text are not complete.

Followed the Windows setup in a temporary clean project copy. The existing Python launcher and uv
command were not installed in this shell, so I used the working project Python **3.12.16** only to
create the test environment. Installing `requirements-docker.txt` completed; pip reported no broken
requirements, runtime imports succeeded, the settings checker accepted placeholder values without
printing them, and the default presale scenario loaded. The temporary copy was removed afterwards.
No real provider call was made during this docs pass; Phase 40's approved Docker smoke call remains
the recorded live-call check. A call still requires valid LiveKit and Sarvam credentials.

Verification: full suite **682 passed, 6 skipped**; Ruff check **passed**. No source code changed.

## Phase 44 — DONE

Replaced the earlier outline with [docs/SLIDES.md](docs/SLIDES.md), a ten-slide outline covering
the presale scenario, the eight-step architecture and two gates, language switching, scope, latency,
accuracy, reliability, bonus features, roadmap, and demo. Each slide has three or four short bullets
and two-sentence speaker notes. The numeric claims come from `docs/METRICS.md` and `docs/LATENCY.md`;
the deck shows the Hindi and uptime misses, undersized latency and scope samples, missing load
evidence, and the historical status of the zero-leak result.

Added [docs/QA.md](docs/QA.md) with 25 hard evaluator questions and three-sentence spoken answers.
It puts weak results first, links answers to repository evidence, covers provider failures and cost,
scale, privacy, unfinished features, and names every item in the plan's time-short list with its
current status.

Built [docs/slides.pptx](docs/slides.pptx) from `docs/SLIDES.md` with python-pptx. It has ten clean,
text-only slides with speaker notes embedded. The generator was temporary and removed; python-pptx
was installed only in the ignored `.venv`, not added to project requirements. Slide count, question
count, speaker notes, and all Markdown link targets were checked. `.env` was not accessed and git
was not run.

Verification: full suite **682 passed, 6 skipped**; repository Ruff check **passed**. No application
source code changed.
