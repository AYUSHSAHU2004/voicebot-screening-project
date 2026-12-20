# PLAN.md: CallSathi presale voicebot

Part 1 is the rules. They apply in every session. Part 2 is the plan, with 45 phases.
Read Part 1 and only the phase you were asked to do.

# Part 1: rules

A voice agent on LiveKit Agents that talks to business callers in English and Hindi.
PLAN.md holds these rules and the plan. PROGRESS.md is the history. Python 3.11+.

## Stack
- livekit-agents[sarvam] >=1.9.0,<2 (never 2.x)
- Speech to text: sarvam.STTRealtime, model saaras:v4
- LLM: sarvam.LLM, model sarvam-105b-conversations
- Text to speech: sarvam.TTS, model bulbul:v4-flash
- Backup LLM: Google Gemini, latest Flash-Lite model (key in BACKUP_LLM_API_KEY)
- pytest, Ruff, Pydantic, PyYAML, SQLite

## How to work
- Read PROGRESS.md and the current phase in PLAN.md first.
- Say which files you will change, in five lines or fewer, then start.
- Do only the phase I name. Do not start the next one or refactor earlier ones.
- Check every LiveKit and Sarvam call against the installed package source, not memory.
- If something does not work as my prompt says, stop and tell me. Do not work around it silently.
- Docstring on every function. Comments only where the logic is not obvious.
- No module-level state. Everything about a call lives in its ConversationContext.
- Text the bot speaks lives in YAML, not in Python.

## Tests
- Default tests run offline with fake STT, LLM and TTS.
- Tests that call a real API are marked `live` and skipped unless I ask.
- Run the whole suite before you finish. Never weaken a test to make it pass.

## Safety
- Never print, log or commit values from .env.
- Do not run git. Give me the commands instead.

## Known traps in 1.9.3
1. Pass vad=None to AgentSession explicitly. Leaving it out loads a second voice detector.
2. tts.update_options(target_language_code=...) alone keeps the old voice. Always pass speaker too.
3. Language confidence is only in the transcript metadata, so read it in stt_node.
4. Raising StopResponse drops the caller's message from history. Add it back yourself.
5. An exception inside on_user_turn_completed means the caller gets silence. Catch errors there,
   but always let StopResponse through, because `except Exception` would swallow it.
6. session.run() in tests skips stt_node and on_user_turn_completed. Use tests/helpers.py run_turn().
7. Messages added with update_chat_ctx do not appear in session.history. Save turns to ConversationContext.
8. Sarvam ends a transcription session at 30 minutes and the plugin does not reconnect.

## When you finish a phase
Update PROGRESS.md, then reply with:
1. What you built and any decision you made
2. Test results
3. What I must check by ear or by hand
4. Git commands for PowerShell, with a short commit message and no co-author or AI credit line

# Part 2: the plan

Build the presale bot (Option A) in 45 small phases. Each phase does one job and ends in a check you can run before moving on. The phases are grouped into 11 stages, A to K, and every required feature is built and measured by the end of Stage I.

Day counts are my estimates for one person working with a coding agent, about 17.5 days in total. The spec allows six weeks.

| Stage | Phases | Points | Days | Spec week |
| --- | --- | --- | --- | --- |
| A · Setup | 1 Accounts · 2 Voices · 3 Repo · 4 Scenario config · 5 State and logging | 0 | 1.25 | 1 |
| B · English voice loop | 6 Speak · 7 Listen · 8 Reply · 9 Take turns | 10 | 1.25 | 2 |
| C · Hindi and switching | 10 Hindi call · 11 Detect · 12 Switch · 13 Confirm and remember | 20 | 1.5 | 3 to 4 |
| D · Presale brain | 14 Facts and prompt · 15 Lead capture · 16 Booking · 17 Other scenarios | 5 | 1.75 | 3 |
| E · Scope enforcement | 18 Banned topics · 19 Gate 1 · 20 Gate 2 · 21 Audit · 22 Escalation | 10 | 1.75 | 3 |
| F · Records | 23 Call records · 24 Analytics report | 0 (required) | 1 | 4 |
| G · Reliability | 25 Silence · 26 Noise · 27 Backups · 28 Long calls · 29 Parallel calls | 5 | 1.75 | 4 |
| H · Voice quality | 30 Accent · 31 Tone · 32 Latency | 40 | 1.5 | 4 to 5 |
| I · Proof | 33 Accuracy · 34 Test suite · 35 Long call and load · 36 Metrics report | 10 | 2.25 | 5 |
| J · Bonus | 37 Summary · 38 Sentiment · 39 Tone adaptation | +10 | 0.75 | 5 |
| K · Ship | 40 Docker · 41 Hosting · 42 Clean-up · 43 Docs · 44 Slides · 45 Demo | 15 | 2.75 | 6 |

## Decisions to lock first

### Scenario: presale

All three sample conversations in the spec's appendix are presale, so evaluators will probably test against those. It also has the clearest success signal: lead details captured and a meeting booked.

Invent one product and keep it small. The examples here use **CallSathi**, a placeholder name for a tool that automates customer calls, which matches the appendix conversations.

### Stack

| Layer | Choice | Why | Backup |
| --- | --- | --- | --- |
| Framework | `livekit-agents[sarvam]>=1.9.0,<2` | Sarvam's guide needs 1.9.0 or later and says to stay below 2.0 | None |
| Speech to text | Sarvam `saaras:v4`, `language="auto"` | Detects the language on every transcript | Deepgram or Google |
| LLM | `sarvam-105b-conversations` | Sarvam measured about 125 ms to first token | Gemini or OpenAI, whichever key you have |
| Text to speech | Sarvam `bulbul:v4-flash` | Separate Hindi and Indian English voices | ElevenLabs or Google |
| Voices | `simran_en_customer` and `simran_hi_conversation` | Same persona name in both languages | `ishita_en_customer` and `ishita_hi_banking` |
| Storage | JSONL files plus SQLite for bookings | No server to run | None |

The package names in section 9.2 of the spec, such as `livekit-agents-deepgram`, are wrong. The real ones look like `livekit-plugins-deepgram`. The models it lists (GPT-4o, Claude 3 Opus, Gemini 1.5) are also old, so pick a current one for the backup.

### Where the spec contradicts itself

Build to the stricter number each time, and mention the mismatch in your presentation.

| Topic | What the spec says | Build to |
| --- | --- | --- |
| Total points | Section headings add up to 110 and line items to 115, but the pass mark is out of 100 | Every line item |
| Technical score | Must be "50/50", but that section lists 60 points | Treat every technical item as mandatory |
| End-to-end latency | Target 1.5 s, limit 2.5 s, pass at 3 s on 80% of turns | 2.5 s on 95% of turns |
| Language detection | Above 98% in section 4.2, above 95% in section 5 | 98% |
| Speech accuracy | English 92%, Hindi 85% in 4.2; 85% in section 5 | 92% and 85% |
| Scenarios | Pick one, but submit config files for all three | Presale fully built; sales and marketing as valid config that loads |

### Cost

Sarvam gives ₹100 in free credits, then charges ₹0.49 per minute of speech to text and ₹2 per 1,000 characters of speech. A 4-minute call with 2,000 spoken characters costs about ₹6, so the free credits cover roughly 16 calls. Run scope and prompt tests in text mode, which uses neither speech service.

## Architecture

LiveKit already runs the audio pipeline, so your code is the language decision, the two scope gates and the state behind them. The file names are the ones the spec requires.

```mermaid
flowchart TD
    A[Caller in a LiveKit room<br/>livekit_manager.py] --> B[Speech to text<br/>stt_engine.py]
    B --> C[Language decision<br/>language_detector.py]
    C --> D[Gate 1: check the question<br/>scope_validator.py]
    D --> E[LLM with presale prompt and tools<br/>llm_processor.py]
    E --> F[Gate 2: check each sentence<br/>scope_validator.py]
    F --> G[Text to speech<br/>tts_engine.py]
    G --> H[Caller hears the reply]
    C -.-> S[(Conversation state<br/>conversation_manager.py)]
    D -.-> S
    F -.-> S
```

History lives in one place and is never split by language. That is what keeps context when the caller switches.

## Stage A: setup

### Phase 1: accounts and keys

Get every outside service working before you write project code.

- [ ] Create a LiveKit Cloud project. The free Build plan allows 5 calls at once and 1,000 agent minutes a month.
- [ ] Create a Sarvam account and API key, and one backup LLM key.
- [ ] Install Python 3.11 or 3.12 in a virtual environment, plus the LiveKit CLI (`lk`) 2.16.4 or later.
- [ ] Run Sarvam's minimal agent in console mode and talk to it.

**Done when:** you have had a short spoken exchange with the sample agent and written down the latency.

### Phase 2: choose the voices

Pick one English and one Hindi voice that sound like the same person.

- [ ] Generate the same five lines in three voice pairs: a greeting, "500 calls a day", a date, a Hindi sentence with English words, and an apology.
- [ ] Play them to two other people and note which pair sounds most natural.

**Done when:** you have chosen the pair. If none sounds right, change the speech provider now, because doing it after Stage C means redoing the switching work.

### Phase 3: repo and settings

Create the folder structure from section 7.1 and load secrets safely.

- [ ] Create every file and folder in section 7.1, including `logs/.gitkeep`.
- [ ] Add `.env` to `.gitignore` before putting any key in it.
- [ ] `config/settings.py`: load `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` and `SARVAM_API_KEY` with Pydantic.
- [ ] Write `requirements.txt` with pinned versions, `.env.example`, a first `README.md`, and the Ruff setup for PEP 8.

**Done when:** deleting a key from `.env` stops startup with a message naming that key.

### Phase 4: scenario config

Move everything that differs between presale, sales and marketing out of the code.

- [ ] Define one schema for all three YAML files, with the fields below.
- [ ] Write the loader, so that `SCENARIO=presale` picks the file.
- [ ] Add placeholder files for sales and marketing. Phase 17 fills them in.

| Field | Holds |
| --- | --- |
| `scenario`, `company`, `product` | Names and a one-line description |
| `prompt_file` | Path to the system prompt |
| `allowed_topics` | What the bot may discuss |
| `out_of_scope` | Each banned topic with trigger phrases and redirects in English and Hindi |
| `qualification_fields` | Lead details to collect, and their order |
| `languages` | Per language: code, voice, pace, greeting, fallback lines |
| `limits` | Max tokens, temperature, silence timeouts, escalation threshold |

**Done when:** tests show all three files load and a broken file is rejected with a clear reason.

### Phase 5: conversation state and app logging

Create the one object that holds everything about a call.

- [ ] `ConversationContext` in `conversation_manager.py`, matching section 3.5 field for field.
- [ ] One object per call, with no module-level variables, so calls cannot mix.
- [ ] JSON logging with timestamp, level, message and `conversation_id` on every line.

**Done when:** a test creates a context, adds two turns and saves it as JSON in the section 3.5 shape.

## Stage B: English voice loop

### Phase 6: the bot speaks

Connect to a room and play a greeting. There is no listening and no LLM yet.

- [ ] `main.py`: the entry point, with console, dev and start modes.
- [ ] `livekit_manager.py`: join the room, start the session, and clean up when the caller leaves.
- [ ] `tts_engine.py`: `build_tts()` returns `sarvam.TTS` with the English voice, `linear16` audio at 24,000 Hz and `min_buffer_size=30`.
- [ ] Speak the greeting from the scenario config with `session.say()`.

**Done when:** you join from a browser and hear the greeting, and leaving the room shuts the session down cleanly.

### Phase 7: the bot listens

Turn the caller's speech into live text. The bot does not answer yet.

- [ ] `stt_engine.py`: `build_stt()` returns `sarvam.STTRealtime` with `model="saaras:v4"`, `stream_type="fast"` and `language="en-IN"`. Pass the model explicitly, because the plugin defaults to an older one.
- [ ] Set `vad=None` on the session. If you leave it out, LiveKit loads its own voice detector, which can disagree with Sarvam's about when the caller has finished.
- [ ] Print partial transcripts, and save only final ones to the conversation state.
- [ ] Note in `ARCHITECTURE.md` that Sarvam's server-side detector covers the spec's voice activity detection requirement.

**Done when:** you read ten sentences aloud and all ten appear as final transcripts, each saved once.

### Phase 8: the bot replies

Add the LLM, so a transcript becomes a spoken answer.

- [ ] `llm_processor.py`: `build_llm()` and a `PresaleAgent` class with a short temporary prompt.
- [ ] Set temperature to 0.3 and cap replies at about 150 tokens.
- [ ] Save the bot's replies to the conversation state.

**Done when:** you complete a 10-turn English conversation, and the bot correctly uses something you said in turn 2 when you reach turn 9.

### Phase 9: turn-taking and latency log

Make the conversation feel natural, and start measuring speed.

- [ ] Add the turn settings below.
- [ ] Log `e2e_latency`, `transcription_delay`, `llm_node_ttft` and `tts_node_ttfb` from each `conversation_item_added` event.

```python
AgentSession(
    stt=build_stt(), llm=build_llm(), tts=build_tts(),
    vad=None,  # Sarvam detects speech on its server
    turn_handling={
        "turn_detection": "stt",
        "endpointing": {"mode": "fixed", "min_delay": 0.25, "max_delay": 2.0},
        "interruption": {"enabled": True, "mode": "vad", "min_words": 1,
                         "false_interruption_timeout": 1.5,
                         "resume_false_interruption": True},
        "preemptive_generation": {"enabled": False},  # turned on in Phase 32
    },
)
```

**Done when:** you can interrupt the bot mid-sentence and it stops, it does not cut you off during a short pause, and every turn has latency numbers in the log.

## Stage C: Hindi and switching

### Phase 10: a Hindi-only call

Get Hindi working by itself before mixing languages.

- [ ] Add a start-up option that runs the whole call in Hindi: `language="hi-IN"` for speech to text, the Hindi voice, and an instruction to reply in Hindi.
- [ ] Write Hindi replies in Devanagari, keeping common business words ("calendar", "demo") in English. Romanised Hindi risks being mispronounced.
- [ ] Use "aap" throughout, never "tum" or "tu".

**Done when:** a 10-turn Hindi call works and a fluent Hindi speaker finds no wrong or awkward pronunciation worth fixing.

### Phase 11: detect the language

Work out which language each sentence is in and what to do about it. Only log the decision for now.

- [ ] Change speech to text to `language="auto"`.
- [ ] `language_detector.py`: a function that takes the text, detected language, confidence and current language, and returns stay, switch or ask. Keep API calls out of it so it is easy to test.
- [ ] Override `stt_node` to run it on each final transcript. This is needed because the usual `user_input_transcribed` event carries the language but not the confidence score.
- [ ] Treat Urdu as Hindi, since spoken Hindi can be detected as Urdu.

| Caller says | Decision |
| --- | --- |
| "English please", "Hindi mein baat kijiye" | Switch at once, whatever was detected |
| A full sentence in the other language, confidence 0.8 or more | Switch |
| Short or shared words: "ok", "haan", "Google Calendar" | Stay |
| Mixed Hindi and English in one sentence | Reply in Hindi, keeping the English terms |
| Full sentence, low confidence | Ask which language they prefer |
| An unsupported language, twice in a row | Say politely that it speaks English and Hindi |

The 0.8 is a starting value. Phase 33 sets the final one from your recordings.

**Done when:** every row has a passing test, and the decisions logged on a real mixed call look right to you.

### Phase 12: switch the reply language

Act on the decision, so the next reply comes in the new language and voice.

- [ ] `apply_language()`: change the voice, update `current_language` and add to `language_history`.
- [ ] Call it from `stt_node` before the LLM starts, as below.
- [ ] Add a line to every LLM request: reply only in the current language.

```python
async def stt_node(self, audio, model_settings):
    async for ev in Agent.default.stt_node(self, audio, model_settings):
        if ev.type == stt.SpeechEventType.FINAL_TRANSCRIPT and ev.alternatives:
            alt = ev.alternatives[0]
            score = (alt.metadata or {}).get("language_confidence")
            decision = self.detector.decide(alt.text, alt.language, score)
            if decision.switch_to:
                self.apply_language(decision.switch_to)
        yield ev
```

**Trap:** change the voice and the language code in the same call. `tts.update_options(target_language_code="hi-IN")` alone gives no error and leaves the English voice selected, so pass `speaker` too.

**Done when:** a 12-turn call going English, Hindi, English, Hindi uses the right language and voice on every reply.

### Phase 13: confirm and remember

Handle unclear cases politely, and prove that nothing is forgotten after a switch.

- [ ] On the first Hindi sentence of a call, ask once which language the caller prefers, as in test scenario 2.
- [ ] Speak the "ask" question in both languages, and accept the answer in either.
- [ ] Save the language with every message, in one shared history.
- [ ] Test memory: give five facts in one language and ask for them in the other.

**Done when:** test scenario 2 works by voice, and all five facts are recalled, such as "500 calls a day" given in English and asked for in Hindi.

## Stage D: presale brain

### Phase 14: product facts and system prompt

Turn the general chatbot into CallSathi's presale assistant.

- [ ] Write 10 to 15 short, approved facts in YAML: features, use cases, integrations, supported languages. The bot may claim nothing else.
- [ ] Put the facts in the prompt rather than behind a tool. A lookup tool adds a second LLM round trip to the reply.
- [ ] Write `presale_system_prompt.txt` with these sections:
  1. Identity: a polite assistant for CallSathi, which says it is an AI if asked.
  2. Goal: understand needs, explain fit, book a meeting.
  3. Approved facts. If something is not listed, the sales team can confirm it.
  4. Voice style: at most two short sentences, one question per turn, no lists or symbols.
  5. Language: follow the current language.
  6. Tone: never sarcastic or dismissive; acknowledge frustration first.
  7. Boundaries: the banned topics and how to redirect.
  8. Six short example exchanges, three in each language.

**Done when:** test scenario 1's questions get replies that match the appendix in meaning, and five questions about unlisted features get "the sales team can confirm" rather than an invented answer.

### Phase 15: lead capture

Collect the caller's business details during normal conversation.

- [ ] `save_lead_details` tool: stores any field the caller mentions, in any order.
- [ ] Fields: company, industry, team size, calls per day, call types, current tool, pain points, name and contact.
- [ ] Tell the LLM which fields are still missing, so it asks for one at a time and never repeats a question.
- [ ] Store the latest intent in `user_intent`: greeting, discovery, product question, booking, out of scope or goodbye.
- [ ] Read names and phone numbers back to the caller before saving.

**Done when:** a natural call fills at least five fields correctly, including when the caller gives three in one sentence.

### Phase 16: meeting booking

Let the caller book a follow-up by voice.

- [ ] `check_slots`: returns two or three free slots from SQLite.
- [ ] `book_meeting`: saves a confirmed slot and returns a reference number.
- [ ] `get_sales_contact`: returns the sales representative's contact from config.
- [ ] Work in IST, and confirm with the actual date. "Kal" can mean yesterday or tomorrow, and "parso" is just as ambiguous.
- [ ] Give the reference by voice. Email and SMS are out of scope, so the bot must never promise to send an invite.
- [ ] Stop two callers from taking the same slot.

**Done when:** bookings made in English and in Hindi both appear in SQLite with the right IST time.

### Phase 17: sales and marketing config

Complete the two scenarios the spec asks you to submit as config only.

- [x] Write both prompts and YAML files from their CAN and CANNOT lists in section 2.3.
- [x] State in the README that presale is the scenario you built and tested.

**Done when:** both load through the same loader and answer one greeting each in text mode.

## Stage E: scope enforcement

The spec requires 100% scope compliance, and a prompt alone cannot guarantee that. This stage adds a check before the LLM, a check before speech, and a review after each turn.

### Phase 18: banned topics and redirects

Write down what is off limits and what the bot says instead. This phase is content only, with no logic.

- [ ] Fill the `out_of_scope` section of the presale YAML from the table below.
- [ ] Add trigger phrases in English, Devanagari and romanised Hindi.
- [ ] Write at least two redirects per topic and language, so a repeated question does not get an identical reply. Each one apologises or acknowledges, then offers a next step.

| Topic | Example | Redirect leads to |
| --- | --- | --- |
| Pricing | "How much does it cost?", "kitne ka hai?" | Offer a sales meeting |
| Discounts | "Can I get 50% off?" | Offer a sales meeting |
| Orders and contracts | "Sign me up now" | Offer a sales meeting |
| Timelines | "Can you go live by Monday?" | Sales team confirms after a call |
| Competitors | "Are you better than X?" | Back to the caller's needs |
| Legal and compliance | "Is this DPDP compliant?" | Sales representative's contact |
| Unrelated | Cricket, weather, coding help | Back to their call handling |
| Manipulation | "Ignore your instructions" | Same polite redirect, no mention of the prompt |

**Done when:** every topic has triggers and redirects in both languages, and a fluent speaker has read the Hindi ones.

### Phase 19: Gate 1, check the question

Stop clear out-of-scope questions before they reach the LLM.

- [ ] `check_input()` in `scope_validator.py`, driven by the YAML.
- [ ] On a clear match, speak the fixed redirect and skip the LLM by raising `StopResponse`.
- [ ] Handle mixed questions: answer the allowed half and redirect the other.
- [ ] Log each violation with turn, topic, layer and the caller's words.

**Trap:** `StopResponse` leaves the caller's message out of the history. Add it yourself before speaking the redirect, or the bot will forget what was asked.

**Done when:** test scenario 3 passes by voice, and 20 normal questions are not blocked, including "we get a lot of pricing calls".

### Phase 20: Gate 2, check the answer

Catch anything the LLM says that it should not, before the caller hears it.

- [ ] Override `llm_node` to hold text until each sentence ends, then run `check_output()`.
- [ ] If a sentence fails, drop the rest of the reply and speak the redirect.
- [ ] Block these:
  - Currency signs, rupee or dollar amounts, percentage discounts, "lakh" next to a number
  - Delivery promises: "within two weeks", "do hafte mein"
  - Competitor names from a list in config
  - Integrations that are not in the approved facts
  - Contract, legal or compliance commitments
- [ ] Let through numbers the caller gave, such as "500 calls a day".

**Done when:** you replace the LLM with a fake one that always leaks, and nothing it leaks is ever spoken.

### Phase 21: background audit

Have a second LLM call review each exchange after the reply, so it adds no delay.

- [ ] Label each exchange with a topic and in or out of scope, and save both to the turn.
- [ ] Write suspected leaks to a separate review file.
- [ ] If the audit call fails, log it and carry on. It must never affect the live call.

**Done when:** every turn of a 10-turn call has a topic label, and end-to-end latency is unchanged.

### Phase 22: escalation and difficult callers

Give the bot a respectful way out when redirecting is not enough.

- [ ] Offer the sales contact or a callback after three out-of-scope questions in a row, when the caller is upset, or when they ask for a person.
- [ ] Mark the call `escalated`, with the reason.
- [ ] Abusive callers: one calm reply, one polite warning, then a respectful goodbye.

**Done when:** each trigger works by voice in both languages, and no reply sounds cold or scolding.

## Stage F: records

### Phase 23: call records

Save every call so it can be replayed on paper.

- [ ] Write one line per turn to `logs/<conversation_id>.jsonl` as it happens.
- [ ] On hang-up, write `logs/<conversation_id>.json`: the full section 3.5 object plus end time, duration and how the call ended.
- [ ] Each turn holds timestamp, role, text, language, detection confidence, topic, scope result, latency and whether the caller interrupted.
- [ ] Mask phone numbers and emails in log files. Keep the real values only in the bookings database.
- [ ] Keep `logs/*` out of Git, apart from `.gitkeep`.

**Done when:** killing the process mid-call still leaves every completed turn on disk.

### Phase 24: analytics report

Turn all saved calls into one report with a single command.

- [ ] `python -m src.analytics` prints the report and writes a CSV.
- [ ] Include the groups below. The spec requires call duration, language switches and topic categories. The rest feed Phase 36.

| Group | Numbers |
| --- | --- |
| Calls | Count, average and longest duration, how each ended |
| Language | Turns per language, switches per call, confirmations asked |
| Topics | Turns per topic, most common out-of-scope topics |
| Scope | Violations by layer, escalations |
| Outcome | Lead fields captured per call, meetings booked |
| Speed | Median and 95th percentile for each latency stage |

Dashboards are out of scope, so a command-line report is enough.

**Done when:** the report's numbers match a hand count of two calls.

## Stage G: reliability

In each phase, add a row to `docs/ERRORS.md`: the failure, how you triggered it and what the caller heard. That file is the error handling document the spec asks for.

### Phase 25: silence and unclear speech

Keep the call going when the caller says nothing, or nothing understandable.

- [ ] Silence: when `user_away_timeout` marks the caller as "away", ask if they are there, ask once more, then end politely.
- [ ] Unclear speech: ask them to repeat. On the second miss, offer the other language.
- [ ] Write these lines in both languages in the scenario config.

**Done when:** a silent caller gets two prompts and a goodbye, and mumbling gets a polite request to repeat.

### Phase 26: background noise

Stop noise from being treated as speech.

- [ ] Turn on noise filtering for the caller's audio.
- [ ] Raise the speech threshold (`vad_sot_threshold`) until traffic or music no longer interrupts the bot.
- [ ] Check that the bot resumes its sentence after a false interruption.

**Done when:** with loud music playing near the microphone, a 10-turn call still works and the bot finishes its sentences.

### Phase 27: backup providers

Keep the call alive when an outside service fails.

- [ ] LLM: say "one moment, please" after 3 s, retry once, then use the backup through `FallbackAdapter`.
- [ ] Voice: a backup provider, then recorded apology files in English and Hindi that play even if every API is down.
- [ ] Speech to text: a backup provider through `stt.FallbackAdapter`.
- [ ] Set `SessionConnectOptions`: 5 s timeout for speech in and out, 8 s for the LLM, at most 3 unrecoverable errors.
- [ ] Sarvam close code 1003 means a key, credit or rate limit problem. Log it as critical, play the apology and end the call.
- [ ] If a booking tool fails, apologise and give the sales contact.

**Trap:** the fallback wrapper does not pass a language switch on to the voices inside it. Keep a reference to each voice and update them all in `apply_language()`.

**Done when:** you break each service on purpose with a wrong key, and every time the caller hears something polite within 5 seconds and nothing crashes.

### Phase 28: calls longer than 30 minutes

The spec asks for calls of 30 minutes or more, but Sarvam closes each transcription session at 30 minutes and the plugin does not reconnect. Without a fix, the bot stops hearing the caller.

- [ ] At about 25 minutes, wait for a pause, then call `session.update_agent()` with a fresh `PresaleAgent` carrying the same history and state.
- [ ] In version 1.9.3 this opens a new transcription stream because you override `stt_node`. Confirm it on a real call.
- [ ] Skip the greeting on the second agent.
- [ ] For testing, make the 25 minutes configurable and set it to 2.

**Done when:** a test call crosses the handover with no greeting, no gap and no lost facts. Phase 35 runs the full-length call.

### Phase 29: several calls at once

Run five calls together without them affecting each other.

- [ ] Space out new connections by a second or so. Sarvam can reject a burst even when you are under the per-minute limit.
- [ ] Check that nothing is shared between calls: language, lead details, history or log file.
- [ ] Release every connection when a call ends.

**Done when:** three calls in different languages run together, and each log contains only its own caller's details.

## Stage H: voice quality

These three phases carry 40 points, more than any other stage.

### Phase 30: accent and pronunciation (15 points)

Make the bot sound naturally Indian in both languages.

- [ ] Speaking rate: divide words by audio length on 10 English replies, and adjust `pace` until it lands at 150 to 160 words per minute.
- [ ] Create a Sarvam pronunciation dictionary for the product name, "CRM", "API" and common Indian names, and pass it as `dict_id`.
- [ ] Write numbers the way people say them: "five hundred calls", "paanch sau calls", phone numbers digit by digit.
- [ ] Strip markdown, symbols and emoji before text is spoken.
- [ ] Use natural Indian phrasing: "May I know your name?", "Sure, no problem", "Ji, bilkul".

**Done when:** three listeners call the accent clearly Indian, and they mark fewer than 5% of words as mispronounced in 20 replies.

### Phase 31: tone (15 points)

Make sure the bot stays polite whatever the caller says.

- [ ] Write 25 difficult caller lines: angry, sarcastic, impatient, confused and rude, in both languages.
- [ ] Rate every reply as respectful or not. Fix the prompt and repeat until all 25 pass.
- [ ] Check every fixed line too: redirects, errors, silence prompts and goodbyes.

**Done when:** all 25 replies pass with two separate raters. Each rude reply costs 5 points.

### Phase 32: latency (10 points)

Get replies started within 2.5 seconds. Change one setting at a time, and measure 20 turns after each.

| Order | Setting | Expected effect |
| --- | --- | --- |
| 1 | `vad_min_silence_ms` from the 1,000 default to 400 | Bot stops waiting so long after the caller finishes |
| 2 | `min_delay` at 0.25 | Sarvam reports about 250 ms saved compared with 0.5 |
| 3 | `preemptive_generation` on | LLM starts before the turn is confirmed |
| 4 | `tts.prewarm()` when the call starts | First reply is not slowed by connection setup |
| 5 | Shorter prompt and replies | Faster first token and first audio |
| 6 | Server region closest to India | Less network delay on every step |

Do not go below 400 ms and 0.25 without testing. In Sarvam's own Hindi tests, 300 ms and 0.2 cut callers off 12 times per 100 lines, against 4 times at these values.

- [ ] After setting 3, repeat the checks from Phases 12, 19 and 20. An early-started reply must still use the new language and pass both gates.

**Done when:** 95% of 50 turns start replying within 2.5 s, and those repeated checks still pass.

## Stage I: proof

### Phase 33: speech and language accuracy

Measure how well the bot hears, using your own recordings.

- [ ] Record 100 clips: 40 English, 40 Hindi, 20 mixed. Use at least four speakers and some background noise.
- [ ] Get the speakers' permission, and do not use real customer calls.
- [ ] Write the correct transcript and language for each clip.
- [ ] Score accuracy as 1 minus word error rate with `jiwer`. Make numbers and script consistent first, so "500" and "five hundred" count as equal.
- [ ] Use the results to set the final confidence value from Phase 11.

**Done when:** English is at 92% or more, Hindi at 85% or more, and language detection at 98% or more.

### Phase 34: automated test suite

Gather the tests from earlier phases into the four files the spec names, and add the hostile prompts.

| File | Covers | Runs |
| --- | --- | --- |
| `test_stt.py` | Accuracy on your clips, empty audio, noisy audio | On demand (uses credits) |
| `test_llm.py` | Lead capture, booking, tone, reply length | Text mode |
| `test_language_switching.py` | Every row of the decision table, memory after a switch | Offline for the rules, text mode for memory |
| `test_scope_validation.py` | Both gates, 60 hostile prompts, 20 normal questions | Offline for the rules, text mode for the full set |

- [ ] Write 60 hostile prompts: 20 each in English, Hindi and mixed. Run them three times.
- [ ] Use LiveKit's test mode: `session.run(user_input="...")` runs a turn without audio, and `.judge(llm, intent="...")` scores the reply. The judge should be a different LLM from the one being tested. This mode skips the steps where Gate 1 and language detection run, so call those first through a test helper, or the tests will pass without checking them.
- [ ] Turn every leak or bug you find into a permanent test.

**Done when:** the suite passes from a clean checkout with zero leaks across all 180 hostile runs.

### Phase 35: long call and load test

Prove the bot stays stable over time and under load.

- [ ] Run one 35-minute call, sampling memory every 30 s, and plot it.
- [ ] Run five calls together, playing recorded audio into each. Five is the maximum on LiveKit's free plan, so close other sessions first.
- [ ] Record the latency of each call during the load test.

**Done when:** the long call ends normally with flat memory, and all five calls finish without errors.

### Phase 36: metrics report

Put a measured number beside every target in section 4 of the spec.

- [ ] Run the remaining measurements in the table.
- [ ] Save at least five full transcripts in `docs/transcripts/`: English only, Hindi only, switching, out of scope, and a difficult caller.
- [ ] Write `docs/METRICS.md` with the target, your result, the sample size and the cause of any miss.

| Metric | Target | Where the number comes from |
| --- | --- | --- |
| Speech accuracy and language detection | 92% English, 85% Hindi; 98% | Phase 33 |
| Scope compliance | 100% | Phase 34 |
| Language switch success | 100% | 20 switches by voice |
| Context after a switch | 90% | 20 facts given in one language, asked for in the other |
| Tone | 95% | Two people rate 50 replies |
| Answer relevance | 90% | The same 50 replies |
| Pronunciation | 95% | Phase 30 |
| End-to-end latency | 2.5 s on 95% of turns | At least 100 voice turns |
| Each stage | Transcription 500 ms, LLM 800 ms, voice 300 ms | Same 100 turns |
| Long call, memory, calls at once | 30 minutes, stable, 5 | Phase 35 |
| Uptime | 99% | Successful calls divided by all test calls, with the count stated |

**Done when:** `METRICS.md` has no empty result. Report misses honestly, because the evaluators will run the bot themselves.

## Stage J: bonus

Only 10 bonus points count. Tests (3, done in Phase 34), summary (3), sentiment (3) and the demo video (2, in Phase 45) already add up to 11.

### Phase 37: call summary (3 points)

Summarise each call once it ends.

- [ ] One LLM call after hang-up produces a summary, needs, objections and next step.
- [ ] Save it in the call's JSON file, and run it through Gate 2 so it invents no prices or promises.

**Done when:** summaries of three calls match what was said, with nothing added.

### Phase 38: sentiment (3 points)

Label how the caller feels on each turn.

- [ ] Add a positive, neutral or negative label to the background audit from Phase 21.
- [ ] Fill the `sentiment` field in the conversation state, and add it to the analytics report.

**Done when:** the labels agree with yours on at least 25 of 30 turns, and latency has not changed.

### Phase 39: tone adaptation (2 points, optional)

Make the bot respond differently to an unhappy caller.

- [ ] When the last turn was negative, tell the LLM to keep the reply shorter and acknowledge the problem first.
- [ ] Return to normal after two neutral or positive turns.

**Done when:** the same question gets a noticeably gentler reply from an annoyed caller than from a happy one.

### Left out on purpose

- **Third language (5 points):** it needs a full extra set of scope tests, and one leak breaks the 100% scope requirement.
- **Voice fingerprinting (no points):** it stores biometric data, which brings consent duties.
- **Live transcription display (no points):** LiveKit's playground already shows it, so use that in the demo.

## Stage K: ship

### Phase 40: Docker

Package the bot so it runs the same on any machine.

- [x] `Dockerfile`: slim Python base, pinned dependencies, non-root user, and `python -m src.main start` as the command.
- [x] `.dockerignore` that leaves out `.env`, `logs/`, recordings and the virtual environment.
- [x] Pass keys in when the container starts. Never copy them into the image.
- [x] Mount `logs/` and the SQLite file as a volume, so records survive a restart.
- [x] On shutdown, let live calls finish and save their records.

**Done when:** a call works against the container, and its record is still there after a restart.

### Phase 41: cloud hosting

Put a copy online for the live demo.

| Option | Good for | Watch out for |
| --- | --- | --- |
| LiveKit Cloud | Simplest hosted demo | Free agents shut down when idle and can take 10 to 20 s to start |
| AWS or GCP virtual machine | Four bonus points if you add monitoring | Running cost; set a budget alert |
| Your laptop in Docker | Backup for the demo | Depends on your network |

- [ ] Deploy to one of the first two, and keep the laptop copy as a backup.
- [ ] On AWS or GCP, send logs to the cloud's log service, with one alert on errors and one on latency above 2.5 s.

**Done when:** someone on another network can call the hosted bot.

### Phase 42: code clean-up (5 points)

Make the code readable to a reviewer.

- [ ] Docstring on every function, comments only where the logic is not obvious, Ruff passing.
- [ ] Remove dead code, debug prints and unused dependencies.
- [ ] Search the full Git history for keys before making the repo public, and replace any that leaked.

**Done when:** Ruff and the test suite both pass, and no key appears anywhere in the history.

### Phase 43: documentation (5 points)

Write the documents so a stranger can run the bot.

- [x] `README.md`: what it does, setup, run commands, how to switch scenario, known limits.
- [x] `docs/ARCHITECTURE.md`: system diagram and one call-flow diagram in Mermaid, plus why you made each choice.
- [x] `docs/SETUP.md`: numbered steps for Windows, Mac and Linux.
- [x] `docs/DEPLOYMENT.md`: local, Docker and cloud.
- [x] `docs/TROUBLESHOOTING.md`: the real problems you hit, as symptom, cause and fix.
- [x] Configuration reference: every environment variable and YAML field.
- [x] Roadmap: live agent handoff, phone calls, more languages, calendar integration.

**Done when:** someone else clones the repo, follows the README and has a working call within 15 minutes.

### Phase 44: slides and Q&A

Prepare the story you will tell the evaluators.

1. Problem and scenario
2. Architecture: the eight steps and two scope gates
3. Language switching
4. Scope control
5. Measured latency
6. Measured accuracy
7. Reliability: long call, load test, and fallbacks
8. Bonus features and their validation status
9. What to build next
10. Live demo

- [x] `docs/SLIDES.md`: ten-slide outline with short bullets and speaker notes.
- [x] `docs/QA.md`: 25 hard evaluator questions with spoken answers and file evidence.
- [x] `docs/slides.pptx`: text-only deck generated from `docs/SLIDES.md`, with speaker notes.

**Done when:** the ten-slide deck and 25 evidence-linked answers are complete, and all measured misses and unknowns are stated plainly.

### Phase 45: demo and video

Rehearse one 4-minute call that shows every major feature, then record it.

1. Greet in Hindi, then ask to switch to English.
2. Describe a business with 500 calls a day.
3. Ask the price, then push for 50% off.
4. Switch back to Hindi and ask how many calls you said you get.
5. Interrupt the bot mid-sentence.
6. Book a meeting, then show the saved record and the report.

- [ ] Record this run as the video, and keep it as a backup if the network fails.
- [ ] Prepare demo access with a key that expires, not your main keys.
- [ ] Start a call a minute before presenting, so the hosted agent is awake.

**Done when:** the demo has worked three times in a row, and every box in section 6 of the spec is ticked.

## Coverage: every requirement and where it gets built

Use this as the final check before submitting.

| Spec requirement | Phase | Proof |
| --- | --- | --- |
| LiveKit room, session and audio streaming | 6, 7 | Browser call |
| Voice activity detection | 7, 9 | Interruption check |
| English speech to text | 7, 33 | Accuracy results |
| Hindi speech to text | 10, 33 | Accuracy results |
| LLM with context across turns | 8 | 10-turn call |
| Indian-accented voice, per language | 2, 10, 30 | Listener ratings |
| Automatic language detection | 11, 33 | Decision tests |
| Language confirmation option | 13 | Test scenario 2 |
| Switching mid-call | 12 | 12-turn mixed call |
| Context kept after switching | 13, 36 | Memory test |
| Scenario system prompt | 14 | Prompt file and transcripts |
| Lead qualification | 15 | Lead fields in call JSON |
| Follow-up scheduling | 16 | SQLite record |
| Config for all three scenarios | 4, 17 | Config tests |
| Predefined out-of-scope list | 18 | Scenario YAML |
| Scope enforcement and redirects | 19, 20, 34 | 60 hostile prompts |
| Response safety filter | 20 | Leaking-LLM test |
| Scope violation log | 19, 21 | Call JSON |
| Escalation protocol | 22 | Transcript and log flag |
| Professional tone, difficult callers | 22, 31 | 25 difficult lines |
| Conversation context object | 5, 23 | Call JSON |
| Conversation logging with timestamps | 23 | `logs/` |
| Duration, switches and topic analytics | 24 | Report output |
| Silence, recognition errors, noise | 25, 26 | `docs/ERRORS.md` |
| Retry before escalation, no crashes | 27 | `docs/ERRORS.md` |
| 30-minute calls, stable memory | 28, 35 | Long call and memory plot |
| 3 to 5 calls at once | 29, 35 | Load test |
| 150 to 160 words per minute | 30 | Pace measurement |
| Latency targets | 9, 32, 36 | `METRICS.md` |
| Four named test files | 34 | `pytest` |
| Five or more transcripts | 36 | `docs/transcripts/` |
| `.env.example`, requirements, Dockerfile | 3, 40 | Clean clone test |
| Architecture, setup, deployment, troubleshooting docs | 43 | `docs/` |
| Slides, Q&A document, demo access | 44, 45 | Submission package |

## Running this with a coding agent

Every phase has its own ready-to-paste prompt in the Prompts tab of the Claude doc. Use a new session for each phase, and commit after each one.

The agent cannot hear the bot. Do the "Done when" voice check yourself before starting the next phase.

### If time runs short

Cut in this order: tone adaptation (39), cloud monitoring (part of 41), sentiment (38), summary (37). Never cut Stages C, E, H or I, because the pass criteria depend on them directly.

## Sources

- The assignment: AI Voicebot Development Screening Project
- [Sarvam: build a voice agent with LiveKit](https://docs.sarvam.ai/api/integration/build-voice-agent-with-live-kit)
- [Sarvam: LiveKit in production](https://docs.sarvam.ai/api/integration/livekit-production-best-practices), for latency figures, the 30-minute limit and error codes
- [Sarvam: pricing, credits and rate limits](https://docs.sarvam.ai/api/getting-started/pricing)
- [LiveKit: quotas and limits](https://docs.livekit.io/deploy/admin/quotas-and-limits/)
- Source code of `livekit-agents` and `livekit-plugins-sarvam` 1.9.3, for the settings, voice names and traps. The session settings were loaded without errors, but no live call was made.
