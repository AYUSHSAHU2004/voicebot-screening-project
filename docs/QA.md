# Evaluator Q&A

## Why did you choose Sarvam?

Sarvam provides the configured realtime STT, primary LLM, and TTS for the English/Hindi prototype.
That keeps the primary speech path and voice selection in one provider stack; there is no measured
vendor comparison. See [architecture](ARCHITECTURE.md) and [service construction](../src/fallback.py).

## Why use two scope gates?

Gate 1 checks clear restricted caller input before LLM generation. Gate 2 checks each generated
sentence before it is sent to TTS, so a prompt-only rule does not decide what is spoken. See
[scope handling](../src/llm_processor.py) and [the checker](../src/scope_validator.py).

## What happens when a provider fails?

The LLM can fall back from Sarvam to Gemini when `BACKUP_LLM_API_KEY` is set; otherwise Sarvam is
the only LLM. STT and TTS have retries but no alternate provider; the failure path can play a
recorded apology and end the call. See [fallbacks](../src/fallback.py) and
[call handling](../src/livekit_manager.py).

## What is the cost per call?

There is no measured total cost per call because call duration and LLM/TTS usage vary. METRICS.md
records Sarvam STT pricing at ₹0.49 per minute, billed per second, with a 10% language-detection
surcharge; that is not a full-call cost. See [cost and accuracy results](METRICS.md).

## How would you handle one thousand calls?

We do not have a load result that supports that claim. The long-call and concurrent-caller run is
not measured, and bookings currently use SQLite; I would load-test staged traffic and move shared
booking state to a managed database before scaling out. See [measured gaps](METRICS.md),
[booking storage](../src/booking.py), and [deployment status](DEPLOYMENT.md).

## How does language switching work?

The detector uses the transcript, confidence when available, the current language, and explicit
requests; applying a switch updates STT language and the TTS speaker before the LLM reply. The
saved voice sample missed its one observed switch, so reliable switching is not proven. See
[language detection](../src/language_detector.py), [language application](../src/livekit_manager.py),
and [the metrics](METRICS.md).

## What does the bot do when language confidence is missing?

It stays in the current language unless the text is clearly in the other language by script or
words. A short ambiguous phrase does not force a switch. See
[language detection](../src/language_detector.py) and [scenario settings](CONFIGURATION.md).

## How is double booking prevented?

The bookings table has a database-level uniqueness constraint on the slot, so two calls cannot
claim the same slot even if both check availability first. The booking code also handles a slot
that becomes unavailable before insertion. See [SQLite booking](../src/booking.py).

## Why use SQLite for bookings?

It makes the demo easy to run locally and enforces the unique-slot rule in the database. It is not
a claim that one local file is the right shared store for a large multi-host deployment. See
[booking storage](../src/booking.py) and [deployment limits](DEPLOYMENT.md).

## How are call records recovered after a crash?

Turns append to JSONL, then hang-up writes the final JSON; the recovery command rebuilds a final
record from JSONL after an interrupted call. See [call records](../src/call_records.py) and
[recovery](../src/recover.py).

## How do you protect phone numbers and emails in logs?

The record and logging paths mask written and spoken phone numbers and email addresses before
writing them. Real booking values remain in SQLite. See [masking and records](../src/call_records.py)
and [JSON logging](../src/logging_setup.py).

## What are the weakest parts of the current result?

Hindi accuracy and uptime miss their targets, while scope compliance, voice switching, memory,
ratings, and long-call/load results are incomplete or not measured. The historical scope report
also redirected three normal controls. See [METRICS.md](METRICS.md).

## Why did Hindi accuracy miss its target?

Hindi overall word accuracy was 82.05% against an 85% target. The reviewed errors include omitted
long-utterance endings and proper-name differences; those are hypotheses for the next test, not a
proven single cause. See [the accuracy report](METRICS.md).

## Does the speech dataset represent real Indian presale calls?

Only partly: the Hindi source is FLEURS `hi_in`, but English uses US-accented FLEURS `en_us`, and
the test speech is read rather than natural presale conversation. Synthetic fan noise is not cafe
or street noise, and there are no naturally mixed Hindi-English clips. See [dataset limits](METRICS.md).

## Does the zero-leak result prove the current gates are perfect?

No. The historical report has zero leaks in 200 cases but predates the latest scope changes and
redirected three normal controls, so current-build compliance is not measured. See
[scope results](METRICS.md) and [raw historical report](results/phase34_scope_coverage_after.json).

## Does CallSathi actually connect to Google Calendar?

No. Google Calendar appears in an approved product fact, but the current meeting flow stores slots
and bookings in SQLite and does not call the Google Calendar API. See
[booking code](../src/booking.py) and [deployment limits](DEPLOYMENT.md).

## Can the bot transfer a call to a human or dial a phone number?

No. It can offer a sales-team meeting or the configured sales contact, but it does not transfer the
active call and PSTN calling is not connected. See [deployment limits](DEPLOYMENT.md) and
[the scenario contact](../config/scenarios/presale_config.yaml).

## Why is the latency result not a pass?

All 18 saved replies were under the 2.5-second limit, but the target needs 100 voice turns. The
sample is too small to claim the 95th-percentile target. See [latency results](METRICS.md) and
[raw turn metrics](results/phase36_latency_turns.json).

## How do you keep secrets out of the Docker image?

Compose supplies `.env` at runtime and the Docker build excludes it; the container runs as a
non-root user with persistent data and log volumes. The recorded image scan found no `.env` file
or API-key assignment in the image. See [deployment](DEPLOYMENT.md) and
[Phase 40 verification](../PROGRESS.md).

## Why run an audit after the reply if there are already two gates?

The gates make the synchronous allow/block decision. The background audit labels the exchange and
records suspected leaks for review without delaying the caller's reply; a timeout or invalid result
does not enter the call path. See [audit implementation](../src/audit.py) and
[architecture](ARCHITECTURE.md).
