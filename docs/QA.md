# Evaluator Q&A

The weak spots come first. Each answer is short enough to say aloud; the linked file supports its claims.

## What are the weakest results?

Hindi accuracy is 82.05% against an 85% target, and uptime is 2 normal endings in 3 calls against a 99% target. Latency has only 18 measured replies against a 100-turn requirement, and current-build scope, voice switching, memory, and load results are incomplete. See [METRICS.md](METRICS.md) for targets, raw files, and next steps.

## Why did the Hindi accuracy target miss?

Hindi word accuracy was 82.05% on 57 clips, below the 85% target. The review found long-utterance omissions and proper-name errors, but those observations do not prove a single cause. Improve finalization and keyterms, then rerun the same normalized corpus as described in [METRICS.md](METRICS.md).

## Why is the latency result not a pass?

The end-to-end p95 was 1,161.0 ms, and all 18 turns with a measurement were under 2.5 seconds. The target requires at least 95% of 100 voice turns, so the sample is too small to pass. The stage values and counts are in [LATENCY.md](LATENCY.md) and [METRICS.md](METRICS.md).

## What does the accuracy corpus fail to represent?

The English clips use FLEURS `en_us`, so they do not establish Indian-accent accuracy; the Hindi clips use FLEURS `hi_in`. The corpus is read speech, fan noise is synthetic, and naturally mixed Hindi-English speech is absent. These limits are documented in [METRICS.md](METRICS.md).

## Does zero leaks prove the current scope gates are safe?

No, the historical report found zero leaks in 200 cases but redirected three normal controls. It predates later scope changes, so current-build compliance is marked not measured. The source report and exact rerun step are linked from [METRICS.md](METRICS.md).

## Why LiveKit?

LiveKit provides the room, dispatch, audio tracks, and agent session lifecycle used by this app. A custom WebRTC server would duplicate those pieces, and phone-number calling is not connected here. See [ARCHITECTURE.md](ARCHITECTURE.md) and [DEPLOYMENT.md](DEPLOYMENT.md).

## Why Sarvam?

Sarvam supplies the configured realtime STT, primary LLM, and TTS for the English and Hindi voice path. That keeps the primary streaming speech components in one stack, but this repository does not contain a measured vendor comparison. The choices are described in [ARCHITECTURE.md](ARCHITECTURE.md) and [the fallback code](../src/fallback.py).

## Why use Gemini as a backup?

Gemini is an optional LLM backup through the configured OpenAI-compatible endpoint; it is used only when `BACKUP_LLM_API_KEY` is set. It does not back up Sarvam STT or TTS. See [fallback behavior](../src/fallback.py) and [ERRORS.md](ERRORS.md).

## Why are there two scope gates?

Gate 1 checks caller input before the LLM and can redirect a clear restricted question. Gate 2 holds generated text and checks sentence by sentence before TTS, because an LLM prompt alone does not enforce what is spoken. See [the agent hooks](../src/llm_processor.py) and [the scope checker](../src/scope_validator.py).

## How does language detection work?

The detector considers transcript text, detected language, confidence when present, and current language. It recognizes explicit requests and Hindi written in Devanagari or Roman script, and it treats Urdu as Hindi. Threshold and minimum word count come from [scenario configuration](../config/scenarios/presale_config.yaml); the decision code is in [language_detector.py](../src/language_detector.py).

## What happens when confidence is missing?

The detector stays in the current language unless the words or script clearly indicate the other language. Short shared phrases do not force a switch. See [language_detector.py](../src/language_detector.py) and its cases in [test_language_switching.py](../tests/test_language_switching.py).

## Did the voice switching measurement pass?

No, the saved result has one observed switch and its reply remained in the old language. That is not a rate and the required 20-switch sample is incomplete. The status and next action are in [METRICS.md](METRICS.md).

## What happens when STT fails?

Sarvam STT is retried according to scenario settings, but there is no alternate STT provider. If the retry fails, the agent can play a prerecorded apology and end with an `stt_unavailable` reason. See [ERRORS.md](ERRORS.md), [fallback.py](../src/fallback.py), and [the saved uptime result](METRICS.md).

## What happens when TTS fails?

There is no second TTS provider. The call can play a recorded apology without using the failed voice service, then end with a TTS failure reason. See [ERRORS.md](ERRORS.md) and [fallback.py](../src/fallback.py).

## What happens when the primary LLM fails?

The wrapper retries the Sarvam LLM and then can use Gemini if the backup key is configured. If both models fail, the recorded apology plays and the call ends with an LLM failure reason. See [ERRORS.md](ERRORS.md) and [fallback.py](../src/fallback.py).

## Why was the faster endpointing trial undone?

Reducing `vad_min_silence_ms` from 1,000 ms to 400 ms worsened end-to-end p95 from 1,161.0 ms to 1,411.5 ms. The run also missed three expected replies and marked one reply interrupted, so I restored the prior setting. The scope gates were not changed; see [LATENCY.md](LATENCY.md).

## What is the uptime result?

Two of three saved calls ended normally, which is 66.666667% against a 99% target. One call ended with `stt_unavailable`, and its root cause is not confirmed. The exact denominator and follow-up are in [METRICS.md](METRICS.md).

## Has the long-call or load test passed?

No qualifying long-call or five-caller result is saved. The longest saved call was 317.859 seconds, which does not meet the 30-minute target; memory stability and concurrent-call errors remain unmeasured. See [METRICS.md](METRICS.md) and the deferred trial note in [PROGRESS.md](../PROGRESS.md).

## What is the total cost per call?

There is no measured all-in cost per call because duration and model usage vary. METRICS.md lists Sarvam STT at ₹0.49 per minute, billed by seconds, with a 10% language-detection surcharge. The speech-corpus run estimate of ₹18.16 plus an approved ₹0.11 retry was an evaluation cost, not a per-call cost; see [METRICS.md](METRICS.md).

## How would you handle one thousand calls?

I cannot claim capacity for one thousand callers because the required concurrency test has not run. The current booking store is a SQLite file, so I would measure staged load and move shared booking state to a managed database before scaling workers across hosts. The missing measurements and current store are in [METRICS.md](METRICS.md), [booking.py](../src/booking.py), and [DEPLOYMENT.md](DEPLOYMENT.md).

## How are caller phone numbers and emails protected?

The call-record and JSON logging paths mask email addresses and phone numbers, including spoken number forms, before writing logs. Booking values remain in SQLite for the booking flow. See [call_records.py](../src/call_records.py) and [logging_setup.py](../src/logging_setup.py).

## Does the bot really use Google Calendar, and can it transfer a caller?

No, the approved fact says it works with Google Calendar, but the code books against local SQLite and does not call the Calendar API. Escalation can offer a sales-team meeting or contact, but it does not transfer the active call; PSTN calling is not connected. See [booking.py](../src/booking.py), [DEPLOYMENT.md](DEPLOYMENT.md), and [ROADMAP.md](ROADMAP.md).

## Are the bonus features complete?

Summary, sentiment, and gentle-mode code are implemented, but their phases remain in progress because real-call examples, human labels, or voice checks are missing. The sentiment review files currently have blank bot labels for the old calls. See [PROGRESS.md](../PROGRESS.md).

## What was cut when time ran short?

The plan's cut list names call summary, sentiment, tone adaptation, and cloud monitoring. Summary, sentiment, and gentle-mode logic exist, but their live or human validation remains incomplete; cloud deployment and monitoring are not done. I would report those gaps instead of describing every cut item as either fully removed or fully complete; see [PLAN.md](../PLAN.md), [PROGRESS.md](../PROGRESS.md), and [DEPLOYMENT.md](DEPLOYMENT.md).

## What did you do about Sarvam's 30-minute STT stream limit?

The code rotates to a new agent at a quiet point so a fresh Sarvam STT stream can open without a second greeting. The implementation is in [stt_rotation.py](../src/stt_rotation.py). The long-call run has not verified the handover, so the 30-minute reliability target remains unmeasured in [METRICS.md](METRICS.md).
