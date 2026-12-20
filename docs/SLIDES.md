# Evaluator slides

## Routine business calls are the presale problem

- Businesses handle appointment, reminder, rescheduling, cancellation, and common-question calls.
- CallSathi is a fictional assistant for a presale conversation about those calls.
- The caller describes a business; the agent shares approved facts and can book a sales meeting.
- The current demo uses a LiveKit room and supports English and Hindi.

**Speaker notes:** This is a presale prototype, not a deployed phone service. Its Google Calendar statement is an approved product fact; the code does not connect to Google Calendar.

## The architecture is an eight-step speech path with two scope gates

- 1–2: LiveKit receives room audio; Sarvam STT produces the transcript.
- 3: language detection reads text and confidence, then applies the matching STT language and TTS voice.
- 4–5: Gate 1 checks caller text before the Sarvam LLM drafts a reply.
- 6–8: Gate 2 checks reply sentences before TTS; audio is played, the turn is recorded, and an audit runs in the background.

**Speaker notes:** Gate 1 redirects clear restricted input before generation. Gate 2 holds each sentence until it passes, while the after-turn audit records a review result without delaying the reply.

## Language switching is implemented, but the voice sample missed its switch

- The language decision uses transcript text, detected language, confidence, and current language.
- A switch updates the transcription language and TTS speaker before the reply is generated.
- The saved voice result was 0 of 1 observed switches correct; the required 20-switch sample is incomplete.
- Treat switching as a feature under test, not a measured pass.

**Speaker notes:** English and Hindi are configured with separate voices, greetings, and language codes. The small sample contains a missed English-to-Hindi switch, so it cannot establish a reliable success rate.

## The two gates have historical zero leaks, not a current-build pass

- Gate 1 catches clear restricted caller questions before they reach the LLM.
- Gate 2 checks generated sentences before they reach TTS.
- The historical suite recorded 0 leaks in 200 cases, with 3 normal controls redirected.
- The report predates later scope changes; current-build compliance is not measured.

**Speaker notes:** Keep the historical result and the false redirects together. A fresh hostile and normal-control run is required before claiming current zero-leak performance.

## The latency baseline is fast in a small sample, not a target pass

- End-to-end goal: at least 95% of 100 turns start a reply within 2.5 seconds.
- Baseline p95: STT 276.9 ms (n=20); LLM first token 572.8 ms (n=18).
- Baseline p95: TTS first audio 233.0 ms (n=20); end to end 1,161.0 ms (n=18).
- All 18 measured replies met 2.5 seconds, but 18 is below the required 100-turn sample.

**Speaker notes:** These values come from the unchanged-settings voice baseline. The 400 ms silence trial was undone: it had a worse end-to-end p95, missing replies, and an interrupted reply.

## Accuracy passes English and language detection, but misses Hindi

- English accuracy: 93.60% (62 clips), above the 92% target.
- Hindi accuracy: 82.05% (57 clips), below the 85% target.
- Language detection: 100.00% (119 clips), above the 98% target.
- The corpus is read speech; English is US-accented, noise is synthetic fan hum, and mixed speech is absent.

**Speaker notes:** Do not present the English score as Indian-accent accuracy. The Hindi review points to long-utterance omissions and proper-name errors, but those observations do not prove one cause.

## Long-call and load reliability are unmeasured; fallbacks are limited

- Sarvam STT has a 30-minute stream limit; a quiet-point rotation path is implemented but not proven by a long-call run.
- The longest saved call was 317.859 seconds; no qualifying long-call or five-caller result is saved.
- LLM can use Gemini as backup when configured; STT and TTS have no alternate provider.
- On unrecoverable speech-provider failure, a recorded apology plays and the call ends.

**Speaker notes:** The current evidence does not establish long-call memory stability or concurrent capacity. The short Docker smoke call proved a greeting, reply, and record persistence only.

## Bonus logic exists, but its real-call validation is incomplete

- Call summaries, caller sentiment, and gentle reply mode are implemented.
- Summary skips calls with fewer than two caller turns; failed summaries save null.
- Sentiment review examples have no labels yet; gentle-mode voice checks remain deferred.
- These features are still marked in progress in PROGRESS.md.

**Speaker notes:** Distinguish code and offline tests from human or live-call evidence. Do not call the summary examples, sentiment agreement, or voice tone evaluation complete.

## The next work is to close evidence gaps before expanding the product

- Rerun scope checks on the current build and investigate Hindi transcript omissions.
- Complete language-switch, cross-language memory, rating, and pronunciation measurements.
- Run long-call and concurrent-caller trials, then revisit hosted deployment and monitoring.
- Keep human handoff, phone calls, more languages, and calendar integration on the roadmap.

**Speaker notes:** The current app has no PSTN connection, active transfer to a person, hosted worker deployment, or Google Calendar API. These are future work, not features to claim in the demo.

## The live demo shows a verified room conversation and saved records

- Join the `callsathi` console in the LiveKit project configured for the worker.
- Show the greeting and a short approved English question.
- After the caller leaves, show the JSONL turn file and final JSON record.
- The saved smoke call confirms this path; other paths need rehearsal before live claims.

**Speaker notes:** The approved Docker smoke call heard a greeting and reply, and both record files survived a container restart. Keep the demo to this proven path unless you have a fresh successful rehearsal.
