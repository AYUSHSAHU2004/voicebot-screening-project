# Evaluator slides

## Routine customer calls are the presale problem

- Businesses handle repeat appointment, reminder, and common-question calls.
- CallSathi is a fictional presale voice assistant for those conversations.
- It can discuss approved facts, collect business details, and book a meeting.
- The current demo runs in a LiveKit room in English and Hindi.

**Speaker notes:** Keep the scope small. This is a prototype for business discovery and routine
customer calls, not a production phone service. Its meeting slots are local SQLite records.

## The demo proves a room conversation and saved call record

- Join the `callsathi` console in the LiveKit project configured for the worker.
- Show the greeting and one approved product question.
- Open the saved call JSON and JSONL records after the caller leaves.
- Use a rehearsed English path; do not claim unverified booking or language-switch results.

**Speaker notes:** The approved Docker smoke call heard a greeting and a reply, then saved both
record files. See [PROGRESS.md](../PROGRESS.md). Keep the demo on that known path unless a fresh
rehearsal confirms another feature.

## LiveKit carries audio while the agent checks text before speech

- LiveKit assigns the room and runs the agent session.
- Sarvam STT, the main LLM, and TTS form the speech path.
- Gate 1 checks caller text; Gate 2 checks generated sentences before TTS.
- Calls save JSONL turns and a final JSON; booking tools use SQLite.

**Speaker notes:** The after-turn audit runs in the background and does not delay a normal reply.
Gemini is an optional backup for the LLM only. STT and TTS do not have a second provider.

## Language is selected before the reply, but switching needs more evidence

- English and Hindi have separate STT codes, voices, greetings, and reply instructions.
- A detected switch updates the language and speaker before reply generation.
- The saved sample has one observed switch, and its reply stayed in the old language.
- The required voice-switch sample is incomplete.

**Speaker notes:** Be direct about the missed switch. The one observed miss does not establish a
rate, and it is not a passing switch result. Ask for a complete voice sample before claiming
reliable switching; see [METRICS.md](METRICS.md).

## Two gates stop text, while current-build scope compliance remains unmeasured

- Gate 1 redirects clear restricted caller questions before they reach the LLM.
- Gate 2 blocks a restricted generated sentence before it reaches TTS.
- The historical run found zero leaks in 200 cases, but redirected three normal controls.
- That run predates the latest scope changes; current-build proof is still needed.

**Speaker notes:** The zero-leak count is historical evidence only. Do not present it as a current
pass. The three redirected controls are false positives and need review along with a fresh hostile
run. See [METRICS.md](METRICS.md) for the raw report links.

## English and detection pass; Hindi accuracy and uptime miss

- English accuracy: 93.60% (62 clips) against 92%; pass. Hindi: 82.05% (57) against 85%; miss.
- Language detection: 100.00% (119 clips) against 98%; pass.
- Uptime: 2/3 calls ended normally (66.666667%) against 99%; miss.
- Latency: 18/18 replies met 2.5 s, p95 1160.98 ms; sample is 18 of 100, so not measured.

**Speaker notes:** Hindi accuracy is below target. One call ended `stt_unavailable`. Other measures
remain not measured, including current scope, the required language-switch and memory samples,
human tone and relevance ratings, pronunciation, stage latency at target sample size, and long-call
and concurrent-call reliability. See [METRICS.md](METRICS.md) for the raw files and exact next steps.

## The Linux worker failure is fixed; long-call reliability is not yet proven

- A nested job callback failed when the Linux process worker tried to import it.
- Moving it to module scope and adding a regression test fixed that startup failure.
- Sarvam's STT stream has a 30-minute limit; the rotation path is implemented.
- No qualifying long-call run is saved; the longest saved call was 317.859 seconds.

**Speaker notes:** The Docker smoke call succeeded and its records survived restart. That does not
prove the stream handover or long-call memory target. The long-call and load checks remain pending;
see [METRICS.md](METRICS.md).

## The next work is to close evidence gaps before expanding the product

- Rerun scope tests against the current build and review false redirects.
- Investigate Hindi transcript omissions and finish the language-switch and memory checks.
- Run the long-call and concurrent-caller checks before claiming scale.
- Then plan human handoff, phone calling, more languages, and calendar integration.

**Speaker notes:** The current worker has no PSTN connection, active transfer to a human, hosted
worker deployment, or Google Calendar API. Keep those as roadmap items, not demo claims.
