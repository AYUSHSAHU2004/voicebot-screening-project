# Latency tuning

## Phase 33 speech-dataset note

The accuracy fallback uses FLEURS `en_us` because AI4Bharat Svarah requires a Hugging Face access
token. FLEURS English uses US accents, not Indian-accented English; its results should not be
compared directly with Indian-accent latency or speech quality. See `docs/METRICS.md` for the
dataset license and source details.

Goal: at least 95% of 50 caller turns start receiving a reply within 2.5 seconds. For each tuning
step, change one setting, record 20 voice turns with the same caller/setup, then run:

    .venv\Scripts\python.exe -m scripts.latency_report --last 20

The report reads completed turn events from logs/*.jsonl. It reports median and inclusive p95 in
milliseconds for transcription, LLM first token, TTS first audio and end-to-end latency. It also
lists the five slowest replies and the largest measured component stage for each. Missing stage
metrics stay missing; they are never counted as zero. End-to-end latency is measured from the
caller finishing to the agent starting its reply.

## Baseline before Phase 32 changes

The unchanged-settings live baseline used the reusable male-voice caller clips in
`tests/data/caller_clips/` and a fresh LiveKit room. The call recorded all 20 caller turns and all
20 matching assistant replies. No caller turn was missing and none of the 20 assistant turn
records was marked interrupted. The audio monitor reached its 15-second timeout on turns 1 and 6;
the saved call record later contained both replies and showed `interrupted: false` for each. These
are recorded as monitor timeouts, not as missed or cut-off replies.

| Stage | Samples | Median | p95 |
| --- | ---: | ---: | ---: |
| Speech to text | 20 | 178.8 ms | 276.9 ms |
| LLM first token | 18 | 265.2 ms | 572.8 ms |
| TTS first audio | 20 | 177.8 ms | 233.0 ms |
| End to end | 18 | 745.0 ms | 1,161.0 ms |

18/18 turns with an end-to-end measurement were within 2.5 seconds (100%). The two restricted
pricing questions used the configured redirect path and have no end-to-end LLM latency value.
`vad_min_silence_ms` was omitted, leaving Sarvam's 1,000 ms default in effect; `min_delay` was
already 0.25; and `preemptive_generation` was off. No tuning change is included in this baseline.

An earlier four-reply console sample in `scratch/output/latency.txt` recorded only end-to-end
values: 981, 1,191, 1,031 and 981 ms (median 1,006 ms; p95 1,167 ms). It is retained as historical
context and is not pooled with the voice baseline.

The fake caller generated the 20 cached clips once. The first worker-start attempt did not join a
room; the next attempt joined and played the greeting but stopped because the runner expected the
greeting to appear as a JSONL turn. The corrected run waited for greeting audio and completed the
20 turns. At baseline, the conservative pre-run Sarvam estimate ledger stood at Rs 21.19,
including the clip synthesis and the two earlier attempts.

## Step 1 trial: `vad_min_silence_ms` at 400 ms

The setting was changed from Sarvam's default to 400 ms and tested in a fresh 20-clip call. The
call record failed the acceptance check: 3 expected assistant replies were missing, 1 assistant
turn was marked interrupted, and 22 caller-turn records appeared for 20 clips. The live call log
also showed false scope redirects on ordinary product questions, including a Google Calendar
booking question. This is an additional gate issue to review with the deferred Phase 31 work; no
scope gate was changed. The trial is not a clean successful latency comparison. Its diagnostic
report for the 17 recorded assistant turns was:

| Stage | Samples | Median | p95 |
| --- | ---: | ---: | ---: |
| Speech to text | 17 | 175.7 ms | 248.4 ms |
| LLM first token | 15 | 246.3 ms | 422.4 ms |
| TTS first audio | 17 | 186.3 ms | 519.7 ms |
| End to end | 15 | 719.8 ms | 1,411.5 ms |

All 15 measured end-to-end replies were under 2.5 s, but the p95 was worse than the 1,161.0 ms
baseline and the run had missing and interrupted turns. **Decision: undo 400 ms** and restore the
Sarvam default. The estimated cumulative spend after this trial is Rs 40.17 of the Rs 50 cap.
The run record is `logs/fake-caller-20261218T190154Z-90499e.jsonl` and its final summary is
`logs/fake-caller-20261218T190154Z-90499e.json`.

## Tuning log

| Step | Setting | Before (20 turns) | After (20 turns) | Decision |
| --- | --- | --- | --- | --- |
| Baseline | No change | STT p95 276.9 ms; LLM p95 572.8 ms; TTS p95 233.0 ms; end-to-end p95 1,161.0 ms | — | Recorded; no setting changed |
| 1 | vad_min_silence_ms: 1,000 → 400 | STT p95 276.9 ms; LLM p95 572.8 ms; TTS p95 233.0 ms; end-to-end p95 1,161.0 ms | Diagnostic only: STT p95 248.4 ms; LLM p95 422.4 ms; TTS p95 519.7 ms; end-to-end p95 1,411.5 ms; 3 replies missing, 1 interrupted | Undone: p95 worsened and the call had missed/interrupted replies |
| 2 | min_delay: 0.5 → 0.25 | Already 0.25 in YAML and applied | No change needed | Skip; current value already meets the Phase 32 target |
| 3 | preemptive_generation: off → on | Not run | Not run | Blocked by deferred Phase 31 language-ordering, Gate 1 and output-guard items; required discard tests are not present |
| 4 | TTS prewarm at call start | Pending | Pending | Pending |
| 5 | Shorter prompt and replies | Pending | Pending | Pending |
| 6 | Server region closest to India | Pending | Pending | Pending |
