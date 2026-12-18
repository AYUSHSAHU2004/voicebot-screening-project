# Latency tuning

Goal: at least 95% of 50 caller turns start receiving a reply within 2.5 seconds. For each tuning
step, change one setting, record 20 voice turns with the same caller/setup, then run:

    .venv\Scripts\python.exe -m scripts.latency_report --last 20

The report reads completed turn events from logs/*.jsonl. It reports median and inclusive p95 in
milliseconds for transcription, LLM first token, TTS first audio and end-to-end latency. It also
lists the five slowest replies and the largest measured component stage for each. Missing stage
metrics stay missing; they are never counted as zero. End-to-end latency is measured from the
caller finishing to the agent starting its reply.

## Baseline before Phase 32 changes

There are currently no call JSONL files in logs/, so the current agent has no per-stage baseline
in its records yet. The only saved latency sample is an earlier four-reply console check in
scratch/output/latency.txt; it contains end-to-end values only:

| Stage | Samples | Median | p95 |
| --- | ---: | ---: | ---: |
| Speech to text | 0 | — | — |
| LLM first token | 0 | — | — |
| TTS first audio | 0 | — | — |
| End to end (historical console sample) | 4 | 1,006 ms | 1,167 ms |

The historical values were 981, 1,191, 1,031 and 981 ms; all four were below 2.5 seconds. This
small earlier sample is not a current 20-turn voice baseline, so no tuning value has been changed
yet. Collect 20 turns with the existing settings before comparing the first Phase 32 change.

## Tuning log

| Step | Setting | Before (20 turns) | After (20 turns) | Decision |
| --- | --- | --- | --- | --- |
| Baseline | No change | Pending current-agent voice run | — | — |
| 1 | vad_min_silence_ms: 1,000 → 400 | Pending | Pending | Pending |
| 2 | min_delay: 0.5 → 0.25 | Pending (already configured as 0.25) | Pending | Pending |
| 3 | preemptive_generation: off → on | Pending | Pending | Pending |
| 4 | TTS prewarm at call start | Pending | Pending | Pending |
| 5 | Shorter prompt and replies | Pending | Pending | Pending |
| 6 | Server region closest to India | Pending | Pending | Pending |
