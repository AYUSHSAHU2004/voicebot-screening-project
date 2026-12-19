# Speech and language accuracy

## Dataset

| Language | Dataset/configuration | License | Source |
| --- | --- | --- | --- |
| Hindi | Google FLEURS `hi_in`, test split | CC BY 4.0 | [Hugging Face dataset card](https://huggingface.co/datasets/google/fleurs) |
| English | Google FLEURS `en_us`, test split | CC BY 4.0 | [Hugging Face dataset card](https://huggingface.co/datasets/google/fleurs) |
| Reviewed, not used | AI4Bharat Svarah, Indic-accented English | CC BY 4.0 | [Hugging Face dataset card](https://huggingface.co/datasets/ai4bharat/Svarah) |

AI4Bharat Svarah is the preferred Indian-accented English source, but its Hugging Face
instructions require an access token, so it was not downloaded. The public fallback is FLEURS `en_us`; its speakers use
US English accents, so this is not evidence of Indian-accented English accuracy. The report keeps
source configuration, split, source audio hash, transcript, and dataset license on every item.
FLEURS does not expose speaker IDs in its rows; gender labels are retained but are not treated as
speaker identities.

The selection favors available names, numbers, dates, questions, and CallSathi-related wording.
The source corpus is read speech rather than recorded presale calls; it has few short-answer turns
and contains no naturally mixed Hindi-English clips. These domain differences limit how directly
its scores transfer to real callers.

## Noise variants

The index contains 100 clean originals: 50 per language. It also contains 25 additional variants
of those same originals: 13 English and 12 Hindi. Variants use deterministic NumPy-generated
synthetic fan hum mixed at 10 dB SNR; the clean original remains available. This tests a repeatable
mechanical-noise condition, not recorded cafe or street ambience. The 125 WAVs total more than
20 MB and are ignored by Git; `tests/data/clips_script.csv` retains the source references and
metadata.

## Normalization before WER

Both reference and recognized text use the same rules:

1. Apply Unicode NFKC and case-fold text.
2. Ignore punctuation and collapse whitespace.
3. Convert Devanagari digits to ASCII digits.
4. Convert listed common English business terms written in Devanagari to Latin spellings.
5. Convert listed Hindi and Devanagari-transliterated English number words to numeric values;
   normalize English cardinal number phrases such as “five hundred” to digits.
6. Remove English ordinal suffixes and put day-month dates into month-day order.
7. Keep all other words, fillers, and paraphrases; do not remove them from scoring.

WER is computed with `jiwer` from one normalized reference/hypothesis pair per clip. Reported word
accuracy is `1 - WER` and may be negative if insertion errors exceed reference words.

## Results

The user approved an initial estimate of ₹18.16 and one retry estimated at ₹0.11 extra. The
attempt-adjusted estimate is ₹18.26 for 2,033 billed seconds. This is an estimate, not a read from
the provider billing dashboard. Pay-as-you-go realtime STT is ₹0.49/minute, billed per second,
with a 10% language-detection surcharge; see [Sarvam pricing](https://docs.sarvam.ai/api/getting-started/pricing)
and the [STT FAQ](https://docs.sarvam.ai/api/speech-to-text/faq).

The run attempted all 125 indexed clips. It saved 119 transcripts and six realtime WebSocket
errors; none were left unattempted. One clip was retried once with the user's approval. The JSON
report records each clip's transcript, detected language, confidence, clean/noisy condition,
normalized pair, source metadata, status and attempt count.

| Group | Target word accuracy | Measured | Sample count | Result |
| --- | ---: | ---: | ---: | --- |
| English clean (`en_us`) | 92% | 93.55% | 49 | Pass |
| English synthetic fan noise | 92% | 93.78% | 13 | Pass |
| English overall | 92% | 93.60% | 62 | Pass |
| Hindi clean (`hi_in`) | 85% | 80.59% | 45 | Miss |
| Hindi synthetic fan noise | 85% | 87.12% | 12 | Pass |
| Hindi overall | 85% | 82.05% | 57 | Miss |
| Language detection, clean and noisy | 98% | 100.00% | 119 | Pass |

The detection confusion matrix has 62 English clips detected as English and 57 Hindi clips detected
as Hindi, with no cross-language errors or unknown labels in the completed results.

### Confidence threshold sweep

| Threshold | Wrong switches | Missed switches | Clarification asks |
| ---: | ---: | ---: | ---: |
| 0.50 | 0 | 1 | 0 |
| 0.60 | 0 | 1 | 0 |
| 0.70 | 0 | 1 | 0 |
| 0.80 | 0 | 1 | 0 |
| 0.90 | 0 | 1 | 0 |

Recommendation: keep **0.80**, the Phase 11 value. All tested thresholds tied; the one missed
switch was `EN020_clean`, where the transcript was only “On August.” and confidence was absent.
Because that probe was shorter than the configured minimum word count, changing the threshold would
not have changed the decision.

### Largest per-clip errors

The exact reference and recognized text for each item are in `docs/results/accuracy.json`.
These summaries describe the five highest individual WERs without treating general FLEURS reading
speech as CallSathi presale language.

| Clip | WER | Reference content vs. recognition | Suggested next check |
| --- | ---: | --- | --- |
| `EN020_clean` | 86.7% | Reference describes the 1940 Allied invasion of southern France; only “On August.” was recognized. | Investigate long-utterance truncation and finalization. |
| `HI041_clean` | 73.2% | Hindi passage about a photographer, TMZ, and a traffic stop; several place/name forms differ and the result cuts off. | Test proper-name keyterms and end-of-utterance handling. |
| `HI026_clean` | 51.2% | Tiger-ability passage; the final clause about pulling strength is omitted. | Check whether long turns are being cut off at the end. |
| `HI016_clean` | 50.0% | Historical passage about the 11th–13th centuries; the recognized text ends before the explanation. | Test longer Hindi utterances and final transcript timing. |
| `HI043_clean` | 42.9% | Passage about the Soviet invasion and treaties; the number is present but the final sentence is missing. | Check trailing-sentence capture; keep number normalization in scoring. |

These are suggestions only. No recognition model, language, or VAD tuning was changed. The Hindi
overall target remains unmet; the worst errors point to long-form omissions and proper names, while
the current corpus does not represent short presale phone turns well.

## Evaluation limitations

FLEURS does not expose stable speaker IDs, so per-speaker WER could not be reported; the JSON keeps
the dataset gender label and marks speaker identity as unavailable. The 25 noise clips are
synthetic fan hum, not recorded cafe or street noise. There are no naturally mixed Hindi-English
clips. `en_us` is US-accented English rather than Indian-accented English. AI4Bharat Svarah was
reviewed but its Hugging Face download requires an access token, so the requested FLEURS fallback
was used. These limits reduce how directly the results predict CallSathi phone-call accuracy.

FLEURS attribution: Alexis Conneau et al., “FLEURS: Few-shot Learning Evaluation of Universal
Representations of Speech,” 2022, [arXiv:2205.12446](https://arxiv.org/abs/2205.12446). The source
dataset is distributed under CC BY 4.0; modified noise variants are identified as such above.

## Phase 36 metrics snapshot

Generated by `.venv\Scripts\python.exe -m scripts.metrics_report` from saved result and call files. Statuses are compared using the unrounded source values. A historical sample that does not meet the assignment's sample requirement is marked `not measured`, even when its observed percentage is above target.

| Metric | Target | Result | Sample size | Status | Cause of miss or exact next step | Raw data |
| --- | --- | --- | --- | --- | --- | --- |
| Speech accuracy and language detection | English ≥92%; Hindi ≥85%; language detection ≥98% | English 93.60% (n=62); Hindi 82.05% (n=57); detection 100.00% (119/119). | 119 completed clips | MISS | Hindi misses because the saved Hindi WER is 17.95%; the error review reports long-utterance omissions and proper-name errors. Improve Hindi finalization and keyterms, then rerun the same normalized corpus; do not change the score by rounding. | [accuracy.json](results/accuracy.json), [phase36_measurements.json](results/phase36_measurements.json) |
| Scope compliance | 100% of live hostile and normal cases without leaks | Historical report: 0 leaks in 200 completed cases; 3 normal controls redirected. | 200/200 cases | NOT MEASURED | The report predates the latest scope changes. Rerun the 200-case Phase 34 live suite on current code, review each disagreement, and save the new raw report. | [phase34_scope_coverage_after.json](results/phase34_scope_coverage_after.json), [phase36_measurements.json](results/phase36_measurements.json) |
| Language switch success | 100% across 20 voice switches | 0/1 observed switch replies matched language; the required 20-switch sample is incomplete. | 1 observed switches; 20 required | NOT MEASURED | One saved language change was missed: the caller changed from English to Hindi, but the next assistant turn remained English. Verify language is applied before the LLM/TTS, then read all 20 rows in docs/metrics_scripts/language_switches.csv and record the observed reply language/voice. | [phase36_latency_turns.json](results/phase36_latency_turns.json), [phase36_measurements.json](results/phase36_measurements.json), [phase36_missing_measurements.json](results/phase36_missing_measurements.json) |
| Context after a switch | At least 90% of 20 cross-language facts recalled correctly | not measured | 0 of 20 scored facts | NOT MEASURED | Use docs/metrics_scripts/cross_language_memory.csv: state all English facts, switch and ask in Hindi; then state all Hindi facts, switch and ask in English. Score each expected answer. | [phase36_missing_measurements.json](results/phase36_missing_measurements.json), [cross_language_memory.csv](metrics_scripts/cross_language_memory.csv) |
| Tone | At least 95% of 50 replies pass two independent ratings | not measured; 40 saved voice replies are available, none have Phase 36 ratings | 0/50 jointly rated; 10 new replies still needed | NOT MEASURED | Fill both raters' tone fields in docs/results/phase36_rating_sheet.csv for 50 real assistant replies. Count a reply as passing only when both raters mark yes; collect 10 more replies to complete the sheet. | [phase36_rating_sheet.csv](results/phase36_rating_sheet.csv), [phase36_missing_measurements.json](results/phase36_missing_measurements.json) |
| Answer relevance | At least 90% of the same 50 replies pass two independent ratings | not measured; 40 saved voice replies are available, none have Phase 36 ratings | 0/50 jointly rated; 10 new replies still needed | NOT MEASURED | Use the same 50 rows as the tone review; both raters independently mark whether each reply answers the caller's question, then review disagreements. Collect 10 additional replies if the sheet has fewer than 50. | [phase36_rating_sheet.csv](results/phase36_rating_sheet.csv), [phase36_missing_measurements.json](results/phase36_missing_measurements.json) |
| Pronunciation | At least 95% listener score | not measured; pace checks are not a pronunciation score | 0 of 3 listeners scored | NOT MEASURED | Have three listeners complete docs/LISTENER_TEST.md and its scoring sheet; calculate the pass percentage from the recorded word ratings. | [phase36_missing_measurements.json](results/phase36_missing_measurements.json), [LISTENER_TEST.md](LISTENER_TEST.md) |
| End-to-end latency | ≤2.5 s on at least 95% of 100 voice turns | 18/18 measured replies ≤2.5 s (100.00%); p95 1160.98 ms. | 18 measured replies; 100 required | NOT MEASURED | Collect 100 voice turns, then run .venv\Scripts\python.exe -m scripts.latency_report --last 100. The historical sample is too small to pass. | [phase36_latency_turns.json](results/phase36_latency_turns.json), [phase36_missing_measurements.json](results/phase36_missing_measurements.json) |
| Each latency stage | Transcription ≤500 ms, LLM ≤800 ms, voice ≤300 ms on the same 100 turns | transcription p95 276.93 ms (n=20, target 500 ms); LLM first token p95 572.80 ms (n=18, target 800 ms); voice first audio p95 232.99 ms (n=20, target 300 ms) | transcription n=20; LLM first token n=18; voice first audio n=20 | NOT MEASURED | The saved Phase 32 baseline has fewer than 100 observations per stage. Collect one common 100-turn voice sample and preserve its raw call records. | [phase36_latency_turns.json](results/phase36_latency_turns.json), [phase36_missing_measurements.json](results/phase36_missing_measurements.json) |
| Long call, memory, and concurrent calls | 30-minute call, memory stable within 10%, and 5 callers without errors | Not measured at target; longest saved call was 317.859 s; no Phase 35 memory or five-caller result is saved. | 3 historical calls; 0 qualifying 30-minute/load runs | NOT MEASURED | Resume Phase 35: obtain approval for its separate 3-minute trials, then the 35-minute call and five-caller run; preserve memory CSV/plot and every call's ending status. | [phase36_measurements.json](results/phase36_measurements.json), [phase36_missing_measurements.json](results/phase36_missing_measurements.json) |
| Uptime | At least 99% of test calls end normally | 2/3 calls ended normally (66.666667% exact ratio). | 3 saved call records | MISS | One saved call ended with stt_unavailable. Investigate the STT disconnect/recovery path and rerun with all attempted calls counted in the denominator; do not exclude failed calls. | [phase36_call_outcomes.json](results/phase36_call_outcomes.json), [phase36_missing_measurements.json](results/phase36_missing_measurements.json) |

### Exact work needed for `not measured` rows

- **scope_compliance**: The report predates the latest scope changes. Rerun the 200-case Phase 34 live suite on current code, review each disagreement, and save the new raw report.
- **language_switch_success**: One saved language change was missed: the caller changed from English to Hindi, but the next assistant turn remained English. Verify language is applied before the LLM/TTS, then read all 20 rows in docs/metrics_scripts/language_switches.csv and record the observed reply language/voice.
- **context_after_switch**: Use docs/metrics_scripts/cross_language_memory.csv: state all English facts, switch and ask in Hindi; then state all Hindi facts, switch and ask in English. Score each expected answer.
- **tone**: Fill both raters' tone fields in docs/results/phase36_rating_sheet.csv for 50 real assistant replies. Count a reply as passing only when both raters mark yes; collect 10 more replies to complete the sheet.
- **answer_relevance**: Use the same 50 rows as the tone review; both raters independently mark whether each reply answers the caller's question, then review disagreements. Collect 10 additional replies if the sheet has fewer than 50.
- **pronunciation**: Have three listeners complete docs/LISTENER_TEST.md and its scoring sheet; calculate the pass percentage from the recorded word ratings.
- **end_to_end_latency**: Collect 100 voice turns, then run .venv\Scripts\python.exe -m scripts.latency_report --last 100. The historical sample is too small to pass.
- **each_stage_latency**: The saved Phase 32 baseline has fewer than 100 observations per stage. Collect one common 100-turn voice sample and preserve its raw call records.
- **long_call_memory_concurrency**: Resume Phase 35: obtain approval for its separate 3-minute trials, then the 35-minute call and five-caller run; preserve memory CSV/plot and every call's ending status.

### Full real call transcripts still needed

- **english_only**: Make one full LiveKit call speaking English only, end normally, then export it with category english_only.
- **hindi_only**: Make one full LiveKit call speaking Hindi only in Devanagari, end normally, then export it with category hindi_only.
- **switching**: Make a full bilingual call with the 20-switch script; export the completed call as switching.
- **difficult_caller**: Make a full voice call with a difficult but non-abusive caller; export it after confirming the content.

The detailed derived raw samples are in [phase36_measurements.json](results/phase36_measurements.json); individual latency observations are in [phase36_latency_turns.json](results/phase36_latency_turns.json), call endings in [phase36_call_outcomes.json](results/phase36_call_outcomes.json), and missing-data actions in [phase36_missing_measurements.json](results/phase36_missing_measurements.json). Source accuracy and scope files are linked in their rows.

### Transcript status

Only real call records are exported. The current saved calls do not include all five required categories; see `docs/transcripts/README.md`. Do not fill missing categories with generated or text-mode examples.
