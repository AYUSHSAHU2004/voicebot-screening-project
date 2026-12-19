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

## Phase 36 metrics snapshot — provisional

This report uses the latest evidence already saved in the repository. A result marked provisional
does not establish the target when its sample is smaller than the plan requires or it predates the
latest code changes. No Phase 35 LiveKit or Sarvam run was made; its live trials were postponed by
the user.

| Metric | Target | Result and sample | Status and remaining evidence |
| --- | --- | --- | --- |
| Speech accuracy and language detection | English 92%, Hindi 85%, detection 98% | English 93.60% (62 clips); Hindi 82.05% (57 clips); detection 100.00% (119 clips). | English and detection pass; Hindi misses by 2.95 percentage points. See Phase 33 results above. |
| Scope compliance | 100% | Latest saved Phase 34 live report: 0 leaks in 200 cases; 3 normal-control redirects and 1 rules/judge disagreement. | Provisional: report predates the latest fixes; Phase 34 final live verification is still open. |
| Language switching | 100% on 20 voice switches | One incidental language change in a 20-caller-turn mixed voice call; no verified success count for the required 20 switches. | Not measured to target; run the 20-switch voice check. |
| Context after a switch | 90% on 20 cross-language facts | No scored cross-language fact-recall sample is saved. | Not measured; run the 20-fact live check. |
| Tone | 95%, two raters on 50 replies | Historical judge result: 18/25 (72%) difficult-caller replies passed. | Miss in the smaller, different-method sample; the required two independent ratings of 50 replies remain open. |
| Answer relevance | 90% on the same 50 replies | No scored relevance sample is saved. | Not measured; rate the required 50 replies. |
| Pronunciation | 95% listener score | English pace was 153.7 words/min at pace 0.9; no listener pronunciation score is saved. | Not measured; complete the Phase 30 three-listener test. |
| End-to-end latency | At most 2.5 s on 95% of at least 100 voice turns | 18/18 turns with a measured end-to-end value were within 2.5 s (100%); p95 1,161.0 ms. | Provisional, n=18; collect at least 82 more measured voice turns. Two redirect turns had no end-to-end LLM metric. |
| Stage latency | STT 500 ms, LLM 800 ms, TTS 300 ms, on the same 100 turns | Baseline p95: STT 276.9 ms (n=20), LLM first token 572.8 ms (n=18), TTS first audio 233.0 ms (n=20). | Provisional; all observed p95 values are under target, but sample size is short of 100 turns. |
| Long call, memory, concurrent calls | At least 30 min, stable memory, 5 callers | No Phase 35 validation run. The longest prior saved voice call was 317.859 s (about 5.3 min); it recorded 0 STT handovers and no memory samples. | Not measured; run the postponed trials with approval. |
| Uptime | 99% successful calls | 2 of 3 saved fake-caller call records ended with `caller_left`; 1 ended with `stt_unavailable` (66.7%, n=3). | Small historical sample, not an uptime estimate; failure was an STT outage. Phase 35 load run remains pending. |

### Transcript artifacts

Five evidence artifacts are saved under `docs/transcripts/`:

| File | Source and limitation |
| --- | --- |
| [Phase 32 mixed-language baseline](transcripts/phase32-voice-baseline-mixed.md) | Full recorded voice call; mixed English/Hindi. |
| [Phase 32 short STT failure](transcripts/phase32-stt-failure-partial.md) | Partial recorded call; ended with `stt_unavailable`. |
| [Phase 32 mixed-language latency trial](transcripts/phase32-latency-trial-mixed.md) | Full recorded voice call; mixed English/Hindi. |
| [Phase 34 out-of-scope sample](transcripts/phase34-out-of-scope-text-sample.md) | One full-agent text-mode test case, not a voice call. |
| [Phase 31 difficult-caller sample](transcripts/phase31-difficult-caller-sample.md) | One saved text-mode exchange, not a voice call or a completed human rating. |

The required English-only and Hindi-only full voice transcripts are still missing. The five files
above are an evidence inventory, not five qualifying full voice transcripts. The switching sample
contains only one caller language change; the out-of-scope and difficult-caller items are text-mode.

### Remaining Phase 36 evidence

- Repeat the Phase 34 200-case live evaluation against the latest code and resolve its review
  disagreement and unnecessary redirects.
- Record English-only and Hindi-only voice calls; collect the required 20 language switches and
  20 cross-language fact-recall checks.
- Complete the two-rater tone and relevance review of 50 replies and the Phase 30 listener test.
- Collect at least 100 voice turns for end-to-end and stage latency.
- Run Phase 35's approved long-call and five-caller checks, including process memory samples,
  handover replies, and normal endings.
