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

FLEURS attribution: Alexis Conneau et al., “FLEURS: Few-shot Learning Evaluation of Universal
Representations of Speech,” 2022, [arXiv:2205.12446](https://arxiv.org/abs/2205.12446). The source
dataset is distributed under CC BY 4.0; modified noise variants are identified as such above.
