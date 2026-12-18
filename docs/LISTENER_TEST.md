# Listening test: accent and pronunciation (Phase 30)

**Done when:** three listeners say the accent is clearly Indian, and each marks fewer than 5% of
the words as mispronounced across the 20 replies (379 words, so 18 or fewer).

## The files

`.venv\Scripts\python.exe -m scripts.generate_listener_samples` writes, in
`scratch/output/listener_samples/`:

- `01_en.wav` to `10_en.wav` and `11_hi.wav` to `20_hi.wav`: the bot's voice saying 20 typical
  replies (greeting, name request, call volumes, lakh, a phone number, a booking slot, a booking
  reference, CRM and API, names, mixed Hindi and English), with the call's pace and dictionary.
- `scoring_sheet.csv`: open it in Excel or Google Sheets. Column D is what the bot is meant to say.

## For each listener

Pick listeners who speak both English and Hindi and did not build the bot. Give each a copy of the
sheet and the 20 files. Ask them to:

1. Play each file once or twice, reading column D at the same time.
2. In their "words that sounded wrong" column, write each word that sounded wrong and how it should
   sound (for example `Iyer: sounded like "eye-er", should be "ai-yar"`). In their "count" column,
   write how many words that is. Leave both blank if the reply sounded right.
3. At the bottom, answer "Is the accent clearly Indian?" with yes or no.

The sheet adds up each listener's count and shows the percentage.

## After the test

- A word that two listeners marked: add it to `config/pronunciation.yaml` with how it should
  sound, run `.venv\Scripts\python.exe -m scripts.create_pronunciation_dict` (it updates the same
  dictionary), delete `scratch/output/listener_samples`, and record the samples again.
- A number, time or date said the wrong way: that is `src/speech_text.py`; add a test for it.
- Speed felt wrong: `scripts.measure_pace` measures English; change `languages.<en|hi>.pace`.
