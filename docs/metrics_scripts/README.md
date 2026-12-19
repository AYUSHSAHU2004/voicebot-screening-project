# Phase 36 voice checks

Run the bot with the current default scenario and record the raw call under `logs/`.
Do not use text-mode examples as voice evidence.

1. Read `language_switches.csv` in one English-started voice call. Each row asks for the
   opposite language. Record the spoken language and voice; a switch passes only if both match.
2. In one call, read all 10 English fact statements, switch to Hindi, and ask their Hindi
   questions. Then read all 10 Hindi facts, switch to English, and ask their English questions.
   Score each row against `expected_answer`.
3. Use `../results/phase36_rating_sheet.csv`. It currently has 40
   recorded replies and 10 empty rows. Two people independently
   mark yes/no for tone and relevance. A reply counts only when both raters mark yes. Review
   disagreements separately.
4. Complete the pronunciation listener sheet at `../LISTENER_TEST.md` with three listeners.

For each full real call, run:
`.venv\Scripts\python.exe -m scripts.export_phase36_transcript --category CATEGORY`
`--conversation-id ID --summary "One factual sentence"`. For an out-of-scope or difficult-caller
call, add `--confirm-content` after checking the actual call. The exporter masks contact details
and rejects incomplete calls or a language profile that does not match the selected category.
