# Troubleshooting

## Project virtual environment points to a missing Python

- **Symptom:** `.venv\Scripts\python.exe` failed with `No Python at ...`.
- **Cause:** `.venv\pyvenv.cfg` pointed to a removed Python 3.12.16 interpreter under the old
  per-user uv runtime directory. No Python 3.12 runtime or `py` launcher was initially available.
- **Fix:** Installed the official Python install manager and its latest Windows-installable Python
  3.12 runtime, Python 3.12.10 (3.12.16 has no Windows installer). Recreated the repository
  `.venv` with `py -3.12 -m venv .venv` and installed `requirements.txt`, including pytest and
  Ruff. Verified `.venv\Scripts\python.exe -V` reports Python 3.12.10. The locked old venv was
  moved to `%TEMP%\MCUBE-broken-venv` before the clean recreation.

## English calls sometimes receive Hindi replies

- **Symptom:** An English caller gets a Hindi response even though the session is in English.
- **Cause:** The per-turn language rule was inserted at the beginning of the LLM context, before
  the system prompt and the caller's latest words. That made the current language easy to lose.
- **Fix:** Add the current language instruction to a copy of the request context after the caller's
  turn. Build it from `ConversationContext.current_language` for every turn. The regression test is
  `test_turn_instruction_comes_after_the_callers_latest_words` in `tests/test_llm.py`; the Hindi
  caller form is covered by `test_hindi_turn_instruction_says_how_to_address_the_caller` there.

## Approved Google Calendar claims are redirected after an acknowledgement

- **Symptom:** An approved Google Calendar claim is redirected when it has an ordinary
  acknowledgement before it or a short conversational phrase after it, such as “so that fits
  well.”
- **Cause:** The Phase 20 checker removed the approved integration name, then treated the ordinary
  context words as unknown integration tokens.
- **Fix:** Treat acknowledgement and conversational context words, including inflected forms such
  as “fits,” as integration filler words. Keep any remaining unknown integration name blocked.
  The regression test is `test_approved_google_calendar_allows_ordinary_context` in
  `tests/test_output_guardrail.py`.

## Frustrated callers receive a sales redirect

- **Symptom:** “I already told you that” or “another robot” is classified as a possible
  manipulation or competitor question. Hindi frustration can also match on generic words such as
  “आप” and “से.”
- **Cause:** The Phase 19 possible-match rule treated generic shared words as topic evidence and
  accepted any one shared long token, even when the configured trigger had several meaningful
  words.
- **Fix:** Common Hindi words are excluded from partial matching. A single-token possible match is
  accepted only when that is the trigger's sole meaningful token; otherwise at least two meaningful
  tokens must match. The note passed to the LLM contains only matching words the caller actually
  said, not a full YAML trigger phrase. Regression tests are `test_upset_or_ordinary_phrases_do_not_match_scope_topics`
  and `test_possible_match_quotes_only_words_the_caller_actually_used` in
  `tests/test_scope_validator.py`.
