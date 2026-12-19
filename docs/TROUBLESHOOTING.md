# Troubleshooting

## Project virtual environment points to a missing Python

- **Symptom:** `.venv\Scripts\python.exe` failed with `No Python at ...`.
- **Cause:** `.venv\pyvenv.cfg` pointed to a removed system Python 3.12.10. `py -0p` could not run
  because the Python launcher was absent, `where.exe python` found no Python on PATH, and `winget`
  was unavailable. `uv python list --only-installed` showed managed Python 3.12.16 and 3.14.2;
  the old 3.12.10 path was stale.
- **Fix:** Install uv from Astral's official PowerShell installer if needed, install managed Python
  3.12, recreate `.venv` from that stable uv-managed runtime, and install project dependencies:

  ```powershell
  $env:UV_UNMANAGED_INSTALL = "$env:LOCALAPPDATA\Programs\uv"
  Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
  $uv = "$env:LOCALAPPDATA\Programs\uv\uv.exe"
  & $uv python install 3.12
  $python312 = "$env:APPDATA\uv\python\cpython-3.12.16-windows-x86_64-none\python.exe"
  Remove-Item -LiteralPath .venv -Recurse -Force
  & $uv venv --python $python312 .venv
  & $uv pip install --python .venv\Scripts\python.exe -r requirements.txt
  .venv\Scripts\python.exe -V
  .venv\Scripts\python.exe -m pytest -q
  .venv\Scripts\python.exe -m ruff check .
  ```

- **Current verified runtime:** Python 3.12.16, with `.venv\pyvenv.cfg` anchored to the
  uv-managed 3.12 runtime rather than the removed system install. The full suite and Ruff passed
  after environment repair; Phase 33's final checks are recorded in `PROGRESS.md`.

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
