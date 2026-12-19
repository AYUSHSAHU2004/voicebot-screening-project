# Phase 36 real call transcripts

Only calls with a saved, normally completed LiveKit call record belong here. The transcript
exporter masks phone numbers and emails, including spoken forms. It does not turn a text-mode test
into a voice call.

## Recorded

- `out_of_scope.md`: one completed bilingual LiveKit session with two restricted pricing questions
  handled by the configured redirect. The raw call is `logs/fake-caller-20261218T184237Z-4be78f.json`.
  It used prerecorded caller audio, so it is an agent voice-session record, not spontaneous human
  speech.

## Still needed

- `english_only.md`: a complete call with every caller turn in English.
- `hindi_only.md`: a complete call with every caller turn in Hindi.
- `switching.md`: a complete call with 20 caller language changes. The existing mixed call had
  only one observed change, so it does not qualify.
- `difficult_caller.md`: a complete voice call with a difficult but non-abusive caller.

For each missing call, start the agent, join through the LiveKit call interface, complete the
scenario, and leave normally. Then export the actual conversation id, for example:

```powershell
.venv\Scripts\python.exe -m scripts.export_phase36_transcript --category english_only --conversation-id <id> --summary "A complete English-only call about the caller's clinic."
.venv\Scripts\python.exe -m scripts.export_phase36_transcript --category hindi_only --conversation-id <id> --summary "A complete Hindi-only call about the caller's clinic."
.venv\Scripts\python.exe -m scripts.export_phase36_transcript --category switching --conversation-id <id> --summary "A complete call with twenty caller language changes."
.venv\Scripts\python.exe -m scripts.export_phase36_transcript --category difficult_caller --conversation-id <id> --summary "A difficult caller expressed frustration and received a respectful answer." --confirm-content
```

The `out_of_scope` export requires `--confirm-content` after checking the call actually contained
an out-of-scope question. Do not export the same call under multiple categories.
