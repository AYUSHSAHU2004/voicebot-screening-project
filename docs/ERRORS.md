# Error handling

What happens when a call goes wrong: the failure, how to trigger it, and what the caller hears.
Each reliability phase (25 to 29) adds its rows. Every spoken line below comes from
`config/scenarios/<scenario>_config.yaml` under `caller_handling`, in the call's current
language; the English and Hindi presale text is shown.

The silence timeout is `limits.silence_timeout_seconds` (8 s in all three scenarios), passed to
LiveKit as `user_away_timeout`. LiveKit counts only while both the caller and the bot are quiet
and listening, so the bot never prompts while it is speaking, thinking or running a tool.

| Failure | How to trigger it | What the caller hears |
| --- | --- | --- |
| Caller goes silent | Stay quiet for 8 s after the bot finishes speaking. | "Are you still there?" / "क्या आप अभी भी लाइन पर हैं?" |
| Caller stays silent | Stay quiet 8 s more after the first prompt. | "Hello? I’m still here whenever you’re ready." / "हेलो? जब भी आप तैयार हों, मैं यहीं हूँ।" |
| Caller still silent | Stay quiet 8 s more after the second prompt. | "I haven’t heard anything for a while, so I’ll end the call now. Thank you for your time. Goodbye!" / "काफ़ी देर से आपकी आवाज़ नहीं आई, इसलिए मैं अभी call ख़त्म कर रही हूँ। आपके समय के लिए धन्यवाद। नमस्ते!" The goodbye cannot be interrupted, then the call ends and is saved with `ended_reason` `silence`. |
| Caller speaks after a silence prompt | Answer after "Are you still there?", then go quiet again. | The bot carries on normally. The count starts over, so the next silence gets "Are you still there?" again, not the second prompt. |
| Unclear speech | Say only "hmm", "um", "अं", a single letter, or a sound the transcript shows as just punctuation. | "Sorry, I didn’t get that. Could you please repeat it once?" / "माफ़ कीजिए, मैं आपकी बात समझ नहीं पाई। क्या आप एक बार फिर से बता सकते हैं?" The LLM is not called, and the turn is saved with scope result `unclear`. |
| Unclear speech twice in a row | Mumble twice in a row. | English call: "Would it be easier to talk in Hindi? Just say yes, or keep going in English." Hindi call: "क्या आपके लिए English में बात करना आसान रहेगा? आप हाँ कह सकते हैं, या हिंदी में बात जारी रख सकते हैं।" "Yes", "haan", "ok" or naming the language switches the voice and language; "no", "nahi" or carrying on keeps them. |
| No transcript at all | Make a noise that Sarvam returns as an empty transcript. | Nothing at once: LiveKit drops empty transcripts before the bot sees a turn (audio_recognition.py in 1.9.3). If the caller then stays quiet, the silence rows above apply. |
| Background noise | Play loud music or traffic sound near the caller's microphone while the bot is speaking. | Krisp voice isolation removes most of it before the transcriber, and Sarvam ignores sound below `vad_sot_threshold` or shorter than `vad_min_speech_ms`. If noise still stops the bot and no words follow within 1.5 s, the bot carries on with its sentence (`resume_false_interruption`), and the call record's `false_interruptions` goes up by one. |
| Noise filter cannot load | Uninstall `livekit-plugins-krisp`, or set `noise_handling.noise_filter: false`. | Nothing different: the call runs without noise filtering. A failed load logs `noise_filter_unavailable` as a warning. Krisp also passes audio through unfiltered if it cannot authenticate, for example outside a LiveKit Cloud room. |

Short answers such as "ok", "haan", "yes", "no", "nahi" and a single digit like "5" are real
answers and are never treated as unclear speech.

## Outside services fail (Phase 27)

Every service the call uses sits in a LiveKit `FallbackAdapter`. The LLM falls back from Sarvam
to Gemini (`gemini-flash-lite-latest`, key in `BACKUP_LLM_API_KEY`). Speech to text and the voice
have no backup provider: when either fails, the recorded apology in `assets/apology_<lang>.wav`
plays straight to the caller (no voice service needed) and the call ends. Timeouts are in the
scenario YAML under `reliability`: 5 s for speech in and out, 8 s for the LLM, one retry per
provider, and LiveKit closes the session after more than 3 unrecoverable errors in a row. Every
turn in the call record names the provider that served it under `providers`.

The apology the caller hears: "I’m sorry, we’re having a technical problem and I can’t continue
this call right now. Please call us again in a little while. Goodbye." / "माफ़ कीजिए, अभी तकनीकी
समस्या की वजह से मैं यह call जारी नहीं रख पा रही हूँ। कृपया थोड़ी देर बाद फिर से call कीजिए। धन्यवाद,
नमस्ते।"

One key, `SARVAM_API_KEY`, serves Sarvam's LLM, speech to text and voice, so a wrong Sarvam key
breaks all three at once. A wrong key cannot break the Sarvam LLM alone; that row is covered by
the offline tests in `tests/test_backup_providers.py`.

| Failure | How to trigger it | What the caller hears |
| --- | --- | --- |
| Sarvam LLM fails or takes longer than 8 s | Not possible with a key alone (see above). Offline: `pytest tests/test_backup_providers.py -k llm_failing`. | Nothing different, unless no reply has started after 3 s: then "Just a moment, please." / "बस एक पल दीजिए।" once in that turn. Sarvam is retried once, then Gemini answers. The turn is saved with `providers.llm` `gemini`. |
| No reply after 3 s for any reason | A slow first token from either LLM. Offline: `pytest tests/test_backup_providers.py -k hold_phrase`. | "Just a moment, please." / "बस एक पल दीजिए।", said once per caller turn, then the reply. |
| Both LLMs fail | Set `BACKUP_LLM_API_KEY` to a wrong value, and break Sarvam (a wrong `SARVAM_API_KEY` also breaks speech, so the speech rows below fire first). | The recorded apology, then the call ends. Saved with `ended_reason` `llm_unavailable`. |
| No backup LLM key | Remove `BACKUP_LLM_API_KEY` from `.env`. | Nothing different while Sarvam works. The call start logs `backup_llm_unavailable` as a warning, and a Sarvam LLM failure then ends the call as in the row above. |
| Sarvam close code 1003 (wrong key, no credit or rate limit) | Set `SARVAM_API_KEY` to a wrong value and start a call. Speech to text connects at the start and Sarvam closes it with 1003. | The recorded apology within a second or two of the greeting attempt, then the call ends. Logged once as CRITICAL `sarvam_key_credit_or_rate_limit ... close_code=1003`, saved with `ended_reason` `sarvam_key_credit_or_rate_limit`. |
| Sarvam voice fails (no backup voice) | Set `SARVAM_API_KEY` to a wrong value. If the voice fails before speech to text reports 1003, this row fires instead of the one above. | The recorded apology in the call's language, then the call ends. Saved with `ended_reason` `tts_unavailable`, and the apology turn with `providers.tts` `apology_audio`. |
| Sarvam speech to text fails (no backup) | A wrong `SARVAM_API_KEY` gives 1003 (row above). Any other failure, such as a lost connection that does not come back within the 5 s timeout and one retry, lands here. | The recorded apology, then the call ends. Saved with `ended_reason` `stt_unavailable`. |
| Everything fails at once | Wrong `SARVAM_API_KEY` and wrong `BACKUP_LLM_API_KEY` together. | The apology once, one end of call. The first failure's reason is saved; each failure is logged. |
| LiveKit closes the session itself | More than 3 unrecoverable errors in a row before the apology ends the call. | Whatever was playing stops. The record is still saved, with `ended_reason` `service_failure`. |
| Apology file missing | Rename `assets/apology_en.wav`, then cause any failure above in an English call. | The same apology, but spoken by the voice service, so it is only heard if the voice still works. The call start logs `apology_audio_unavailable` as an error. Run `python -m scripts.generate_apology_audio` to restore the files. |
| Booking tool fails | Mark `data/callsathi.sqlite3` read-only (file Properties), then confirm a meeting slot. | "I’m sorry, I couldn’t complete the booking. Please contact CallSathi Sales Team." / "माफ़ कीजिए, booking पूरी नहीं हो पाई। कृपया CallSathi Sales Team से बात कीजिए।" A database error gives this line as before (Phase 16); any other error in the booking tools now gives it too and is logged as `booking_tool_failed`. |

## Calls longer than 30 minutes (Phase 28)

| Failure | How to trigger it | What the caller hears |
| --- | --- | --- |
| Sarvam ends the transcription session at 30 minutes (close code 1008) and the plugin does not reconnect | Talk for 30 minutes. To test sooner, set `STT_ROTATE_MINUTES=2` in `.env`. | Nothing. Every `STT_ROTATE_MINUTES` (default 25) the call waits for a pause longer than the endpointing delay (caller not speaking, bot listening, nothing queued, no tool running), then hands over to a new agent with the same history and state, which opens a new Sarvam stream. There is no second greeting. If no pause comes within 3 minutes (`reliability.stt_rotation_quiet_wait_seconds`), it hands over when the next bot reply ends. Logged as `stt_rotation_handover` and `stt_stream_opened stream=<n>`; the record's `stt_handovers` counts them. |
| LiveKit refuses a handover | Not reachable by hand; covered by `tests/test_stt_rotation.py`. | Nothing. `stt_rotation_handover_failed` is logged and the next quiet moment tries again. |

## Calls running together (Phase 29)

| Failure | How to trigger it | What the caller hears |
| --- | --- | --- |
| Sarvam refuses a new connection for rate limits (HTTP 429), for example several calls starting together | Start several calls at once with `python -m scripts.open_test_calls 5`. Offline: `pytest tests/test_concurrent_calls.py -k rate_limit`. | Nothing, or a pause of about 2 s. Each new Sarvam socket already waits a random 0 to 0.8 s; a 429 is logged as `sarvam_connection_rate_limited` and tried once more after 2 s. A second refusal is a Phase 27 failure: the apology. |
| The booking database is busy with another call's booking | Several calls booking at once. Offline: `pytest tests/test_concurrent_calls.py -k booking`. | Nothing. WAL lets calls read slots while another writes, a write waits up to 30 s for another, and the wait runs off the call's audio loop. Two callers taking the same slot: the second is told it is taken (Phase 16). |
| Something from a call is still open after it ends | Not reachable by hand. | Nothing. `call_cleanup` logs `tasks_remaining` and `connections_remaining`; both should be 0. |
