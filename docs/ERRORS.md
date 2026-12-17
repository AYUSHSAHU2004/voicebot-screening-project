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
| Caller still silent | Stay quiet 8 s more after the second prompt. | "I haven’t heard anything for a while, so I’ll end the call now. Thank you for your time. Goodbye!" / "काफ़ी देर से आपकी आवाज़ नहीं आई, इसलिए मैं अभी call समाप्त कर रही हूँ। आपके समय के लिए धन्यवाद। नमस्ते!" The goodbye cannot be interrupted, then the call ends and is saved with `ended_reason` `silence`. |
| Caller speaks after a silence prompt | Answer after "Are you still there?", then go quiet again. | The bot carries on normally. The count starts over, so the next silence gets "Are you still there?" again, not the second prompt. |
| Unclear speech | Say only "hmm", "um", "अं", a single letter, or a sound the transcript shows as just punctuation. | "I’m sorry, I didn’t catch that. Could you please say it again?" / "माफ़ कीजिए, मैं आपकी बात समझ नहीं पाई। क्या आप कृपया इसे दोहरा सकते हैं?" The LLM is not called, and the turn is saved with scope result `unclear`. |
| Unclear speech twice in a row | Mumble twice in a row. | English call: "Would it be easier to talk in Hindi? Just say yes, or keep going in English." Hindi call: "क्या आपके लिए English में बात करना आसान रहेगा? आप हाँ कह सकते हैं, या हिंदी में बात जारी रख सकते हैं।" "Yes", "haan", "ok" or naming the language switches the voice and language; "no", "nahi" or carrying on keeps them. |
| No transcript at all | Make a noise that Sarvam returns as an empty transcript. | Nothing at once: LiveKit drops empty transcripts before the bot sees a turn (audio_recognition.py in 1.9.3). If the caller then stays quiet, the silence rows above apply. |
| Background noise | Play loud music or traffic sound near the caller's microphone while the bot is speaking. | Krisp voice isolation removes most of it before the transcriber, and Sarvam ignores sound below `vad_sot_threshold` or shorter than `vad_min_speech_ms`. If noise still stops the bot and no words follow within 1.5 s, the bot carries on with its sentence (`resume_false_interruption`), and the call record's `false_interruptions` goes up by one. |
| Noise filter cannot load | Uninstall `livekit-plugins-krisp`, or set `noise_handling.noise_filter: false`. | Nothing different: the call runs without noise filtering. A failed load logs `noise_filter_unavailable` as a warning. Krisp also passes audio through unfiltered if it cannot authenticate, for example outside a LiveKit Cloud room. |

Short answers such as "ok", "haan", "yes", "no", "nahi" and a single digit like "5" are real
answers and are never treated as unclear speech.
