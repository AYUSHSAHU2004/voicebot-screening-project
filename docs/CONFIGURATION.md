# Configuration

Settings come from the process environment and `.env`. For Pydantic settings, an environment
variable overrides the same key in `.env`. The application validates scenario YAML at startup and
rejects unknown keys.

## Environment variables

| Name | Default | Meaning |
| --- | --- | --- |
| `LIVEKIT_URL` | Required; no default | LiveKit project WebSocket URL, usually `wss://<project>.livekit.cloud`. |
| `LIVEKIT_API_KEY` | Required; no default | API key for that LiveKit project. |
| `LIVEKIT_API_SECRET` | Required; no default | API secret paired with that key. |
| `SARVAM_API_KEY` | Required; no default | Used by Sarvam STT, LLM, and TTS. |
| `BACKUP_LLM_API_KEY` | Unset | Optional Gemini backup LLM key. Without it, there is no Gemini fallback. |
| `CALLSATHI_STT_COST_APPROVED` | Unset | Test-only opt-in. Set to `1` to allow the live STT accuracy test to spend Sarvam credits. |
| `START_LANGUAGE` | `en` | Initial call language. Allowed values: `en`, `hi`. It sets STT language, voice and greeting together. |
| `STT_ROTATE_MINUTES` | `25` | Rotate the Sarvam realtime STT stream at a quiet point. Must be greater than 0 and less than 30. |
| `SCENARIO` | `presale` | Chooses `<name>_config.yaml`. For local Python runs, export it in the shell before starting: `load_scenario()` runs before `.env` is loaded. Docker Compose passes `.env` into the container, so it can be set there. |

Do not print `.env` to check it. Run `.venv\Scripts\python.exe -m config.settings` on Windows or
`.venv/bin/python -m config.settings` on macOS/Linux; it reports status and key names only.

## Scenario YAML

The selected file is `config/scenarios/<SCENARIO>_config.yaml`. `presale` is the default. The
sales and marketing files are complete but untested by voice; their prompt files are used as written,
so their approved facts and limits are spelled out in the prompt. A field marked **required** has no schema default;
the value in the selected file is used. Optional schema defaults are shown in the table.

| Field | Schema default or rule |
| --- | --- |
| `scenario` | Required. Must match the filename and be `presale`, `sales`, or `marketing`. |
| `company`, `product`, `prompt_file` | Required. For default presale: `CallSathi`, `CallSathi`, and `prompts/presale_system_prompt.txt`. |
| `allowed_topics` | Required list. The presale file contains the topics the prompt may answer. |
| `competitor_names` | `[]` if omitted. |
| `output_guardrail_redirect` | `null` if omitted; otherwise requires `en` and `hi`. |
| `approved_facts` | `[]` if omitted. Each item requires `id`, `topic`, `en`, and `hi`; IDs must be unique. |
| `lead_capture` | `null` if omitted. When present, see nested fields below. |
| `booking` | `null` if omitted. When present, see nested fields below. |
| `out_of_scope` | Required list. Each item requires a topic, triggers, and redirects. |
| `qualification_fields` | Required list. |
| `languages` | Required map with at least one language. Current files use `en` and `hi`. |
| `limits` | Required. |
| `turn_handling` | Required. |
| `language_detection` | Required. |
| `escalation` | Required. |
| `caller_handling` | Required. |
| `noise_handling` | Required. |
| `reliability` | Required. |

The default presale values include `limits.max_tokens=150`, `temperature=0.3`,
`silence_timeout_seconds=8`, `escalation_threshold=2`; STT turn detection; fixed endpointing from
0.25 to 2 seconds; language confidence threshold `0.8` and minimum 3 words; 14 booking days with
30-minute slots; noise filtering on at level 75; STT/TTS/LLM timeouts of 5/5/8 seconds; and STT
rotation quiet wait of 180 seconds. The complete bilingual text, triggers, facts, and service
settings are the defaults in `presale_config.yaml`.

### Nested YAML fields

| Field path | Child keys and defaults |
| --- | --- |
| `out_of_scope[]` | `topic` required; `trigger_phrases` required (language map or legacy list); `legacy_trigger_phrases=[]`; `allowed_phrases={}`; `redirects` required; `redirect_options={}`. |
| `qualification_fields[]` | `name`, `description`, `order` required. |
| `languages.<language>` | `code`, `voice`, `pace`, `greeting`, `language_preference_question` required. The language key, code, and speaker name must match. |
| `limits` | `max_tokens`, `temperature`, `silence_timeout_seconds`, `escalation_threshold` required. |
| `turn_handling` | `turn_detection`; `endpointing.mode`, `min_delay`, `max_delay`; `interruption.enabled`, `mode`, `min_words`, `false_interruption_timeout`, `resume_false_interruption`; `preemptive_generation.enabled`. All required. |
| `language_detection` | `confidence_threshold` and `minimum_word_count` required. |
| `escalation.triggers` | `human_request`, `upset`, `abuse`, `decline`, `sales_call`, `sales_contact`; each requires `en`, `hi`, and `roman_hi` phrase lists. |
| `escalation.lines` | `offer`, `declined`, `calm`, `warning`, `goodbye`; each requires `en` and `hi`. |
| `caller_handling` | `silence_prompts` (localized-line list), `silence_goodbye`, `unclear_repeat`, `other_language_offer`, `filler_words`, `yes_words`, `no_words`. Phrase groups require `en`, `hi`, `roman_hi`. |
| `noise_handling` | `noise_filter` and `noise_suppression_level` required. `vad_sot_threshold`, `vad_min_speech_ms`, and `vad_min_silence_ms` default to `null` if omitted; minimum silence is constrained to 400 ms or more when set. |
| `reliability.timeouts` | `stt`, `tts`, `llm` required, in seconds. |
| `reliability` | Also requires `retries_per_provider`, `max_unrecoverable_errors`, `backup_llm_model`, `backup_llm_base_url`, `hold_after_seconds`, `hold_phrase`, `apology`, `apology_audio`, `stt_rotation_quiet_wait_seconds`, `connection_spacing_seconds`, and `rate_limit_retry_seconds`. `hold_phrase` and `apology` require `en` and `hi`; `apology_audio` requires `en` and `hi` paths. |
| `lead_capture` | `contact_name_confirmation`, `contact_phone_confirmation`, `contact_details_confirmation`, `declined_detail`; each requires `en` and `hi`. |
| `booking` | `database_path` required; `horizon_days=14`; `slot_duration_minutes=30`; `sales_contact` required; `prompts` required. |
| `booking.sales_contact` | `name` required; `phone=null` if omitted. |
| `booking.prompts` | Required localized lines: `ambiguous_kal`, `ambiguous_parso`, `confirm_date`, `clarify_full_date`, `confirm_slot`, `escalation_call_slot`, `escalation_confirm_slot`, `escalation_confirm_date`, `escalation_ambiguous_kal`, `escalation_ambiguous_parso`, `escalation_clarify_full_date`, `date_confirmation_required`, `booking_confirmation_required`, `slot_not_offered`, `sales_contact_details`, `sales_contact_no_phone`, `no_slots`, `database_error`, `booking_reference`. Each needs `en` and `hi`. |
| `approved_facts[]` | `id`, `topic`, `en`, and `hi` are all required. |

`LocalizedLine` values have exactly `en` and `hi`. `LocalizedPhrases` values have exactly `en`,
`hi`, and `roman_hi`. In the default presale file, voices are `simran_en_customer` and
`simran_hi_conversation`; `START_LANGUAGE` defaults to English. Pydantic's implicit defaults are
only the optional values shown above. All other scenario text and lists come directly from the
selected YAML file.
