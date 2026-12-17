# Architecture

The presale agent stores a conversation's turns and extracted lead details in its
`ConversationContext`. Short-lived language, lead-confirmation and booking-confirmation state is
kept in that call's private runtime object, so it does not change the exported conversation schema
or leak between calls.

## Speech input and turn boundaries

Sarvam `STTRealtime` (`saaras:v4`) runs with its fast stream profile and server-side VAD/endpointing.
The LiveKit session uses `vad=None` and `turn_detection="stt"`, so Sarvam's server-side speech
boundaries provide the voice activity detection required by the project. Interim transcripts are
logged at debug level; only nonempty, unique final transcripts are stored as caller turns. This phase
does not generate an assistant reply.

## Meeting booking

The presale scenario configures meeting slots, the sales contact and every fixed spoken booking line
in `config/scenarios/presale_config.yaml`. Run
`.venv\Scripts\python.exe scripts\seed_booking_slots.py` to seed the next 14 IST calendar days;
the script creates weekday slots from 10:00 through 17:30, each ending 30 minutes later at or before
18:00. `src/booking.py` stores slot and booking timestamps as UTC ISO-8601 values and formats
caller-facing dates and times in IST. SQLite's unique constraint on `bookings.slot_id` prevents two
callers from booking the same slot, including concurrent attempts.

The agent asks the caller to confirm an exact weekday and date before checking an ambiguous Hindi
`kal` or `parso`, then asks for confirmation of the selected slot before writing the booking. Booking
references come from the configured bilingual line and are spoken twice. The LLM receives the
current IST weekday and date for each generated response. The configured sales contact currently
contains the team name only; no phone number has been supplied.
