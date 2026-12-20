# Roadmap

These items are future work. The current worker runs in LiveKit rooms and does not connect to a
phone network or calendar service.

## Live agent handoff

Add an attended handoff to a human sales agent. The current bot can offer a sales-team meeting or a
configured contact; it does not transfer the caller's active session. Define routing, consent, and a
recovery path before enabling handoff.

## Phone calls

Connect a supported telephony provider to LiveKit, then test inbound and outbound phone calls,
caller identification, disconnects, and call recording. The current user joins through a browser
console in a LiveKit room.

## More languages

Add each language as a scenario configuration with a matching STT language code, TTS voice, greeting,
and approved text. Add script-aware detection, scope phrases, and real speech tests before enabling
it. English and Hindi are the only configured languages today.

## Calendar integration

Connect the booking flow to Google Calendar with explicit authorization, conflict checks, and
time-zone handling. Today, `check_slots` and `book_meeting` use a local SQLite database. A presale
approved fact mentions Google Calendar, but the repository does not call its API.
