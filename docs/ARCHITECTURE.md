# Architecture

To be written. See README.md for setup steps so far.

## Speech input and turn boundaries

Sarvam `STTRealtime` (`saaras:v4`) runs with its fast stream profile and server-side VAD/endpointing.
The LiveKit session uses `vad=None` and `turn_detection="stt"`, so Sarvam's server-side speech
boundaries provide the voice activity detection required by the project. Interim transcripts are
logged at debug level; only nonempty, unique final transcripts are stored as caller turns. This phase
does not generate an assistant reply.
