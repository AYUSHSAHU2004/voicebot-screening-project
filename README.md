# CallSathi voice agent

CallSathi is a sample presale voice agent for business callers. It speaks English and Hindi. It can
ask about a caller's business, answer configured product questions, collect lead details, and book a
follow-up slot in a local SQLite database. Calls use LiveKit rooms. Sarvam provides speech
recognition, the main language model, and speech output.

## Start in Docker

Install Docker Desktop or Docker Engine. Copy `.env.example` to `.env` and fill in the LiveKit and
Sarvam credentials. Keep `.env` private. The two start commands are:

```powershell
docker compose up --build -d
docker compose logs -f callsathi
```

## Talk to the agent

Open the LiveKit Cloud project whose URL is in `LIVEKIT_URL`. Go to **Agents**, choose `callsathi`,
open its console, and start a session. Allow microphone access and speak normally. The browser and
the agent must use the same LiveKit project. The public KITT playground is a separate demo project.

The agent greets in the language selected by `START_LANGUAGE`. It can switch between English and
Hindi when the caller asks or the transcript clearly changes language. Hindi replies use Devanagari
and `aap`.

## Scenarios

`SCENARIO` selects a YAML file in `config/scenarios/` and defaults to `presale`. For a local
Python run, set `SCENARIO` in the shell before starting the worker. Docker Compose reads it from
`.env` if you add it there.

- `presale` is the scenario that was built and tested. All voice tests, measurements and the demo
  use it.
- `sales` (callers ready to buy: confirm requirements, book a sales call, never take payment) and
  `marketing` (campaign callers: learn their interest, offer a demo, no offers or promised results)
  are submitted as configuration. They share presale's product facts, voices and call handling,
  load through the same loader, and answer a greeting in text mode in offline tests. They have
  not been tested by voice or against a live model.

## Results

The current measurements and their sample sizes are in [docs/METRICS.md](docs/METRICS.md).

| Check | Current result | Note |
| --- | --- | --- |
| English speech accuracy | 93.60% (62 clips) | Passes the 92% target |
| Hindi speech accuracy | 82.05% (57 clips) | Below the 85% target |
| Language detection | 100% (119 clips) | Meets the 98% target |
| End-to-end latency | 18/18 replies under 2.5 s | Too few turns for the 100-turn target |
| Offline tests | 682 passed, 6 skipped | Ruff passes |

The accuracy corpus is mostly read speech. English clips use a US accent; noisy clips use synthetic
fan noise. Those scores do not predict phone-call accuracy. The historical scope run predates the
latest scope fixes and is not current-build proof. Phase 35 load and long-call runs are still
pending.

## Limits

- The product is fictional. Its approved facts say it works with Google Calendar, but this
  repository does not call the Google Calendar API. Meeting slots and bookings are stored in
  SQLite.
- The sales and marketing scenarios are configuration only and untested by voice. They reuse the
  presale lead fields, because `save_lead_details` accepts only those field names.
- The agent joins LiveKit rooms. Phone-number and PSTN calling are not connected.
- Escalation can offer a sales contact or a booked sales-team meeting. It does not transfer the
  current call to a person. The configured sales contact has no phone number.
- Only English and Hindi are configured.
- The voice accuracy, language-switch, scope, latency and load measurements have the sample limits
  described in `docs/METRICS.md`.

See [docs/SETUP.md](docs/SETUP.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md),
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md), [docs/CONFIGURATION.md](docs/CONFIGURATION.md),
[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md), and [docs/ROADMAP.md](docs/ROADMAP.md).
