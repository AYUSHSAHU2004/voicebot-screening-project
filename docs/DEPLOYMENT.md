# Deployment

## Local worker

Follow [Setup](SETUP.md), fill in `.env`, and start the worker from the repository root.

Windows:

```powershell
.venv\Scripts\python.exe -m src.main start
```

macOS and Linux:

```sh
.venv/bin/python -m src.main start
```

The worker connects to the LiveKit project in `LIVEKIT_URL`. Start a test session in that same
project's **Agents → callsathi → Console** page. Keep the terminal open. Stop the worker with
Ctrl+C; LiveKit is configured to drain active calls before stopping.

## Docker

Create `.env` from `.env.example` and set the required credentials. From the project root:

```sh
docker compose up --build -d
docker compose logs -f callsathi
```

`docker-compose.yml` passes `.env` at runtime. The image does not include it. The service runs as a
non-root user. Named volumes keep `/app/logs` and `/app/data` across container replacement. The
SQLite database path is `/app/data/callsathi.sqlite3` inside the container.

Stop the service without deleting its data:

```sh
docker compose stop
```

`docker compose down` removes the container and network but leaves named volumes. Do not use
`docker compose down -v` when you need the records; `-v` deletes those volumes. Back up the named
volumes before removing them or the Docker host.

On SIGTERM, the worker stops taking new jobs and drains current jobs for up to 90 seconds. LiveKit
gets 30 seconds for job-process cleanup. Compose waits up to 150 seconds before it force-stops the
container.

The Docker image is Python 3.12 slim and installs the exact direct runtime pins in
`requirements-docker.txt`. `requirements.txt` also includes tests and dataset tools; it is not
installed in the runtime image.

## Cloud hosting

The agent is not deployed to a cloud host by this repository. LiveKit Cloud supplies the room and
agent-control service, but the CallSathi worker must still run on this computer or on a separate
host. Phase 41's hosted deployment has not been completed.

For a hosted worker, run the Docker Compose service on a VM or container host that can keep an
outbound connection to LiveKit and the service APIs. Provide the same environment variables through
the host's secret store. Mount persistent storage for `/app/logs` and `/app/data`; do not put keys in
the image. Verify a call and its saved records after a host restart. Add monitoring and backups
before using it for real callers.

There is no checked-in cloud manifest, hosted endpoint, automatic database backup, phone-number
connection, or Google Calendar API deployment.
