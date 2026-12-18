r"""Open several real test calls at once, one browser tab per call (Phase 29).

Each tab joins its own new LiveKit room through LiveKit Meet. Its token asks LiveKit to send the
"callsathi" agent to that room, which it needs because the agent is registered with an agent
name (explicit dispatch). Start the agent first with `python -m src.main dev`.

Usage: .venv\Scripts\python.exe -m scripts.open_test_calls [number of calls, default 3]

Nothing from .env is printed: the tabs are opened directly.
"""

import sys
import webbrowser
from datetime import UTC, datetime, timedelta
from urllib.parse import urlencode

from livekit import api

from config.settings import load_settings

AGENT_NAME = "callsathi"
MEET_URL = "https://meet.livekit.io/custom"
TOKEN_LIFETIME = timedelta(hours=1)


def caller_token(api_key: str, api_secret: str, room: str, identity: str) -> str:
    """A one-hour token that joins room as identity and dispatches the CallSathi agent there."""
    return (
        api.AccessToken(api_key, api_secret)
        .with_identity(identity)
        .with_name(identity)
        .with_ttl(TOKEN_LIFETIME)
        .with_grants(api.VideoGrants(room_join=True, room=room))
        .with_room_config(
            api.RoomConfiguration(agents=[api.RoomAgentDispatch(agent_name=AGENT_NAME)])
        )
        .to_jwt()
    )


def call_rooms(count: int, now: datetime | None = None) -> list[str]:
    """Room names for this run, new each time so no old room or record is reused."""
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%d-%H%M%S")
    return [f"test-{stamp}-{number}" for number in range(1, count + 1)]


def main() -> None:
    """Open one LiveKit Meet tab per test call."""
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    if not 1 <= count <= 10:
        raise SystemExit("Give a number of calls from 1 to 10")
    settings = load_settings()
    for number, room in enumerate(call_rooms(count), start=1):
        token = caller_token(
            settings.livekit_api_key.get_secret_value(),
            settings.livekit_api_secret.get_secret_value(),
            room,
            f"caller-{number}",
        )
        webbrowser.open_new_tab(
            f"{MEET_URL}?{urlencode({'liveKitUrl': settings.livekit_url, 'token': token})}"
        )
        print(f"Opened call {number}: room {room}")


if __name__ == "__main__":
    main()
