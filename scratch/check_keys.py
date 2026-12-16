"""Send one tiny request to each service and print OK or the error. Never prints a key."""

import asyncio
import json
import os
import urllib.error
import urllib.request

from dotenv import load_dotenv
from livekit import api

SECRET_VARS = ("LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "SARVAM_API_KEY", "BACKUP_LLM_API_KEY")


def scrub(text: str) -> str:
    """Remove any secret value from text and squash it onto one short line."""
    text = " ".join(text.split())
    for name in SECRET_VARS:
        value = os.environ.get(name)
        if value:
            text = text.replace(value, "***")
    return text[:300]


def http_json(url: str, headers: dict[str, str], body: dict | None = None) -> None:
    """Send a GET (or a POST when body is given) and raise RuntimeError on a non-2xx reply."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url, data=data, headers={**headers, "Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            resp.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')}") from None


async def check_livekit() -> None:
    """List rooms on the LiveKit project, which needs a valid URL, key and secret."""
    async with api.LiveKitAPI(
        url=os.environ["LIVEKIT_URL"],
        api_key=os.environ["LIVEKIT_API_KEY"],
        api_secret=os.environ["LIVEKIT_API_SECRET"],
    ) as lk:
        await lk.room.list_rooms(api.ListRoomsRequest())


def check_sarvam() -> None:
    """Ask the Sarvam LLM for a five-token reply on the same /v1 endpoint the plugin uses."""
    http_json(
        "https://api.sarvam.ai/v1/chat/completions",
        {"api-subscription-key": os.environ["SARVAM_API_KEY"]},
        {
            "model": "sarvam-105b-conversations",
            "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 5,
        },
    )


def check_gemini() -> None:
    """List one Gemini model. The key goes in a header, never in the URL."""
    http_json(
        "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1",
        {"x-goog-api-key": os.environ["BACKUP_LLM_API_KEY"]},
    )


def run(name: str, needed: tuple[str, ...], check) -> bool:
    """Run one check and print a single result line. Returns True on success."""
    missing = [v for v in needed if not os.environ.get(v)]
    if missing:
        print(f"{name:<8} MISSING {', '.join(missing)} in .env")
        return False
    try:
        result = check()
        if asyncio.iscoroutine(result):
            asyncio.run(result)
    except Exception as e:  # noqa: BLE001 - any failure is the answer we want to print
        print(f"{name:<8} ERROR {type(e).__name__}: {scrub(str(e))}")
        return False
    print(f"{name:<8} OK")
    return True


def main() -> None:
    """Load .env from the repo root and run every check."""
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    results = [
        run("LiveKit", ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"), check_livekit),
        run("Sarvam", ("SARVAM_API_KEY",), check_sarvam),
        run("Gemini", ("BACKUP_LLM_API_KEY",), check_gemini),
    ]
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
