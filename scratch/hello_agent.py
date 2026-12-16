"""Smallest spoken agent on the CallSathi stack, English only.

Run: python scratch/hello_agent.py console

Each reply's e2e_latency (caller stops speaking -> agent starts speaking) is appended to
scratch/output/latency.txt.
"""

import os
from datetime import datetime

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    ConversationItemAddedEvent,
    JobContext,
    cli,
    llm,
)
from livekit.plugins import sarvam

HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(HERE, "..", ".env"))


def save_latency(event: ConversationItemAddedEvent, path: str) -> None:
    """Append one line per agent reply that has an e2e_latency (the greeting has none)."""
    item = event.item
    if not isinstance(item, llm.ChatMessage) or item.role != "assistant":
        return
    e2e = item.metrics.get("e2e_latency")
    if e2e is None:
        return
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')}\te2e_latency={e2e:.3f}s\n")


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    """Start one voice session: Sarvam STT, LLM and TTS, with Sarvam's own end-of-speech."""
    session = AgentSession(
        stt=sarvam.STTRealtime(model="saaras:v4", language="en-IN"),
        llm=sarvam.LLM(model="sarvam-105b-conversations"),
        tts=sarvam.TTS(
            model="bulbul:v4-flash",
            target_language_code="en-IN",
            speaker="shubh_en_narration_gentle",
        ),
        # vad=None stops LiveKit loading a second voice detector; Sarvam STT detects turns.
        vad=None,
        turn_handling={"turn_detection": "stt"},
    )
    out_dir = os.path.join(HERE, "output")
    os.makedirs(out_dir, exist_ok=True)
    latency_path = os.path.join(out_dir, "latency.txt")
    session.on("conversation_item_added", lambda ev: save_latency(ev, latency_path))
    await session.start(
        agent=Agent(
            instructions="You are a friendly assistant. Reply in one or two short sentences."
        ),
        room=ctx.room,
    )
    session.generate_reply(instructions="Greet the caller in one short sentence.")


if __name__ == "__main__":
    cli.run_app(server)
