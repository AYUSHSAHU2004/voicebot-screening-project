"""Shared helpers for exercising a complete LiveKit turn in offline tests."""

from typing import Any

from livekit.agents import StopResponse

from src.stt_engine import transcript_language


async def run_turn(
    session: Any,
    agent: Any,
    text: str,
    language: str,
    confidence: float | None,
) -> Any:
    """Run the agent's transcript hook before submitting text through AgentSession.run."""
    context = agent.conversation_context
    context.add_user_turn(text, transcript_language(language, context.current_language))
    agent.process_language_turn(text, language, confidence)
    try:
        await agent.handle_user_text(text, session=session)
    except StopResponse:
        return None
    return await session.run(user_input=text)
