"""Shared helpers for exercising a complete LiveKit turn in offline tests."""

from typing import Any


async def run_turn(
    session: Any,
    agent: Any,
    text: str,
    language: str,
    confidence: float | None,
) -> Any:
    """Run the agent's transcript hook before submitting text through AgentSession.run."""
    agent.evaluate_language(text, language, confidence)
    return await session.run(user_input=text)
