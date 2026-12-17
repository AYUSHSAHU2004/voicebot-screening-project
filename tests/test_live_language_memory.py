"""Live Sarvam regression for recalling English facts in Hindi after a language switch."""

import asyncio
from types import SimpleNamespace

import pytest
from livekit.agents import APIConnectOptions, ModelSettings

from config.scenario import load_scenario
from config.settings import load_settings
from src.conversation_manager import ConversationContext
from src.llm_processor import PresaleAgent, build_llm


def _visible_text(chunk: object) -> str:
    """Extract caller-visible text from a LiveKit string or chat chunk."""
    if isinstance(chunk, str):
        return chunk
    delta = getattr(chunk, "delta", None)
    content = getattr(delta, "content", None)
    return content if isinstance(content, str) else ""


@pytest.mark.live
def test_five_english_facts_are_recalled_in_hindi(monkeypatch: pytest.MonkeyPatch) -> None:
    """State five facts in English, switch the reply language, and recall each in Hindi."""
    settings = load_settings()
    monkeypatch.setenv("SARVAM_API_KEY", settings.sarvam_api_key.get_secret_value())
    scenario = load_scenario("presale")
    context = ConversationContext(
        conversation_id="live-cross-language-memory", current_language="en"
    )
    facts = (
        "The internal project name is Blue Lotus.",
        "The clinic receives exactly 500 customer calls per day.",
        "The demo is scheduled for Tuesday.",
        "The follow-up contact is Asha.",
        "The clinic is located in Jaipur.",
    )
    for fact in facts:
        context.add_user_turn(fact, "en")
        context.add_assistant_turn("Understood.", "en")
    context.record_language_switch("hi")

    agent = PresaleAgent(context, scenario, llm_model=build_llm(scenario))
    chat_ctx = agent.chat_ctx.copy()
    chat_ctx.add_message(
        role="system",
        content="Preserve the exact names, number, and weekday from the caller's earlier facts.",
        created_at=0,
    )
    activity = SimpleNamespace(
        session=SimpleNamespace(conn_options=SimpleNamespace(llm_conn_options=APIConnectOptions()))
    )
    monkeypatch.setattr(agent, "_get_activity_or_raise", lambda: activity)
    questions = (
        ("हमारे project का नाम क्या है?", "Blue Lotus"),
        ("क्लिनिक में रोज़ कितनी customer calls आती हैं?", "500"),
        ("demo किस दिन तय है?", "Tuesday"),
        ("follow-up contact का नाम क्या है?", "Asha"),
        ("क्लिनिक किस शहर में है?", "Jaipur"),
    )

    async def ask_all_five() -> list[str]:
        """Ask each Hindi question through the live model and preserve one shared history."""
        replies: list[str] = []
        for question, _expected in questions:
            context.add_user_turn(question, "hi")
            chat_ctx.add_message(role="user", content=question)
            chunks = [chunk async for chunk in agent.llm_node(chat_ctx, [], ModelSettings())]
            reply = "".join(_visible_text(chunk) for chunk in chunks)
            replies.append(reply)
            context.add_assistant_turn(reply, "hi")
            chat_ctx.add_message(role="assistant", content=reply)
        return replies

    replies = asyncio.run(ask_all_five())
    assert len(replies) == len(questions)
    for reply, (_question, expected) in zip(replies, questions, strict=True):
        assert expected.casefold() in reply.casefold()
