"""Tests for the LLM processor (src/llm_processor.py)."""

import asyncio

from livekit.agents import APIConnectOptions, ModelSettings
from livekit.agents.llm.chat_context import ChatMessage

from config.scenario import load_scenario
from src import llm_processor
from src.conversation_manager import ConversationContext
from src.livekit_manager import record_spoken_assistant


class FakeLLMStream:
    """Async context manager that streams fake response chunks."""

    def __init__(self, chunks: list[str]) -> None:
        """Store the chunks to yield from the fake model response."""
        self.chunks = chunks

    async def __aenter__(self) -> "FakeLLMStream":
        """Return this fake stream from its asynchronous context manager."""
        return self

    async def __aexit__(self, *args: object) -> None:
        """Close the fake response stream."""

    def __aiter__(self):
        """Yield the fake response chunks in order."""

        async def chunks():
            """Yield each configured string chunk."""
            for chunk in self.chunks:
                yield chunk

        return chunks()


class FakeLLM:
    """Fake LLM that records the full conversation context it receives."""

    def __init__(self, reply: str) -> None:
        """Configure one response and an empty list of captured requests."""
        self.reply = reply
        self.received_contexts = []

    def chat(self, *, chat_ctx, **kwargs: object) -> FakeLLMStream:
        """Capture messages from the request and return one fake reply chunk."""
        del kwargs
        self.received_contexts.append(
            [(message.role, message.raw_text_content) for message in chat_ctx.messages()]
        )
        return FakeLLMStream([self.reply])


def test_build_llm_uses_scenario_limits(monkeypatch) -> None:
    """Sarvam LLM receives its model, temperature and token limit from scenario YAML."""
    captured: dict[str, object] = {}

    def fake_llm(**kwargs: object) -> object:
        """Capture Sarvam LLM options without making an API request."""
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(llm_processor.sarvam, "LLM", fake_llm)
    scenario = load_scenario("presale")

    llm_processor.build_llm(scenario)

    assert captured == {
        "model": "sarvam-105b-conversations",
        "temperature": 0.3,
        "max_tokens": 150,
    }


def test_fake_llm_gets_earlier_turns_and_reply_is_saved_once() -> None:
    """A reply request carries earlier turns and only the spoken answer is saved once."""
    context = ConversationContext(conversation_id="llm-call")
    context.add_user_turn("Our internal project name is Blue Folder.")
    context.add_assistant_turn("I will remember that.")
    context.add_user_turn("What is our internal project name?")
    fake_llm = FakeLLM("Your internal project name is Blue Folder.")
    agent = llm_processor.PresaleAgent(context, load_scenario("presale"), fake_llm)

    async def collect_reply() -> list[str]:
        """Collect one fake streamed response using the agent's seeded chat context."""
        return [
            chunk
            async for chunk in agent._chat_stream(
                agent.chat_ctx,
                [],
                ModelSettings(),
                APIConnectOptions(),
            )
        ]

    chunks = asyncio.run(collect_reply())
    assert chunks == ["Your internal project name is Blue Folder."]
    assert fake_llm.received_contexts == [
        [
            ("user", "Our internal project name is Blue Folder."),
            ("assistant", "I will remember that."),
            ("user", "What is our internal project name?"),
        ]
    ]

    spoken_item = ChatMessage(
        id="reply-1",
        role="assistant",
        content=[chunks[0]],
    )
    seen_items: set[str] = set()
    assert record_spoken_assistant(context, spoken_item, seen_items)
    assert not record_spoken_assistant(context, spoken_item, seen_items)
    assert context.conversation_history[-1]["content"] == chunks[0]


def test_hindi_prompt_pins_reply_to_devanagari_and_polite_register() -> None:
    """Hindi startup instructions keep replies in Devanagari and use aap and feminine verbs."""
    context = ConversationContext(conversation_id="hindi-call", current_language="hi")
    agent = llm_processor.PresaleAgent(
        context,
        load_scenario("presale"),
        FakeLLM("नमस्ते।"),
        reply_language="hi",
    )

    instructions = str(agent.instructions)
    assert "Reply only in Hindi written in Devanagari" in instructions
    assert "calendar, demo, and team in English" in instructions
    assert "aap (आप)" in instructions
    assert "feminine verbs" in instructions
