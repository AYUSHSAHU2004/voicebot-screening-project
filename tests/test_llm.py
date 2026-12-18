"""Tests for the LLM processor (src/llm_processor.py)."""

import asyncio
from types import SimpleNamespace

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


def test_presale_agent_uses_yaml_built_system_prompt() -> None:
    """The production agent receives the system prompt built from scenario YAML."""
    scenario = load_scenario("presale")
    agent = llm_processor.PresaleAgent(
        ConversationContext(conversation_id="prompt-call"),
        scenario,
        FakeLLM("Hello."),
    )

    assert agent.instructions == llm_processor.build_system_prompt(scenario)


def test_llm_receives_current_saved_and_missing_lead_fields(monkeypatch) -> None:
    """Each request tells the model which fields are saved and which may be asked next."""
    context = ConversationContext(conversation_id="lead-instruction")
    context.entities_extracted["company"] = "Green Dental"
    scenario = load_scenario("presale")
    fake_llm = FakeLLM("What kind of business do you run?")
    agent = llm_processor.PresaleAgent(context, scenario, fake_llm)
    activity = SimpleNamespace(
        session=SimpleNamespace(conn_options=SimpleNamespace(llm_conn_options=APIConnectOptions()))
    )
    monkeypatch.setattr(agent, "_get_activity_or_raise", lambda: activity)

    async def collect_reply() -> list[str]:
        """Run the agent node once to capture its per-turn lead instructions."""
        return [chunk async for chunk in agent.llm_node(agent.chat_ctx, [], ModelSettings())]

    asyncio.run(collect_reply())

    system_messages = [
        content for role, content in fake_llm.received_contexts[0] if role == "system"
    ]
    assert len(system_messages) == 1
    assert "Saved fields: company" in system_messages[0]
    assert "Missing fields: industry, team_size, calls_per_day" in system_messages[0]
    assert "next suggested field is industry" in system_messages[0]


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
    )

    instructions = agent._language_instruction(context.current_language)
    assert "Reply only in Hindi written in Devanagari" in instructions
    assert "calendar, demo, and team in English" in instructions
    assert "aap" in instructions
    assert "feminine verbs" in instructions


def test_language_cycle_updates_tts_prompt_and_keeps_previous_turns(monkeypatch) -> None:
    """English-Hindi alternation changes each reply voice and preserves prior LLM history."""
    context = ConversationContext(conversation_id="language-cycle", current_language="en")
    context.add_user_turn("Our project is Blue Lotus.", "en")
    context.add_assistant_turn("I will remember Blue Lotus.", "en")
    fake_llm = FakeLLM("I can help with that.")
    scenario = load_scenario("presale")
    agent = llm_processor.PresaleAgent(context, scenario, fake_llm)

    class FakeTTS:
        """Track the active language and speaker as options change."""

        def __init__(self) -> None:
            """Start with the configured English voice."""
            self.target_language_code = "en-IN"
            self.speaker = "simran_en_customer"
            self.updates: list[tuple[str, str]] = []

        def update_options(self, *, target_language_code: str, speaker: str, pace: float) -> None:
            """Atomically record the new language code and paired voice."""
            self.pace = pace  # apply_language must pass the language's pace too
            self.target_language_code = target_language_code
            self.speaker = speaker
            self.updates.append((target_language_code, speaker))

    tts = FakeTTS()
    activity = SimpleNamespace(
        session=SimpleNamespace(
            tts=tts,
            conn_options=SimpleNamespace(llm_conn_options=APIConnectOptions()),
        )
    )
    monkeypatch.setattr(agent, "_get_activity_or_raise", lambda: activity)
    agent.apply_language("en")
    assert context.language_history == []
    assert tts.updates == []

    reply_languages: list[str] = []
    utterances = (
        ("en", "English please", "en-IN", 0.95),
        ("hi", "Hindi please", "en-IN", 0.1),
        ("en", "English please", "hi-IN", 0.1),
        ("hi", "Hindi please", "en-IN", 0.1),
    )
    for language, text, detected_language, confidence in utterances:
        decision = agent.evaluate_language(text, detected_language, confidence)
        if decision.action == "switch" and decision.target_language is not None:
            agent.apply_language(decision.target_language)
        assert context.current_language == language
        language_config = scenario.languages[language]
        assert (tts.target_language_code, tts.speaker) == (
            language_config.code,
            language_config.voice,
        )
        reply_languages.append(language)

        async def collect_reply() -> list[str]:
            """Run one fake request through the agent's language-aware LLM node."""
            return [chunk async for chunk in agent.llm_node(agent.chat_ctx, [], ModelSettings())]

        assert asyncio.run(collect_reply()) == ["I can help with that."]

    instructions_by_reply = [
        [content for role, content in request if role == "system"]
        for request in fake_llm.received_contexts
    ]
    for language, system_messages in zip(reply_languages, instructions_by_reply, strict=True):
        assert len(system_messages) == 1
        if language == "hi":
            assert "Reply only in Hindi written in Devanagari" in system_messages[0]
        else:
            assert "Reply only in English" in system_messages[0]
    for request in fake_llm.received_contexts:
        assert ("user", "Our project is Blue Lotus.") in request
        assert ("assistant", "I will remember Blue Lotus.") in request
    assert tts.updates == [
        ("hi-IN", "simran_hi_conversation"),
        ("en-IN", "simran_en_customer"),
        ("hi-IN", "simran_hi_conversation"),
    ]
    assert [(item["from"], item["to"]) for item in context.language_history] == [
        ("en", "hi"),
        ("hi", "en"),
        ("en", "hi"),
    ]


def test_turn_instruction_comes_after_the_callers_latest_words(monkeypatch) -> None:
    """The reply language rule is the last thing the model reads, not buried before the prompt.

    Bug: it was added with created_at=0, so LiveKit inserted it at index 0, before the system
    prompt and every Hindi fact and example; English calls then got Hindi replies.
    """
    context = ConversationContext(conversation_id="instruction-order", current_language="en")
    scenario = load_scenario("presale")
    fake_llm = FakeLLM("CallSathi automates customer calls.")
    agent = llm_processor.PresaleAgent(context, scenario, fake_llm)
    activity = SimpleNamespace(
        session=SimpleNamespace(conn_options=SimpleNamespace(llm_conn_options=APIConnectOptions()))
    )
    monkeypatch.setattr(agent, "_get_activity_or_raise", lambda: activity)
    # As LiveKit builds it for a turn: the agent's instructions first, then the conversation.
    chat_ctx = agent.chat_ctx.copy()
    chat_ctx.add_message(role="system", content=str(agent.instructions))
    chat_ctx.add_message(role="assistant", content="Hello, how can I help?")
    chat_ctx.add_message(role="user", content="Sorry, I don't understand. What is CallSathi?")

    async def collect_reply() -> list[str]:
        """Run the agent node once."""
        return [chunk async for chunk in agent.llm_node(chat_ctx, [], ModelSettings())]

    asyncio.run(collect_reply())

    sent = fake_llm.received_contexts[0]
    assert sent[0] == ("system", str(agent.instructions))
    assert sent[-2] == ("user", "Sorry, I don't understand. What is CallSathi?")
    assert sent[-1][0] == "system"
    assert sent[-1][1].startswith("Reply only in English.")


def test_hindi_turn_instruction_says_how_to_address_the_caller() -> None:
    """Feminine verbs are for Simran only; the caller gets plural verbs, not a guessed gender.

    Bug: the instruction mentioned only feminine verbs for herself, and replies used them for
    the caller too ("क्या आप बताएँगी?").
    """
    context = ConversationContext(conversation_id="hindi-caller-verbs", current_language="hi")
    agent = llm_processor.PresaleAgent(context, load_scenario("presale"), FakeLLM("जी।"))

    instruction = agent._language_instruction("hi")

    assert "feminine verbs only about yourself" in instruction
    assert "plural verbs such as बताइए or बताएँगे for the caller" in instruction
