"""Text-mode tests for the language-preference confirmation flow."""

import asyncio
from types import SimpleNamespace

import pytest
from livekit.agents import APIConnectOptions, ModelSettings

from config.scenario import load_scenario
from src.conversation_manager import ConversationContext
from src.llm_processor import PresaleAgent
from tests.helpers import run_turn


class FakeLLMStream:
    """Async context manager that yields one configured reply."""

    def __init__(self, reply: str) -> None:
        """Save the text returned by the fake model."""
        self.reply = reply

    async def __aenter__(self) -> "FakeLLMStream":
        """Return this fake stream when opened."""
        return self

    async def __aexit__(self, *args: object) -> None:
        """Close the fake response stream."""

    def __aiter__(self):
        """Yield the configured response once."""

        async def chunks():
            """Yield one response string."""
            yield self.reply

        return chunks()


class PreferenceLLM:
    """Fake model that captures prompts and answers the saved caller question."""

    def __init__(self) -> None:
        """Initialize captured request history."""
        self.requests: list[list[tuple[str, str]]] = []

    def chat(self, *, chat_ctx, **kwargs: object) -> FakeLLMStream:
        """Capture request messages and return a language-appropriate response."""
        del kwargs
        messages = [(message.role, message.raw_text_content) for message in chat_ctx.messages()]
        self.requests.append(messages)
        system_text = " ".join(content for role, content in messages if role == "system")
        if "Reply only in Hindi" in system_text:
            reply = "हाँ, CallSathi appointment reminders में मदद कर सकती है।"
        else:
            reply = "Yes, CallSathi can help with appointment reminders."
        return FakeLLMStream(reply)


class FakeTTS:
    """Capture the active language and speaker selected by the agent."""

    def __init__(self) -> None:
        """Start with the English CallSathi voice."""
        self.options = {"target_language_code": "en-IN", "speaker": "simran_en_customer"}
        self.updates: list[dict[str, str]] = []

    def update_options(self, *, target_language_code: str, speaker: str, pace: float) -> None:
        """Update the language and speaker in the same call."""
        self.pace = pace  # apply_language must pass the language's pace too
        update = {"target_language_code": target_language_code, "speaker": speaker}
        self.options = update
        self.updates.append(update)


class FakeTextSession:
    """Text session that runs the agent's actual LLM node without audio or network."""

    def __init__(self, agent: PresaleAgent, context: ConversationContext) -> None:
        """Connect the fake text session to the agent and per-call history."""
        self.agent = agent
        self.context = context
        self.chat_ctx = agent.chat_ctx.copy()
        self.replies: list[str] = []

    async def run(self, *, user_input: str) -> str:
        """Submit one text turn, collect the agent reply, and save both sides."""
        self.chat_ctx.add_message(role="user", content=user_input)
        chunks = [
            chunk
            async for chunk in self.agent.llm_node(
                self.chat_ctx,
                [],
                ModelSettings(),
            )
        ]
        reply = "".join(str(chunk) for chunk in chunks)
        self.context.add_assistant_turn(reply, self.context.current_language)
        self.chat_ctx.add_message(role="assistant", content=reply)
        self.replies.append(reply)
        return reply


def make_text_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[PresaleAgent, ConversationContext, PreferenceLLM, FakeTTS]:
    """Build an offline text agent with a fake TTS handle for language changes."""
    context = ConversationContext(conversation_id="preference-call", current_language="en")
    fake_llm = PreferenceLLM()
    fake_tts = FakeTTS()
    agent = PresaleAgent(context, load_scenario("presale"), fake_llm)
    activity = SimpleNamespace(
        session=SimpleNamespace(
            tts=fake_tts,
            conn_options=SimpleNamespace(llm_conn_options=APIConnectOptions()),
        )
    )
    monkeypatch.setattr(agent, "_get_activity_or_raise", lambda: activity)
    return agent, context, fake_llm, fake_tts


def test_first_hindi_question_asks_once_then_answers_after_preference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The text scenario asks once, switches after the answer, then answers the held question."""
    agent, context, fake_llm, fake_tts = make_text_agent(monkeypatch)
    session = FakeTextSession(agent, context)
    question = "क्या CallSathi appointment reminders में मदद कर सकती है?"
    english_prompt = agent.scenario.languages["en"].language_preference_question

    first_reply = asyncio.run(run_turn(session, agent, question, "hi-IN", 0.96))

    assert first_reply == english_prompt
    assert context.current_language == "en"
    assert context.runtime_state().awaiting_language_preference
    assert context.runtime_state().language_preference_asked
    assert context.conversation_history[0]["language"] == "hi"

    answer_reply = asyncio.run(run_turn(session, agent, "Hindi", "en-IN", 0.95))
    assert answer_reply == "हाँ, CallSathi appointment reminders में मदद कर सकती है।"
    assert context.current_language == "hi"
    assert fake_tts.options == {
        "target_language_code": "hi-IN",
        "speaker": "simran_hi_conversation",
    }
    assert fake_tts.updates == [fake_tts.options]
    follow_up_instruction = next(
        content for role, content in fake_llm.requests[0] if role == "system"
    )
    assert question in follow_up_instruction

    asyncio.run(run_turn(session, agent, "आज हमारी team व्यस्त है।", "hi-IN", 0.97))
    assert session.replies.count(english_prompt) == 1
    assert context.runtime_state().awaiting_language_preference is False
    assert [(turn["role"], turn["language"]) for turn in context.conversation_history] == [
        ("user", "hi"),
        ("assistant", "en"),
        ("user", "en"),
        ("assistant", "hi"),
        ("user", "hi"),
        ("assistant", "hi"),
    ]


def test_unclear_preference_answer_falls_back_without_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unclear answer continues in English and does not repeat the YAML question."""
    agent, context, _fake_llm, _fake_tts = make_text_agent(monkeypatch)
    session = FakeTextSession(agent, context)
    question = "क्या CallSathi appointment reminders में मदद कर सकती है?"
    english_prompt = agent.scenario.languages["en"].language_preference_question

    first_reply = asyncio.run(run_turn(session, agent, question, "hi-IN", 0.96))
    second_reply = asyncio.run(run_turn(session, agent, "maybe later", "en-IN", 0.94))

    assert first_reply == english_prompt
    assert second_reply != english_prompt
    assert session.replies.count(english_prompt) == 1
    assert context.current_language == "en"
    assert context.runtime_state().awaiting_language_preference is False
    assert context.runtime_state().pending_response_instruction is None


@pytest.mark.parametrize("current", ["en", "hi"])
def test_uncertain_detection_speaks_the_current_language_yaml_line(
    monkeypatch: pytest.MonkeyPatch, current: str
) -> None:
    """An ask decision streams the exact preference line configured for the active language."""
    agent, context, _fake_llm, _fake_tts = make_text_agent(monkeypatch)
    if current == "hi":
        agent.apply_language("hi")
    session = FakeTextSession(agent, context)

    reply = asyncio.run(run_turn(session, agent, "Could you help our clinic?", "en-IN", 0.2))

    assert reply == agent.scenario.languages[current].language_preference_question


@pytest.mark.parametrize(
    ("current", "answer", "expected"),
    [
        ("hi", "English", "en"),
        ("en", "Hindi", "hi"),
        ("en", "हिंदी", "hi"),
        ("hi", "अंग्रेज़ी", "en"),
        ("hi", "koi bhi", "hi"),
        ("en", "whichever", "en"),
        ("hi", "maybe", "hi"),
    ],
)
def test_preference_answers_are_accepted_in_either_language(
    monkeypatch: pytest.MonkeyPatch, current: str, answer: str, expected: str
) -> None:
    """English, Hindi, either-language and unclear answers settle without a prompt loop."""
    agent, context, _fake_llm, fake_tts = make_text_agent(monkeypatch)
    if current == "hi":
        agent.apply_language("hi")
    runtime = context.runtime_state()
    runtime.awaiting_language_preference = True
    runtime.language_preference_asked = True

    agent.process_language_turn(answer, "en-IN", 0.99)

    assert context.current_language == expected
    assert runtime.awaiting_language_preference is False
    assert runtime.pending_language_prompt is None
    if expected != current:
        expected_settings = agent.scenario.languages[expected]
        assert fake_tts.options == {
            "target_language_code": expected_settings.code,
            "speaker": expected_settings.voice,
        }
