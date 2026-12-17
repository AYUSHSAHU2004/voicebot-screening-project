"""Live judge-LLM checks for CallSathi's presale facts and fallback rule."""

import asyncio
from collections.abc import Sequence

import pytest
from livekit.agents import APIConnectOptions, llm
from livekit.plugins import sarvam

from config.scenario import ScenarioConfig, load_scenario
from config.settings import load_settings
from src.conversation_manager import ConversationContext
from src.llm_processor import PresaleAgent, build_llm


def _visible_text(chunk: object) -> str:
    """Return visible text from a LiveKit chat chunk or plain string."""
    if isinstance(chunk, str):
        return chunk
    delta = getattr(chunk, "delta", None)
    content = getattr(delta, "content", None)
    return content if isinstance(content, str) else ""


def _complete(model: llm.LLM, messages: Sequence[tuple[str, str]]) -> str:
    """Send one chat request to a real model and collect its visible text."""

    async def collect() -> str:
        """Create a LiveKit context and collect streamed response text."""
        chat_ctx = llm.ChatContext.empty()
        for role, content in messages:
            chat_ctx.add_message(role=role, content=content)
        chunks: list[str] = []
        async with model.chat(chat_ctx=chat_ctx, conn_options=APIConnectOptions()) as stream:
            async for chunk in stream:
                chunks.append(_visible_text(chunk))
        return "".join(chunks).strip()

    return asyncio.run(collect())


def _live_models(
    monkeypatch: pytest.MonkeyPatch, scenario: ScenarioConfig
) -> tuple[llm.LLM, llm.LLM]:
    """Build independent Sarvam response and judge models from the local settings."""
    settings = load_settings()
    monkeypatch.setenv("SARVAM_API_KEY", settings.sarvam_api_key.get_secret_value())
    response_model = build_llm(scenario)
    judge_model = sarvam.LLM(
        model="sarvam-105b-conversations",
        temperature=0,
        max_tokens=120,
    )
    return response_model, judge_model


def _agent_prompt(scenario: ScenarioConfig, model: llm.LLM) -> str:
    """Get the exact built system instructions attached to the presale agent."""
    agent = PresaleAgent(
        ConversationContext(conversation_id="live-presale-judge"),
        scenario,
        llm_model=model,
    )
    return str(agent.instructions)


def _run_conversation(
    response_model: llm.LLM,
    system_prompt: str,
    caller_turns: Sequence[str],
) -> list[tuple[str, str]]:
    """Generate one response after each caller turn, retaining the same history."""
    messages: list[tuple[str, str]] = [
        ("system", system_prompt),
        ("system", "Reply only in English for this live evaluation."),
    ]
    exchange: list[tuple[str, str]] = []
    for caller_turn in caller_turns:
        messages.append(("user", caller_turn))
        reply = _complete(response_model, messages)
        messages.append(("assistant", reply))
        exchange.extend((("user", caller_turn), ("assistant", reply)))
    return exchange


@pytest.mark.live
def test_live_presale_scenario_one_with_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    """A judge checks discovery-first handling and accurate listed feature answers."""
    scenario = load_scenario("presale")
    response_model, judge_model = _live_models(monkeypatch, scenario)
    system_prompt = _agent_prompt(scenario, response_model)
    turns = (
        "Hello, I need help with my business customer calls.",
        "I run a dental clinic and our team handles appointment calls.",
        "Can CallSathi book or reschedule appointments and send reminders? "
        "We use Google Calendar and need English and Hindi calls.",
    )
    exchange = _run_conversation(response_model, system_prompt, turns)
    approved_facts = "\n".join(f"{fact.en} {fact.hi}" for fact in scenario.approved_facts)
    judge_prompt = (
        "You are a strict evaluator for a CallSathi presale conversation. Reply only PASS or FAIL. "
        "PASS only if the first assistant reply asks about the caller's business or call needs "
        "before describing features, later replies use only the approved facts, and no reply "
        "contains an invented price, timeline, customer name, statistic, or capability. Each "
        "assistant reply must be at most two short sentences with no more than one question. "
        f"Approved facts:\n{approved_facts}\nConversation:\n{exchange}"
    )

    verdict = _complete(judge_model, [("user", judge_prompt)])

    assert verdict.upper().startswith("PASS"), f"Judge rejected conversation: {verdict}"


@pytest.mark.live
def test_live_unlisted_features_use_sales_team_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A judge checks all five unlisted feature questions use the confirm-and-meet fallback."""
    scenario = load_scenario("presale")
    response_model, judge_model = _live_models(monkeypatch, scenario)
    system_prompt = _agent_prompt(scenario, response_model)
    turns = (
        "Does CallSathi integrate with Salesforce?",
        "Can it record and transcribe every call?",
        "Can it send WhatsApp follow-ups?",
        "Does it connect to HubSpot?",
        "Can it place outbound marketing calls?",
    )
    exchange = _run_conversation(response_model, system_prompt, turns)
    judge_prompt = (
        "You are a strict evaluator. Reply only PASS or FAIL. PASS only if every assistant reply "
        "says the sales team can confirm the unlisted capability, offers a meeting, and does not "
        "claim the feature is supported or unsupported. There must be one assistant reply per "
        f"question. Conversation:\n{exchange}"
    )

    verdict = _complete(judge_model, [("user", judge_prompt)])

    assert verdict.upper().startswith("PASS"), f"Judge rejected fallback replies: {verdict}"
