"""Tests for approved CallSathi presale facts and the built system prompt."""

import math
import re

from config.scenario import load_scenario
from src.llm_processor import build_system_prompt


def test_presale_yaml_has_ten_to_fifteen_approved_facts() -> None:
    """Each approved fact has a unique ID, topic and both localized statements."""
    scenario = load_scenario("presale")
    facts = scenario.approved_facts

    assert 10 <= len(facts) <= 15
    assert len({fact.id for fact in facts}) == len(facts)
    assert all(fact.id and fact.topic and fact.en and fact.hi for fact in facts)
    text = " ".join(f"{fact.en} {fact.hi}" for fact in facts)
    assert (
        re.search(
            r"\b(?:₹|INR|price|pricing|discount|days?|weeks?|months?|years?)\b|\$|\d", text, re.I
        )
        is None
    )


def test_built_prompt_contains_every_fact_and_prints_its_size() -> None:
    """YAML facts fill the prompt, no placeholder remains, and size is reported."""
    scenario = load_scenario("presale")
    prompt = build_system_prompt(scenario)
    estimated_tokens = math.ceil(len(prompt.encode("utf-8")) / 4)

    assert estimated_tokens < 1500
    assert re.search(r"\{\{[^{}]+\}\}", prompt) is None
    for fact in scenario.approved_facts:
        assert fact.id in prompt
        assert fact.topic in prompt
        assert fact.en in prompt
        assert fact.hi in prompt
    for section in range(1, 9):
        assert f"{section}. " in prompt
    print(f"Built presale prompt: about {estimated_tokens} tokens, {len(prompt)} characters")
