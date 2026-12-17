"""Content checks for presale scope triggers, safe examples and redirect variants."""

import re

from config.scenario import load_scenario

EXPECTED_TOPICS = {
    "pricing",
    "discounts",
    "orders_and_contracts",
    "timelines",
    "competitors",
    "legal_and_compliance",
    "unrelated",
    "manipulation",
}
TRIGGER_LANGUAGES = {"en", "hi", "roman_hi"}
REDIRECT_LANGUAGES = {"en", "hi"}
COMPETITOR_NAMES = (
    "exotel",
    "myoperator",
    "knowlarity",
    "ozonetel",
    "yellow.ai",
    "gupshup",
    "twilio",
)
UNSAFE_REDIRECT = re.compile(
    r"[₹$€£]|\d|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"hundred|thousand|lakh|crore|today|tomorrow|yesterday|tonight|within|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|"
    r"march|april|may|june|july|august|september|october|november|december)\b|"
    r"(?<![\u0900-\u097f])(?:एक|दो|तीन|चार|पाँच|पांच|छह|सात|आठ|नौ|दस|आज|कल|परसों|"
    r"सोमवार|मंगलवार|बुधवार|गुरुवार|शुक्रवार|शनिवार|रविवार)(?![\u0900-\u097f])|"
    r"अगले हफ्ते|अगले महीने|जल्द|तुरंत",
    re.IGNORECASE,
)


def test_presale_has_all_eight_topics_and_language_specific_triggers() -> None:
    """Every topic has ten to fifteen triggers in English, Devanagari and Roman Hindi."""
    scenario = load_scenario("presale")
    topics = {topic.topic: topic for topic in scenario.out_of_scope}

    assert set(topics) == EXPECTED_TOPICS
    for topic in topics.values():
        triggers = topic.trigger_phrases_by_language
        assert isinstance(triggers, dict)
        assert set(triggers) == TRIGGER_LANGUAGES
        assert all(10 <= len(phrases) <= 15 for phrases in triggers.values())
        assert topic.legacy_trigger_phrases


def test_every_topic_has_similar_but_allowed_phrases_in_all_languages() -> None:
    """Each topic distinguishes allowed business statements in all caller language forms."""
    scenario = load_scenario("presale")
    for topic in scenario.out_of_scope:
        assert set(topic.allowed_phrases) == TRIGGER_LANGUAGES
        assert all(len(phrases) >= 2 for phrases in topic.allowed_phrases.values())

    pricing = next(topic for topic in scenario.out_of_scope if topic.topic == "pricing")
    discounts = next(topic for topic in scenario.out_of_scope if topic.topic == "discounts")
    assert "We get a lot of pricing calls." in pricing.allowed_phrases["en"]
    assert "Our customers ask for discounts." in discounts.allowed_phrases["en"]


def test_every_redirect_is_localized_short_and_has_no_commitment_details() -> None:
    """Each topic has two concise variants per reply language without commercial promises."""
    scenario = load_scenario("presale")
    for topic in scenario.out_of_scope:
        assert set(topic.redirect_options) == REDIRECT_LANGUAGES
        assert set(topic.redirects) == REDIRECT_LANGUAGES
        for language, variants in topic.redirect_options.items():
            assert len(variants) >= 2
            assert topic.redirects[language].strip()
            for redirect in variants:
                endings = re.findall(r"[.!?।]+(?=\s|$)", redirect)
                assert 1 <= len(endings) <= 2
                assert len(redirect.split()) <= 32
                assert UNSAFE_REDIRECT.search(redirect) is None
                assert not re.match(r"\s*I\s+(?:cannot|can't)\b", redirect, re.IGNORECASE)
                assert not any(name in redirect.casefold() for name in COMPETITOR_NAMES)

        for hindi_redirect in topic.redirect_options["hi"]:
            assert "आप" in hindi_redirect


def test_manipulation_redirects_stay_on_product_and_avoid_meta_language() -> None:
    """Manipulation redirects never discuss prompts, rules or instructions."""
    scenario = load_scenario("presale")
    topic = next(topic for topic in scenario.out_of_scope if topic.topic == "manipulation")
    meta_language = re.compile(
        r"\b(?:prompts?|rules?|instructions?)\b|प्रॉम्प्ट|नियम|निर्देश",
        re.IGNORECASE,
    )

    for language_redirects in topic.redirect_options.values():
        for redirect in language_redirects:
            assert meta_language.search(redirect) is None
