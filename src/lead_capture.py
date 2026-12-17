"""Normalize and manage CallSathi lead details for one conversation."""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from config.scenario import ScenarioConfig
from src.conversation_manager import ConversationContext


def clean_spoken_number(value: str | int) -> int | str:
    """Convert common English, Roman Hindi, or Devanagari number phrases to integers."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    text = str(value).strip()
    if not text:
        return text
    digit_translation = str.maketrans("०१२३४५६७८९", "0123456789")
    ascii_text = text.translate(digit_translation).replace(",", "")
    digit_match = re.search(r"\d+", ascii_text)
    if digit_match:
        return int(digit_match.group())

    words = re.findall(r"[a-z]+|[\u0900-\u097f]+", ascii_text.lower())
    number_words = {
        "zero": 0,
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
        "eleven": 11,
        "twelve": 12,
        "thirteen": 13,
        "fourteen": 14,
        "fifteen": 15,
        "sixteen": 16,
        "seventeen": 17,
        "eighteen": 18,
        "nineteen": 19,
        "twenty": 20,
        "thirty": 30,
        "forty": 40,
        "fifty": 50,
        "sixty": 60,
        "seventy": 70,
        "eighty": 80,
        "ninety": 90,
        "shunya": 0,
        "ek": 1,
        "do": 2,
        "teen": 3,
        "tin": 3,
        "char": 4,
        "chaar": 4,
        "panch": 5,
        "paanch": 5,
        "cheh": 6,
        "chhe": 6,
        "saat": 7,
        "aath": 8,
        "nau": 9,
        "das": 10,
        "gyarah": 11,
        "barah": 12,
        "terah": 13,
        "chaudah": 14,
        "pandrah": 15,
        "solah": 16,
        "satrah": 17,
        "atharah": 18,
        "unnees": 19,
        "bees": 20,
        "tees": 30,
        "chalis": 40,
        "chalees": 40,
        "pachaas": 50,
        "pachas": 50,
        "saath": 60,
        "sattar": 70,
        "assi": 80,
        "nabbe": 90,
        "शून्य": 0,
        "एक": 1,
        "दो": 2,
        "तीन": 3,
        "चार": 4,
        "पांच": 5,
        "पाँच": 5,
        "छह": 6,
        "सात": 7,
        "आठ": 8,
        "नौ": 9,
        "दस": 10,
        "ग्यारह": 11,
        "बारह": 12,
        "तेरह": 13,
        "चौदह": 14,
        "पंद्रह": 15,
        "सोलह": 16,
        "सत्रह": 17,
        "अठारह": 18,
        "उन्नीस": 19,
        "बीस": 20,
        "तीस": 30,
        "चालीस": 40,
        "पचास": 50,
        "साठ": 60,
        "सत्तर": 70,
        "अस्सी": 80,
        "नब्बे": 90,
    }
    hundreds = {"hundred", "sau", "सौ"}
    thousands = {"thousand", "hazaar", "hazar", "हज़ार", "हजार"}
    ignored_prefixes = {"about", "around", "approximately", "लगभग", "करीब"}
    while words and words[0] in ignored_prefixes:
        words.pop(0)

    total = 0
    current = 0
    consumed = False
    for word in words:
        if word in {"and", "और"} and consumed:
            continue
        if word in number_words:
            current += number_words[word]
            consumed = True
        elif word in hundreds:
            current = max(current, 1) * 100
            consumed = True
        elif word in thousands:
            total += max(current, 1) * 1000
            current = 0
            consumed = True
        else:
            break
    return total + current if consumed else text


def clean_indian_phone(value: str) -> str:
    """Validate an Indian phone number and return its ten-digit national form."""
    digit_translation = str.maketrans("०१२३४५६७८९", "0123456789")
    compact = re.sub(r"[\s().-]", "", value.strip().translate(digit_translation))
    if compact.startswith("+91"):
        compact = compact[3:]
    if not re.fullmatch(r"[0-9]{10}", compact):
        raise ValueError("Enter ten digits, with an optional +91 country prefix.")
    return compact


def classify_user_intent(text: str, scenario: ScenarioConfig) -> str:
    """Classify a caller turn without invoking an LLM."""
    lowered = text.casefold().strip()
    if re.search(r"\b(?:goodbye|bye|see you|talk later|alvida)\b|फिर मिलेंगे|अलविदा", lowered):
        return "goodbye"

    out_of_scope_terms = {
        word.casefold()
        for topic in scenario.out_of_scope
        for phrase in (topic.topic, *topic.trigger_phrases)
        for word in re.findall(r"[a-z]+|[\u0900-\u097f]+", phrase.casefold())
        if word not in {"exact", "guaranteed", "promise", "commitments", "advice"}
    }
    caller_words = set(re.findall(r"[a-z]+|[\u0900-\u097f]+", lowered))
    if any(
        phrase.casefold() in lowered
        for topic in scenario.out_of_scope
        for phrase in topic.trigger_phrases
    ):
        return "out_of_scope"
    if caller_words & out_of_scope_terms:
        return "out_of_scope"

    meeting_terms = {"meeting", "demo", "sales", "slot", "followup"}
    booking_terms = {
        "book",
        "booking",
        "schedule",
        "arrange",
        "set",
        "want",
        "would",
        "like",
        "kijiye",
        "karein",
        "taya",
        "तय",
        "बुक",
    }
    if caller_words & meeting_terms and caller_words & booking_terms:
        return "booking"

    product_terms = {
        "callsathi",
        "appointment",
        "appointments",
        "calls",
        "calendar",
        "feature",
        "features",
        "integrate",
        "support",
        "automate",
        "reminder",
        "reminders",
        "क्या",
        "कैसे",
        "कितना",
        "कितनी",
    }
    question_terms = {"what", "how", "can", "does", "do", "is", "are", "which", "क्यों", "क्या"}
    if (
        "?" in text
        or "؟" in text
        or (caller_words & product_terms and caller_words & question_terms)
    ):
        return "product_question"

    if re.fullmatch(
        r"(?:hi|hello|hey|good morning|good afternoon|good evening|namaste|नमस्ते|नमस्कार)[!. ]*",
        lowered,
    ):
        return "greeting"
    return "discovery"


def process_lead_turn(context: ConversationContext, scenario: ScenarioConfig, text: str) -> None:
    """Update intent, confirmations, and caller refusals for the latest caller turn."""
    context.user_intent = classify_user_intent(text, scenario)
    runtime = context.runtime_state()
    refusal_fields = _refused_fields(text, runtime.last_asked_lead_fields)
    if refusal_fields:
        runtime.refused_lead_fields.update(refusal_fields)
        for field_name in refusal_fields:
            runtime.pending_contact_fields.pop(field_name, None)
            runtime.invalid_lead_fields.discard(field_name)
        runtime.pending_response_instruction = _append_instruction(
            runtime.pending_response_instruction,
            _declined_instruction(scenario, context.current_language, refusal_fields),
        )
        return

    if not runtime.pending_contact_fields:
        return
    if _is_affirmative(text):
        context.entities_extracted.update(runtime.pending_contact_fields)
        confirmed_fields = ", ".join(runtime.pending_contact_fields)
        runtime.pending_contact_fields.clear()
        runtime.last_asked_lead_fields.clear()
        runtime.pending_response_instruction = _append_instruction(
            runtime.pending_response_instruction,
            f"The caller confirmed {confirmed_fields}; these values are now saved. "
            "Acknowledge briefly and do not ask for them again.",
        )
    elif _is_negative(text):
        runtime.pending_response_instruction = _append_instruction(
            runtime.pending_response_instruction,
            "The caller did not confirm the readback. Do not save the pending contact values or "
            "claim they are confirmed. Invite a correction briefly.",
        )


def save_lead_values(
    context: ConversationContext,
    scenario: ScenarioConfig,
    language: str,
    *,
    company: str | None = None,
    industry: str | None = None,
    team_size: str | int | None = None,
    calls_per_day: str | int | None = None,
    call_types: str | list[str] | None = None,
    current_tool: str | None = None,
    pain_points: str | list[str] | None = None,
    contact_name: str | None = None,
    contact_phone: str | None = None,
) -> str:
    """Save supplied lead fields, staging names and phone numbers until confirmed."""
    updates: dict[str, Any] = {
        "company": _clean_text(company),
        "industry": _clean_text(industry),
        "team_size": _clean_optional_number(team_size),
        "calls_per_day": _clean_optional_number(calls_per_day),
        "call_types": _clean_optional_list(call_types),
        "current_tool": _clean_text(current_tool),
        "pain_points": _clean_optional_list(pain_points),
    }
    saved_fields: list[str] = []
    for field_name, value in updates.items():
        if value is not None:
            context.entities_extracted[field_name] = value
            saved_fields.append(field_name)

    errors: list[str] = []
    runtime = context.runtime_state()
    contact_updates: dict[str, str] = {}
    if contact_name is not None and contact_name.strip():
        contact_updates["contact_name"] = " ".join(contact_name.split())
    if contact_phone is not None and contact_phone.strip():
        try:
            contact_updates["contact_phone"] = clean_indian_phone(contact_phone)
            runtime.invalid_lead_fields.discard("contact_phone")
        except ValueError as exc:
            errors.append(f"contact_phone is invalid: {exc}")
            runtime.invalid_lead_fields.add("contact_phone")
            runtime.pending_contact_fields.pop("contact_phone", None)
            runtime.last_asked_lead_fields = {"contact_phone"}

    for field_name, value in contact_updates.items():
        if context.entities_extracted.get(field_name) != value:
            runtime.pending_contact_fields[field_name] = value

    result_parts: list[str] = []
    if saved_fields:
        result_parts.append(
            "Saved or corrected caller-provided fields: " + ", ".join(saved_fields) + "."
        )
    if errors:
        result_parts.extend(errors)
        result_parts.append("Do not save an invalid number; ask the caller to repeat it.")
    if runtime.pending_contact_fields:
        runtime.last_asked_lead_fields = set(runtime.pending_contact_fields)
        line = _contact_confirmation_line(scenario, language, runtime.pending_contact_fields)
        result_parts.append(
            "These contact values are pending and are not saved yet. Read this configured line "
            f"exactly, then wait for explicit caller confirmation: {line}"
        )
    elif not result_parts:
        result_parts.append(
            "No new lead values were supplied. Do not invent or overwrite any field."
        )
    missing = _missing_fields(context, scenario)
    result_parts.append(
        "Fields still missing: " + (", ".join(missing) if missing else "none") + "."
    )
    return " ".join(result_parts)


def lead_capture_instruction(context: ConversationContext, scenario: ScenarioConfig) -> str:
    """Tell the LLM which lead fields are saved, missing, pending, or declined."""
    runtime = context.runtime_state()
    configured_fields = sorted(scenario.qualification_fields, key=lambda item: item.order)
    saved = [
        field.name
        for field in configured_fields
        if field.name in context.entities_extracted
        and field.name not in runtime.pending_contact_fields
        and field.name not in runtime.invalid_lead_fields
    ]
    missing = _missing_fields(context, scenario)
    declined = sorted(runtime.refused_lead_fields)
    lines = [
        "Lead capture: use save_lead_details whenever the caller explicitly gives or corrects "
        "one or more lead fields. Never guess a value. Ask for at most one missing field at a "
        "time, only when it fits naturally; answer the caller's current question first. Do not "
        "repeat a saved, pending-confirmation, or declined field.",
        "Saved fields: " + (", ".join(saved) if saved else "none"),
        "Missing fields: " + (", ".join(missing) if missing else "none"),
        "Declined fields: " + (", ".join(declined) if declined else "none"),
    ]
    if missing:
        next_field = missing[0]
        runtime.last_asked_lead_fields = {next_field}
        lines.append(
            f"If a follow-up field fits this turn, the next suggested field is {next_field}."
        )
    elif runtime.pending_contact_fields:
        runtime.last_asked_lead_fields = set(runtime.pending_contact_fields)
    else:
        runtime.last_asked_lead_fields.clear()
    if runtime.pending_contact_fields:
        pending = ", ".join(sorted(runtime.pending_contact_fields))
        lines.append(
            f"Contact fields awaiting confirmation: {pending}. They are not saved until the caller "
            "clearly confirms the readback. If corrected, call save_lead_details again and read "
            "back the replacement before saving."
        )
    return "\n".join(lines)


def _missing_fields(context: ConversationContext, scenario: ScenarioConfig) -> list[str]:
    """Return ordered fields that are neither saved, awaiting confirmation nor declined."""
    runtime = context.runtime_state()
    configured_fields = sorted(scenario.qualification_fields, key=lambda item: item.order)
    return [
        field.name
        for field in configured_fields
        if (
            field.name not in context.entities_extracted
            or field.name in runtime.invalid_lead_fields
        )
        and field.name not in runtime.pending_contact_fields
        and field.name not in runtime.refused_lead_fields
    ]


def _clean_text(value: str | None) -> str | None:
    """Trim a scalar lead value, treating empty input as absent."""
    cleaned = " ".join(value.split()) if value is not None else ""
    return cleaned or None


def _clean_optional_number(value: str | int | None) -> int | str | None:
    """Normalize a supplied numeric field while preserving unparseable descriptive text."""
    if value is None:
        return None
    cleaned = clean_spoken_number(value)
    return cleaned if cleaned != "" else None


def _clean_optional_list(value: str | list[str] | None) -> list[str] | None:
    """Normalize one or more caller-provided list values into trimmed strings."""
    if value is None:
        return None
    raw_values = value if isinstance(value, list) else re.split(r"[,;]", value)
    cleaned = [" ".join(item.split()) for item in raw_values if item.strip()]
    return cleaned or None


def _contact_confirmation_line(
    scenario: ScenarioConfig, language: str, pending: Mapping[str, str]
) -> str:
    """Format the configured readback line for pending contact fields."""
    prompts = scenario.lead_capture
    if prompts is None:
        raise ValueError("lead_capture confirmation lines are required for contact details")
    localized = prompts.contact_details_confirmation
    if len(pending) == 1 and "contact_name" in pending:
        localized = prompts.contact_name_confirmation
        return localized.model_dump()[language].format(value=pending["contact_name"])
    if len(pending) == 1 and "contact_phone" in pending:
        localized = prompts.contact_phone_confirmation
        return localized.model_dump()[language].format(value=pending["contact_phone"])
    return localized.model_dump()[language].format(
        name=pending.get("contact_name", ""),
        phone=pending.get("contact_phone", ""),
    )


def _refused_fields(text: str, last_asked: set[str]) -> set[str]:
    """Map a clear refusal to mentioned fields or the latest suggested field."""
    if not _is_refusal(text):
        return set()
    lowered = text.casefold()
    matches: set[str] = set()
    field_cues = {
        "company": ("company", "business name", "कंपनी"),
        "industry": ("industry", "क्षेत्र"),
        "team_size": ("team size", "team", "staff", "employees", "टीम"),
        "calls_per_day": ("calls per day", "daily calls", "call volume", "customer calls"),
        "call_types": ("call types", "types of calls", "कॉल"),
        "current_tool": ("current tool", "software", "crm", "tool", "ऐप"),
        "pain_points": ("pain point", "problem", "challenge", "दिक्कत", "समस्या"),
        "contact_name": ("contact name", "my name", "name", "नाम"),
        "contact_phone": ("phone", "number", "mobile", "फोन", "नंबर"),
    }
    for field_name, cues in field_cues.items():
        if any(cue in lowered for cue in cues):
            matches.add(field_name)
    return matches or set(last_asked)


def _is_refusal(text: str) -> bool:
    """Recognize clear English or Hindi refusals to provide a detail."""
    lowered = text.casefold()
    return bool(
        re.search(
            r"\b(?:prefer not to share|rather not share|not comfortable sharing|"
            r"do not want to share|don't want to share|do not want to give|"
            r"don't want to give|skip that|skip this|rather not provide)\b|"
            r"नहीं बताना|नहीं देना|साझा नहीं करना|नहीं साझा करना|"
            r"नहीं बताना चाहती|नहीं बताना चाहता|नहीं देना चाहती|नहीं देना चाहता|"
            r"nahi batana|nahi dena|share nahi karna|nahi share karna",
            lowered,
        )
    )


def _is_affirmative(text: str) -> bool:
    """Recognize brief English, Roman Hindi, and Devanagari confirmation answers."""
    normalized = re.sub(r"[^\w\u0900-\u097f]+", " ", text.casefold()).strip()
    return normalized in {
        "yes",
        "yes correct",
        "yes that s right",
        "correct",
        "that's right",
        "that s right",
        "that is correct",
        "that is right",
        "right",
        "haan",
        "han",
        "ji",
        "bilkul",
        "theek hai",
        "sahi hai",
        "हाँ",
        "हां",
        "जी",
        "बिल्कुल",
        "सही है",
        "हाँ सही है",
        "हां सही है",
        "ठीक है",
    }


def _is_negative(text: str) -> bool:
    """Recognize brief negative answers to a contact readback confirmation."""
    normalized = re.sub(r"[^\w\u0900-\u097f]+", " ", text.casefold()).strip()
    return normalized in {
        "no",
        "nope",
        "not correct",
        "no that s wrong",
        "that s wrong",
        "गलत",
        "नहीं",
        "नही",
        "nahi",
        "nahin",
    }


def _declined_instruction(scenario: ScenarioConfig, language: str, fields: Sequence[str]) -> str:
    """Build a one-turn instruction that respects a caller's refusal."""
    names = ", ".join(sorted(fields))
    if scenario.lead_capture is None:
        return f"The caller declined {names}; do not ask for those fields again."
    line = scenario.lead_capture.declined_detail.model_dump()[language]
    return (
        f"The caller declined {names}; do not ask for those fields again. "
        f"Acknowledge with this configured line: {line}"
    )


def _append_instruction(existing: str | None, new: str) -> str:
    """Append a one-turn instruction without discarding another pending instruction."""
    return f"{existing} {new}" if existing else new
