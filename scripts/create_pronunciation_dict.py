r"""Create or update the Sarvam pronunciation dictionary from config/pronunciation.yaml (Phase 30).

Usage: .venv\Scripts\python.exe -m scripts.create_pronunciation_dict

With dict_id empty in the YAML, this creates a new dictionary and prints its id; put that id in
dict_id. With dict_id set, it uploads the entries to the same dictionary, so the id stays the same.
Sarvam allows 10 dictionaries per account, so create one only once.

Calls (Sarvam docs, Pronunciation Dictionary API): POST or PUT
https://api.sarvam.ai/text-to-speech/pronunciation-dictionary with the api-subscription-key
header and the JSON file as the multipart field "file", sent as application/json.
"""

import asyncio
import json

import aiohttp

from config.pronunciation import load_pronunciation
from config.settings import load_settings

DICTIONARY_URL = "https://api.sarvam.ai/text-to-speech/pronunciation-dictionary"


def dictionary_form(payload: dict[str, object]) -> aiohttp.FormData:
    """The multipart body: the dictionary as a JSON file, typed application/json."""
    form = aiohttp.FormData()
    form.add_field(
        "file",
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        filename="pronunciation.json",
        content_type="application/json",
    )
    return form


async def upload(api_key: str, payload: dict[str, object], dict_id: str | None) -> str:
    """Create the dictionary, or update dict_id, and return the dictionary id Sarvam gives."""
    headers = {"api-subscription-key": api_key}
    async with aiohttp.ClientSession() as session:
        if dict_id is None:
            request = session.post(DICTIONARY_URL, data=dictionary_form(payload), headers=headers)
        else:
            request = session.put(
                DICTIONARY_URL,
                params={"dict_id": dict_id},
                data=dictionary_form(payload),
                headers=headers,
            )
        async with request as response:
            body = await response.text()
            if response.status >= 400:
                raise SystemExit(f"Sarvam refused the dictionary: HTTP {response.status} {body}")
            return str(json.loads(body)["dictionary_id"])


def main() -> None:
    """Upload the YAML entries and print the dictionary id."""
    config = load_pronunciation()
    api_key = load_settings().sarvam_api_key.get_secret_value()
    counts = ", ".join(f"{code} {len(words)}" for code, words in config.pronunciations.items())
    dictionary_id = asyncio.run(upload(api_key, config.sarvam_payload(), config.dict_id))
    if config.dict_id is None:
        print(f"Created pronunciation dictionary {dictionary_id} ({counts} entries).")
        print(f"Put it in config/pronunciation.yaml: dict_id: {dictionary_id}")
    else:
        print(f"Updated pronunciation dictionary {dictionary_id} ({counts} entries).")


if __name__ == "__main__":
    main()
