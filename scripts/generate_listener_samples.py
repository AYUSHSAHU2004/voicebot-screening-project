r"""Record the 20 sample replies for the Phase 30 listening test, with a scoring sheet.

Usage: .venv\Scripts\python.exe -m scripts.generate_listener_samples

Speaks the 10 English and 10 Hindi replies in scripts/speech_samples.yaml exactly as a call does
(text preparation, voice, pace and pronunciation dictionary from the YAML) and writes:
- scratch/output/listener_samples/NN_<en|hi>.wav
- scratch/output/listener_samples/scoring_sheet.csv (opens in Excel or Google Sheets)

A file that already exists is kept, so a second run costs nothing. Delete the folder to record
again after changing the pace, the dictionary or the text rules. About 2,300 characters.
"""

import asyncio
import csv
import sys
from pathlib import Path

import aiohttp

from config.scenario import load_scenario
from config.settings import SettingsError
from scripts.sample_speech import load_samples, speak, use_sarvam_key
from src.speech_text import prepare_for_speech

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "scratch" / "output" / "listener_samples"
LISTENERS = 3


def sample_list(samples: dict[str, list[str]]) -> list[tuple[str, str, str]]:
    """Number every reply: (file stem, language, text), English first."""
    numbered = []
    for language in ("en", "hi"):
        for text in samples[language]:
            numbered.append((f"{len(numbered) + 1:02d}_{language}", language, text))
    return numbered


def scoring_rows(samples: list[tuple[str, str, str]]) -> list[list[object]]:
    """The scoring sheet: one row per reply, then totals, the 5% rule and the accent question.

    Each listener writes the words that sounded wrong (and how they should sound) and how many.
    """
    header: list[object] = ["No", "File", "Language", "What the bot says", "Words"]
    for listener in range(1, LISTENERS + 1):
        header += [f"Listener {listener}: words that sounded wrong", f"Listener {listener}: count"]
    rows = [header]
    for number, (stem, language, text) in enumerate(samples, start=1):
        spoken = prepare_for_speech(text, language)
        rows.append(
            [number, f"{stem}.wav", language, spoken, len(spoken.split())] + ["", ""] * LISTENERS
        )
    last = len(samples) + 1
    count_columns = [chr(ord("G") + 2 * index) for index in range(LISTENERS)]
    totals: list[object] = ["", "", "", "Total", f"=SUM(E2:E{last})"]
    percent: list[object] = ["", "", "", "Words marked wrong (pass: under 5%)", ""]
    accent: list[object] = ["", "", "", "Is the accent clearly Indian? (yes or no)", ""]
    for column in count_columns:
        totals += ["", f"=SUM({column}2:{column}{last})"]
        percent += [
            "",
            f'=IF($E${last + 1}=0,"",ROUND(100*{column}{last + 1}/$E${last + 1},1)&"%")',
        ]
        accent += ["", ""]
    return [*rows, totals, percent, accent]


def write_sheet(path: Path, rows: list[list[object]]) -> None:
    """Write the CSV with a byte-order mark, so Excel shows the Hindi correctly."""
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        csv.writer(file).writerows(rows)


async def record(samples: list[tuple[str, str, str]]) -> int:
    """Synthesize every reply that has no WAV yet; return how many characters were sent."""
    scenario = load_scenario()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    characters = 0
    async with aiohttp.ClientSession() as http_session:
        for stem, language, text in samples:
            path = OUTPUT_DIR / f"{stem}.wav"
            if path.exists():
                print(f"Kept {path.relative_to(ROOT)}")
                continue
            spoken, frame = await speak(text, language, scenario, http_session)
            partial = path.with_suffix(".part")
            partial.write_bytes(frame.to_wav_bytes())
            partial.replace(path)
            characters += len(spoken)
            print(f"Wrote {path.relative_to(ROOT)} ({frame.duration:.1f} s)")
    return characters


def main() -> int:
    """Record the samples and write the scoring sheet."""
    samples = sample_list(load_samples())
    try:
        use_sarvam_key()
        characters = asyncio.run(record(samples))
    except SettingsError as exc:
        print(exc, file=sys.stderr)
        return 1
    sheet = OUTPUT_DIR / "scoring_sheet.csv"
    write_sheet(sheet, scoring_rows(samples))
    print(f"Wrote {sheet.relative_to(ROOT)}. Characters sent: {characters}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
