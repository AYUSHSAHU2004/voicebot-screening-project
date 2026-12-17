"""Seed the configured SQLite database with upcoming weekday meeting slots."""

from pathlib import Path

from config.scenario import load_scenario
from src.booking import seed_weekday_slots


def main() -> None:
    """Fill the selected scenario's database with its next 14 days of IST slots."""
    scenario = load_scenario()
    if scenario.booking is None:
        raise SystemExit(f"Scenario {scenario.scenario!r} has no booking configuration")
    root = Path(__file__).resolve().parents[1]
    database_path = root / scenario.booking.database_path
    inserted = seed_weekday_slots(
        database_path,
        horizon_days=scenario.booking.horizon_days,
        slot_duration_minutes=scenario.booking.slot_duration_minutes,
    )
    print(f"Added {inserted} slots to {database_path}")


if __name__ == "__main__":
    main()
