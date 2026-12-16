"""Entry point: validate scenario configuration before starting the agent worker."""

from config.scenario import load_scenario


def main() -> None:
    """Load scenario configuration so invalid startup settings stop the application."""
    load_scenario()


if __name__ == "__main__":
    main()
