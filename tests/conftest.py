"""Shared pytest setup: tests marked `live` are skipped unless --run-live is given."""

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the --run-live option."""
    parser.addoption(
        "--run-live",
        action="store_true",
        default=False,
        help="also run tests marked live (real API calls, costs credits)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip every test marked live unless --run-live was passed."""
    if config.getoption("--run-live"):
        return
    skip_live = pytest.mark.skip(reason="live test: run with --run-live")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)
