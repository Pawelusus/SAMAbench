"""Marks each test ``unit`` or ``integration`` from the folder it is in."""

from pathlib import Path

import pytest

TESTS_ROOT = Path(__file__).parent
MARKED_FOLDERS = ("unit", "integration")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        folder = item.path.relative_to(TESTS_ROOT).parts[0]
        if folder in MARKED_FOLDERS:
            item.add_marker(folder)
