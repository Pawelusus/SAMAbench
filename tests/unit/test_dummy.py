from importlib.metadata import version

import pytest

import samabench


@pytest.mark.unit
def test_package_exposes_installed_version() -> None:
    assert samabench.__version__ == version("samabench")
