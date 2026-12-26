from pathlib import Path

import samabench

PACKAGE = Path(samabench.__file__).parent


def test_only_the_spaces_know_the_continuous_space() -> None:
    """Every other component has to work with any kind of search space."""
    modules = [
        path
        for path in PACKAGE.rglob("*.py")
        if path.relative_to(PACKAGE).parts[0] != "spaces"
    ]
    assert modules
    for path in modules:
        assert "ContinuousSpace" not in path.read_text(encoding="utf-8"), path
