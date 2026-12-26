import numpy as np
import pytest

from samabench.runner import seeding
from samabench.runner.seeding import ROLES, role_streams


def draws(seed: int, role: str) -> list[float]:
    return [float(x) for x in role_streams(seed)[role].rng.random(5)]


def test_every_role_has_its_own_repeatable_stream() -> None:
    first = {role: draws(7, role) for role in ROLES}
    assert first == {role: draws(7, role) for role in ROLES}
    assert len({tuple(numbers) for numbers in first.values()}) == len(ROLES)
    assert draws(8, "optimizer") != first["optimizer"]


def test_adding_a_role_changes_no_other_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = {role: draws(7, role) for role in ROLES}
    monkeypatch.setattr(seeding, "ROLES", ("new_role", *ROLES))
    assert "new_role" in role_streams(7)
    assert {role: draws(7, role) for role in ROLES} == before


def test_integer_seed_is_the_first_draw_of_the_stream() -> None:
    stream = role_streams(7)["surrogate"]
    sequence = np.random.SeedSequence(7, spawn_key=stream.spawn_key)
    fresh = np.random.default_rng(sequence)
    assert stream.seed == int(fresh.integers(2**31))
    assert stream.rng.random() == fresh.random()


def test_derivation_never_changes() -> None:
    # Another value here means that old configs no longer reproduce their results.
    seeds = {role: stream.seed for role, stream in role_streams(12345).items()}
    assert seeds == {
        "initial_design": 747604520,
        "optimizer": 64187326,
        "strategy": 864828864,
        "surrogate": 695323233,
    }
