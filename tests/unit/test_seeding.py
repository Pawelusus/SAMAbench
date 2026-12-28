import numpy as np

from samabench.runner.seeding import role_streams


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
