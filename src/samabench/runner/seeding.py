"""Independent random streams, one per component role."""

import zlib
from dataclasses import dataclass

import numpy as np

ROLES = ("initial_design", "optimizer", "strategy", "surrogate")


@dataclass(frozen=True)
class RoleStream:
    """The random numbers of one role.

    ``seed`` is for libraries that take an integer seed instead of a generator.
    """

    rng: np.random.Generator
    seed: int
    spawn_key: tuple[int, ...]


def role_streams(seed: int) -> dict[str, RoleStream]:
    """Derive every role's stream from the experiment seed.

    A stream depends only on the seed and the role's name, so changing the component of
    one role, or adding a role, leaves the streams of the others as they were.
    """
    return {role: _role_stream(seed, role) for role in ROLES}


def _role_stream(seed: int, role: str) -> RoleStream:
    spawn_key = (zlib.crc32(role.encode("utf-8")),)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=spawn_key))
    # Drawn first and for every role, so the stream is the same whether it is used or not.
    return RoleStream(rng=rng, seed=int(rng.integers(2**31)), spawn_key=spawn_key)
