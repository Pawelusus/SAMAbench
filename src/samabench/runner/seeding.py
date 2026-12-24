"""Independent random streams, one per component role."""

import zlib
from dataclasses import dataclass

import numpy as np

ROLES = ("initial_design", "optimizer", "strategy", "surrogate")


@dataclass(frozen=True)
class RoleStream:
    """The random numbers of one role.

    Args:
        rng: The generator the role draws its random numbers from.
        seed: The first number drawn from ``rng``, for libraries that take an integer
            seed instead of a generator.
        spawn_key: What sets this stream apart from those of the other roles. It is
            calculated from the role's name.
    """

    rng: np.random.Generator
    seed: int
    spawn_key: tuple[int, ...]


def role_streams(seed: int) -> dict[str, RoleStream]:
    """Derive every role's stream from the experiment seed.

    A stream depends only on the seed and the role's name, so changing the component of
    one role, or adding a role, leaves the streams of the others as they were.

    Args:
        seed: The experiment seed, 0 or higher.

    Returns:
        The streams by role, one for each name in ``ROLES``.
    """
    return {role: _role_stream(seed, role) for role in ROLES}


def _role_stream(seed: int, role: str) -> RoleStream:
    """Derive the stream of one role.

    Args:
        seed: The experiment seed.
        role: The name of the role.
    """
    spawn_key = (zlib.crc32(role.encode("utf-8")),)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=spawn_key))
    # Drawn first and for every role, so the stream is the same whether it is used or not.
    return RoleStream(rng=rng, seed=int(rng.integers(2**31)), spawn_key=spawn_key)
