"""Small reusable utility functions."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array


def shift_center(cores: tuple[Array, ...], center: int) -> tuple[Array, ...]:
    """Return cores in mixed canonical form with an orthogonality center."""
    from .contractions import orthogonalize_left, orthogonalize_right

    if center < 0 or center >= len(cores):
        raise ValueError("center must index an existing core")
    if center == 0:
        return orthogonalize_right(cores)
    if center == len(cores) - 1:
        return orthogonalize_left(cores)
    left = orthogonalize_left(cores[: center + 1])
    right = orthogonalize_right(cores[center:])
    return left[:-1] + right
