"""Training and tensor-network diagnostics."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array


def tt_ranks(cores: tuple[Array, ...]) -> tuple[int, ...]:
    """Return TT rank vector including both boundary ranks."""
    if not cores:
        return ()
    return (cores[0].shape[0],) + tuple(core.shape[2] for core in cores)


def singular_values(core: Array) -> Array:
    """Flatten a core as a matrix and return singular values."""
    left, m, right = core.shape
    return jnp.linalg.svd(core.reshape(left * m, right), compute_uv=False)


def orthogonality_error(core: Array, direction: str = "left") -> Array:
    """Return ||Q^T Q-I|| for a core in the requested canonical direction."""
    left, m, right = core.shape
    matrix = core.reshape(left * m, right)
    if direction == "right":
        matrix = core.reshape(left, m * right)
        gram = matrix @ matrix.T
        return jnp.linalg.norm(gram - jnp.eye(matrix.shape[0], dtype=matrix.dtype))
    gram = matrix.T @ matrix
    return jnp.linalg.norm(gram - jnp.eye(matrix.shape[1], dtype=matrix.dtype))


def contraction_estimates(D: int, m: int, M: int, rank: int) -> dict[str, int]:
    """Estimate FLOPs and memory for the right-to-left sweep."""
    flops = D * m * rank * rank + M * m * rank
    memory = D * rank * m * rank + D * rank
    return {"flops": flops, "memory_elements": memory}
