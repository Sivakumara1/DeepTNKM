"""Tensor-train contraction and canonicalization utilities."""

from __future__ import annotations

from typing import Iterable, Sequence

import jax
import jax.numpy as jnp
from jax import Array


def rtl_sweep(phi: Array, cores: Sequence[Array]) -> Array:
    """Contract a batch of local feature vectors by a right-to-left sweep.

    ``phi`` has shape ``(batch, D, m)`` and core d has shape
    ``(r_d, m, r_{d+1})``.  The result has shape ``(batch, r_0)``.
    """
    batch = phi.shape[0]
    right = jnp.ones((batch, 1), dtype=phi.dtype)
    last = cores[-1]
    right = jnp.einsum("bm,lm->bl", phi[:, -1, :], last[:, :, 0])
    for d in range(len(cores) - 2, -1, -1):
        right = jnp.einsum("bm,lmr,br->bl", phi[:, d, :], cores[d], right)
    return right


def contract_naive(phi: Array, cores: Sequence[Array]) -> Array:
    """Explicit left-to-right contraction, for tests and diagnostics only."""
    return jax.vmap(lambda p: naive_contract_single(p, cores))(phi)


def scan_sweep(phi: Array, cores: Sequence[Array]) -> Array:
    """JAX scan-based left-to-right contraction backend.

    This implementation is useful for compilation-friendly core sweeps.  The
    right-to-left sweep remains the default memory-efficient implementation.
    """
    def one_sample(sample_features):
        left = jnp.ones((cores[0].shape[0],), dtype=sample_features.dtype)
        for d, core in enumerate(cores):
            ad = jnp.einsum("m,lmr->lr", sample_features[d], core)
            left = jnp.einsum("l,lr->r", left, ad)
        return left

    return jax.vmap(one_sample)(phi)


def naive_contract_single(phi: Array, cores: Sequence[Array]) -> Array:
    """Contract one sample against the TT explicitly through left ranks."""
    left = jnp.ones((1,), dtype=phi.dtype)
    for d, core in enumerate(cores):
        ad = jnp.einsum("m,lmr->lr", phi[d], core)
        left = jnp.einsum("l,lr->r", left, ad)
    return left


def orthogonalize_left(cores: Sequence[Array]) -> tuple[Array, ...]:
    """QR left-canonicalize TT cores.

    For each core, reshape ``(r_left*m, r_right)`` and apply QR.  The R factor
    is absorbed into the next core.  Complexity is O(D m r^3).
    """
    result = [jnp.asarray(core) for core in cores]
    for d in range(len(result) - 1):
        left, m, right = result[d].shape
        matrix = result[d].reshape(left * m, right)
        q, r = jnp.linalg.qr(matrix, mode="reduced")
        result[d] = q.reshape(left, m, right)
        result[d + 1] = jnp.einsum("ab,bmr->amr", r, result[d + 1])
    return tuple(result)


def orthogonalize_right(cores: Sequence[Array]) -> tuple[Array, ...]:
    """QR right-canonicalize TT cores.

    Starting at the right boundary, an R factor is absorbed into the previous
    core.  The routine is reusable by all optimizers.
    """
    result = [jnp.asarray(core) for core in cores]
    for d in range(len(result) - 1, 0, -1):
        left, m, right = result[d].shape
        matrix = result[d].reshape(left, m * right)
        q, r = jnp.linalg.qr(matrix.T, mode="reduced")
        q_matrix = q.T.reshape(left, m, right)
        r_matrix = r
        result[d] = q_matrix
        r_factor = r_matrix
        result[d - 1] = jnp.einsum("lma,ab->lmb", result[d - 1], r_factor.T)
    return tuple(result)


def cp_contraction(phi: Array, factors: Sequence[Array]) -> Array:
    """Placeholder CP-style contraction with the TT-compatible interface."""
    if not factors:
        return jnp.zeros((phi.shape[0], 1), dtype=phi.dtype)
    rank = factors[0].shape[0]
    term = jnp.ones((phi.shape[0], rank), dtype=phi.dtype)
    for d, factor in enumerate(factors):
        term = term * jnp.einsum("bm,rm->br", phi[:, d, :], factor)
    return jnp.sum(term, axis=-1, keepdims=True)
