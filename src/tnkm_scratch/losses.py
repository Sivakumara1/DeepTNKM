"""Loss functions for from-scratch TNKM function approximation."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


def mse_loss(
    predictions: Float[Array, "batch"],
    targets: Float[Array, "batch"],
) -> jax.Array:
    """Mean squared error: L = (1/B) sum_b (f(x_b)-y_b)^2."""
    return jnp.mean(jnp.square(predictions - targets))


def binary_cross_entropy(
    logits: Float[Array, "batch"],
    targets: Float[Array, "batch"],
) -> jax.Array:
    """Numerically stable sigmoid cross-entropy for logits."""
    targets = jnp.clip(targets, 0.0, 1.0)
    return jnp.mean(jnp.maximum(logits, 0.0) - logits * targets + jnp.log1p(jnp.exp(-jnp.abs(logits))))
