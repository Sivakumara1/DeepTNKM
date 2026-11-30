"""Synthetic function benchmarks for DeepTNKM."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array


def sine_function(key: jax.Array, num_samples: int = 400) -> tuple[Array, Array]:
    del key
    x = jnp.linspace(-1.0, 1.0, num_samples)[:, None]
    y = jnp.sin(2.0 * jnp.pi * x[:, 0])
    return x, y


def polynomial_sine_function(
    key: jax.Array,
    num_samples: int = 400,
) -> tuple[Array, Array]:
    del key
    x = jnp.linspace(-1.0, 1.0, num_samples)[:, None]
    y = x[:, 0] ** 3 + jnp.sin(x[:, 0])
    return x, y


def multidimensional_function(
    key: jax.Array,
    num_samples: int = 400,
) -> tuple[Array, Array]:
    x = jax.random.uniform(key, (num_samples, 3), minval=-1.0, maxval=1.0)
    y = jnp.sin(x[:, 0] * x[:, 1]) + x[:, 2] ** 2
    return x, y
