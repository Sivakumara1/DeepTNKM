"""Synthetic function-approximation data for the external tnkm implementation."""

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


def make_spiral_function(
    key: jax.Array,
    num_samples: int = 400,
    noise: float = 0.05,
) -> tuple[Float[Array, "N 2"], Float[Array, "N"]]:
    """Generate the same type of 2D spiral-coordinate function as the scratch TNKM."""
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    key_r, key_angle, key_noise = jax.random.split(key, 3)
    radius = jnp.sqrt(jax.random.uniform(key_r, (num_samples,), dtype=jnp.float32))
    angle = jax.random.uniform(
        key_angle,
        (num_samples,),
        minval=0.0,
        maxval=4.0 * jnp.pi,
        dtype=jnp.float32,
    )
    X = jnp.stack((radius * jnp.cos(angle), radius * jnp.sin(angle)), axis=-1)
    y = jnp.sin(3.0 * angle) * radius + jnp.cos(2.0 * jnp.pi * radius)
    y = y + noise * jax.random.normal(key_noise, (num_samples,), dtype=jnp.float32)
    return X, y
