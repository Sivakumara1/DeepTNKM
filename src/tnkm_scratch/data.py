"""Synthetic function-approximation data for the from-scratch TNKM baseline."""

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


def make_scalar_function(
    key: jax.Array,
    num_samples: int = 400,
    noise: float = 0.05,
) -> tuple[Float[Array, "N 1"], Float[Array, "N"]]:
    """Generate y = sin(2*pi*x) + 0.35*cos(5*pi*x) + noise."""
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    key_sample, key_noise = jax.random.split(key)
    x = jax.random.uniform(
        key_sample,
        (num_samples, 1),
        minval=-1.0,
        maxval=1.0,
        dtype=jnp.float32,
    )
    y = jnp.sin(2.0 * jnp.pi * x[:, 0])
    y = y + 0.35 * jnp.cos(5.0 * jnp.pi * x[:, 0])
    y = y + noise * jax.random.normal(key_noise, (num_samples,), dtype=jnp.float32)
    return x, y


def make_spiral_function(
    key: jax.Array,
    num_samples: int = 400,
    noise: float = 0.05,
) -> tuple[Float[Array, "N 2"], Float[Array, "N"]]:
    """Generate a smooth 2D spiral-coordinate function.

    This uses the same 2D spiral-like input distribution as the NN examples,
    while defining a continuous scalar target for function approximation.
    """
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
    x = jnp.stack((radius * jnp.cos(angle), radius * jnp.sin(angle)), axis=-1)
    y = jnp.sin(3.0 * angle) * radius + jnp.cos(2.0 * jnp.pi * radius)
    y = y + noise * jax.random.normal(key_noise, (num_samples,), dtype=jnp.float32)
    return x, y
