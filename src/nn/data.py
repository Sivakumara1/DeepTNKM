"""Small synthetic data generators for MLP demonstrations."""

import jax
import jax.numpy as jnp


def make_spiral(
    key: jax.Array,
    num_classes: int = 3,
    points_per_class: int = 100,
) -> tuple[jax.Array, jax.Array]:
    """Generate an interleaved two-dimensional spiral classification dataset.

    For class c and example i, radius and angle are:
        radius = i / points_per_class
        angle = i * 4π / points_per_class + c * 2π / num_classes
    """
    if num_classes <= 0 or points_per_class <= 0:
        raise ValueError("num_classes and points_per_class must be positive")

    key_shuffle, key_noise = jax.random.split(key)
    indices = jnp.arange(points_per_class, dtype=jnp.float32)
    radius = indices / points_per_class

    inputs = []
    labels = []
    for class_index in range(num_classes):
        angle = (
            4.0 * jnp.pi * radius
            + class_index * 2.0 * jnp.pi / num_classes
        )
        coordinates = jnp.stack((jnp.cos(angle), jnp.sin(angle)), axis=-1)
        x = radius[:, None] * coordinates

        noise = jax.random.normal(
            key_noise,
            x.shape,
            dtype=jnp.float32,
        ) * 0.035
        key_noise, _ = jax.random.split(key_noise)
        inputs.append(x + noise)
        labels.append(jnp.full((points_per_class,), class_index, dtype=jnp.int32))

    x = jnp.concatenate(inputs, axis=0)
    y = jnp.concatenate(labels, axis=0)
    permutation = jax.random.permutation(key_shuffle, x.shape[0])
    return x[permutation], y[permutation]
