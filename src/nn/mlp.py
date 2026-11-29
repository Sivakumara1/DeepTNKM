"""A small, from-scratch JAX implementation of a three-layer MLP.

The network has three affine (linear) layers:

    h1 = ReLU(x W1 + b1)
    h2 = ReLU(h1 W2 + b2)
    logits = h2 W3 + b3

For a batch X, shapes are:
    X:  (batch_size, input_size)
    W:  (input_size, output_size)
    b:  (output_size,)
    logits: (batch_size, num_classes)

The loss for classification is mean cross-entropy:
    p = softmax(logits)
    L = -mean(sum(y_one_hot * log(p), axis=-1))

All network functions operate on plain JAX pytrees (tuples and arrays). This
allows JAX's jit, vmap, grad, and optax transformations to handle them directly.
"""

from __future__ import annotations

from dataclasses import dataclass
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array, PRNGKeyArray


@dataclass(frozen=True)
class MLPConfig:
    """Architecture and initialization settings for the MLP."""

    input_size: int
    hidden_size: int
    num_classes: int

    def __post_init__(self) -> None:
        for name, value in (
            ("input_size", self.input_size),
            ("hidden_size", self.hidden_size),
            ("num_classes", self.num_classes),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")


Params = tuple[
    tuple[jax.Array, jax.Array],
    tuple[jax.Array, jax.Array],
    tuple[jax.Array, jax.Array],
]


def initialize_mlp(
    key: PRNGKeyArray,
    config: MLPConfig,
) -> Params:
    """Initialize all weights and biases with He-normal initialization.

    For ReLU layers, He normal draws W ~ Normal(0, sqrt(2 / fan_in)).
    This keeps the variance of activations more stable across layers.
    """
    k1, k2, k3 = jax.random.split(key, 3)
    w1 = jax.random.normal(k1, (config.input_size, config.hidden_size))
    w1 = w1 * jnp.sqrt(2.0 / config.input_size)

    w2 = jax.random.normal(k2, (config.hidden_size, config.hidden_size))
    w2 = w2 * jnp.sqrt(2.0 / config.hidden_size)

    w3 = jax.random.normal(k3, (config.hidden_size, config.num_classes))
    w3 = w3 * jnp.sqrt(2.0 / config.hidden_size)

    b1 = jnp.zeros((config.hidden_size,), dtype=jnp.float32)
    b2 = jnp.zeros((config.hidden_size,), dtype=jnp.float32)
    b3 = jnp.zeros((config.num_classes,), dtype=jnp.float32)

    return ((w1, b1), (w2, b2), (w3, b3))


def mlp_forward(
    params: Params,
    x: Float[Array, "batch input"],
) -> Float[Array, "batch classes"]:
    """Run a batch through the three affine layers.

    Shape change:
        x -> (batch, input_size)
        h1 -> (batch, hidden_size)
        h2 -> (batch, hidden_size)
        logits -> (batch, num_classes)
    """
    (w1, b1), (w2, b2), (w3, b3) = params

    h1 = jax.nn.relu(x @ w1 + b1)
    h2 = jax.nn.relu(h1 @ w2 + b2)
    logits = h2 @ w3 + b3
    return logits


def cross_entropy_loss(
    params: Params,
    x: Float[Array, "batch input"],
    labels: jax.Array,
) -> jax.Array:
    """Mean softmax cross-entropy for integer class labels."""
    logits = mlp_forward(params, x)
    log_probabilities = jax.nn.log_softmax(logits, axis=-1)
    losses = -jnp.take_along_axis(
        log_probabilities,
        labels[:, None],
        axis=-1,
    ).squeeze(-1)
    return jnp.mean(losses)


def accuracy(
    params: Params,
    x: Float[Array, "batch input"],
    labels: jax.Array,
) -> jax.Array:
    """Return the fraction of examples whose predicted class is correct."""
    predictions = jnp.argmax(mlp_forward(params, x), axis=-1)
    return jnp.mean(predictions == labels)
