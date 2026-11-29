"""JIT-compiled training utilities for JAX models."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import optax

from .mlp import Params, accuracy, cross_entropy_loss


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters."""

    learning_rate: float = 1e-2
    num_epochs: int = 300
    batch_size: int = 64

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.num_epochs <= 0:
            raise ValueError("num_epochs must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")


@partial(jax.jit, static_argnames=("optimizer",))
def train_step(
    params: Params,
    opt_state: optax.OptState,
    optimizer: optax.GradientTransformation,
    x: jax.Array,
    labels: jax.Array,
) -> tuple[Params, optax.OptState, jax.Array]:
    """Apply one JAX-transformed gradient descent update.

    grad(L, params) computes the derivative of the loss with respect to every
    weight and bias. optax applies Adam to those gradients and returns updated
    parameters and optimizer state.
    """

    loss, gradients = jax.value_and_grad(cross_entropy_loss)(
        params,
        x,
        labels,
    )
    updates, opt_state = optimizer.update(gradients, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss


def train(
    params: Params,
    x_train: jax.Array,
    y_train: jax.Array,
    config: TrainConfig,
    key: jax.Array,
) -> Params:
    """Train an MLP using shuffled mini-batches."""
    optimizer = optax.adam(config.learning_rate)
    opt_state = optimizer.init(params)

    num_examples = x_train.shape[0]
    epoch_report_interval = max(1, config.num_epochs // 10)

    for epoch in range(config.num_epochs):
        key, shuffle_key = jax.random.split(key)
        shuffled_indices = jax.random.permutation(shuffle_key, num_examples)

        epoch_loss = 0.0
        for start in range(0, num_examples, config.batch_size):
            batch_indices = shuffled_indices[start : start + config.batch_size]
            x_batch = x_train[batch_indices]
            y_batch = y_train[batch_indices]
            params, opt_state, loss = train_step(
                params,
                opt_state,
                optimizer,
                x_batch,
                y_batch,
            )
            epoch_loss += float(loss)

        if epoch == 0 or (epoch + 1) % epoch_report_interval == 0:
            train_accuracy = float(accuracy(params, x_train, y_train))
            print(
                f"epoch {epoch + 1:4d}/{config.num_epochs}: "
                f"loss={float(loss):.4f}, accuracy={train_accuracy:.3f}"
            )

    return params
