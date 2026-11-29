"""JIT-compiled training utilities for from-scratch TNKM."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float

from .model import TTParameters, LocalFeatureMap, forward_batch
from .losses import mse_loss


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
    params: TTParameters,
    feature_map: LocalFeatureMap,
    opt_state: optax.OptState,
    optimizer: optax.GradientTransformation,
    X: Float[Array, "batch d"],
    y: Float[Array, "batch"],
) -> tuple[TTParameters, optax.OptState, jax.Array]:
    """Apply one JIT-compiled value-and-grad/update step."""

    def loss_fn(
        train_params: TTParameters,
    ) -> jax.Array:
        predictions = forward_batch(train_params, feature_map, X)
        return mse_loss(predictions, y)

    loss, gradients = jax.value_and_grad(loss_fn)(params)
    updates, opt_state = optimizer.update(gradients, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss


def train(
    params: TTParameters,
    feature_map: LocalFeatureMap,
    X: Float[Array, "N d"],
    y: Float[Array, "N"],
    config: TrainConfig,
    key: jax.Array,
) -> tuple[TTParameters, list[float]]:
    """Train shuffled mini-batches and record epoch losses."""
    optimizer = optax.adam(config.learning_rate)
    opt_state = optimizer.init(params)
    num_examples = X.shape[0]
    epoch_report_interval = max(1, config.num_epochs // 10)
    history: list[float] = []

    for epoch in range(config.num_epochs):
        key, shuffle_key = jax.random.split(key)
        indices = jax.random.permutation(shuffle_key, num_examples)
        epoch_loss = 0.0
        num_batches = 0

        for start in range(0, num_examples, config.batch_size):
            batch_indices = indices[start : start + config.batch_size]
            params, opt_state, loss = train_step(
                params,
                feature_map,
                opt_state,
                optimizer,
                X[batch_indices],
                y[batch_indices],
            )
            epoch_loss += float(loss)
            num_batches += 1

        mean_loss = epoch_loss / num_batches
        history.append(mean_loss)
        if epoch == 0 or (epoch + 1) % epoch_report_interval == 0:
            print(
                f"epoch {epoch + 1:4d}/{config.num_epochs}: "
                f"loss={mean_loss:.6f}"
            )

    return params, history
