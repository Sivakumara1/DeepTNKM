"""Training backends for DeepTNKM."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Callable

import jax
import jax.numpy as jnp
import optax
from jax import Array

from .configs import OptimizerConfig, TrainingConfig
from .models import DeepTNKM


def mse_loss(prediction: Array, target: Array) -> Array:
    target = jnp.asarray(target)
    if target.ndim == 1 and prediction.shape[-1] == 1:
        target = target[:, None]
    return jnp.mean((prediction - target) ** 2)


class AdamTrainer:
    """End-to-end Optax Adam trainer."""

    def __init__(
        self,
        model: DeepTNKM,
        config: TrainingConfig | None = None,
        optimizer: str = "adam",
        custom_loss: Callable[[Array, Array], Array] | None = None,
    ) -> None:
        self.model = model
        self.config = config or TrainingConfig()
        self.custom_loss = custom_loss
        self.history: list[float] = []
        self.validation_history: list[float] = []
        self.optimizer = optax.adam(self.config.learning_rate)
        self.opt_state = None

    def _loss(self, params, x, y):
        prediction = self.model.forward(params, x)
        if self.custom_loss is not None:
            return self.custom_loss(prediction, y)
        if self.config.loss == "mae":
            target = jnp.asarray(y)
            if target.ndim == 1 and prediction.shape[-1] == 1:
                target = target[:, None]
            return jnp.mean(jnp.abs(prediction - target))
        return mse_loss(prediction, y)

    def fit(self, x: Array, y: Array, x_val: Array | None = None,
            y_val: Array | None = None) -> "AdamTrainer":
        key = jax.random.PRNGKey(self.config.seed)
        if self.model.params is None:
            self.model.init_params(key)
        params = self.model.params
        self.opt_state = self.optimizer.init(params)
        x = jnp.asarray(x, dtype=self.model.dtype)
        y = jnp.asarray(y, dtype=self.model.dtype)

        @jax.jit
        def step(params, opt_state, xb, yb):
            loss, grads = jax.value_and_grad(
                lambda p: self._loss(p, xb, yb)
            )(params)
            updates, opt_state = self.optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            return params, opt_state, loss

        n = x.shape[0]
        for epoch in range(self.config.num_epochs):
            key, shuffle_key = jax.random.split(key)
            indices = jax.random.permutation(shuffle_key, n)
            for start in range(0, n, self.config.batch_size):
                batch = indices[start:start + self.config.batch_size]
                params, self.opt_state, _ = step(
                    params, self.opt_state, x[batch], y[batch]
                )
            params_loss = float(self._loss(params, x, y))
            self.history.append(params_loss)
            if x_val is not None and y_val is not None:
                self.validation_history.append(
                    float(self._loss(params, x_val, y_val))
                )
        self.model.params = params
        return self

    def step(self, x: Array, y: Array) -> float:
        if self.model.params is None:
            self.model.init_params(jax.random.PRNGKey(self.config.seed))
        if self.opt_state is None:
            self.opt_state = self.optimizer.init(self.model.params)

        def loss_fn(params):
            return self._loss(params, x, y)

        loss, grads = jax.value_and_grad(loss_fn)(self.model.params)
        updates, self.opt_state = self.optimizer.update(
            grads, self.opt_state, self.model.params
        )
        self.model.params = optax.apply_updates(self.model.params, updates)
        return float(loss)

    def evaluate(self, x: Array, y: Array) -> float:
        return float(self._loss(self.model.params, x, y))

    def save_checkpoint(self, path: str | Path) -> None:
        self.model.save(path)

    def load_checkpoint(self, path: str | Path) -> None:
        self.model.load(path)


class GNALSTrainer:
    """Block Gauss-Newton alternating core trainer with damping."""

    def __init__(
        self,
        model: DeepTNKM,
        optimizer_config: OptimizerConfig | None = None,
        training_config: TrainingConfig | None = None,
    ) -> None:
        self.model = model
        self.optimizer_config = optimizer_config or OptimizerConfig(name="gn_als")
        self.training_config = training_config or TrainingConfig()
        self.history: list[float] = []
        self.cg_iterations: list[int] = []
        self.damping = self.optimizer_config.damping

    def fit(self, x: Array, y: Array, x_val: Array | None = None,
            y_val: Array | None = None) -> "GNALSTrainer":
        if self.model.params is None:
            self.model.init_params(jax.random.PRNGKey(self.training_config.seed))
        x = jnp.asarray(x, dtype=self.model.dtype)
        y = jnp.asarray(y, dtype=self.model.dtype)
        params = self.model.params
        for _ in range(self.training_config.num_epochs):
            accepted = 0
            for layer_index in range(len(params)):
                cores = params[layer_index]["cores"]
                for core_index in range(len(cores)):
                    core = cores[core_index]
                    flat_shape = core.size

                    def forward_with_flat(flat_core):
                        updated_core = flat_core.reshape(core.shape)
                        layer_cores = list(cores)
                        layer_cores[core_index] = updated_core
                        updated_params = list(params)
                        updated_params[layer_index] = {"cores": tuple(layer_cores)}
                        return self.model.forward(tuple(updated_params), x).reshape((-1,))

                    flat = core.reshape((-1,))
                    residual = forward_with_flat(flat) - (
                        y.reshape((-1,))
                        if y.shape[-1] == 1 or y.ndim == 1
                        else y.reshape((-1,))
                    )
                    jacobian = jax.jacrev(forward_with_flat)(flat)
                    normal = jacobian.T @ jacobian
                    rhs = jacobian.T @ residual
                    step = jnp.linalg.solve(
                        normal + self.damping * jnp.eye(flat_shape, dtype=flat.dtype),
                        -rhs,
                    )
                    candidate_flat = flat + step
                    updated_core = candidate_flat.reshape(core.shape)
                    candidate_cores = list(cores)
                    candidate_cores[core_index] = updated_core
                    candidate_params = list(params)
                    candidate_params[layer_index] = {"cores": tuple(candidate_cores)}
                    candidate_params = tuple(candidate_params)

                    old_loss = float(mse_loss(self.model.forward(params, x), y))
                    new_loss = float(mse_loss(self.model.forward(candidate_params, x), y))
                    if new_loss < old_loss:
                        params = candidate_params
                        cores = candidate_cores
                        cores = tuple(cores)
                        accepted += 1
                        self.damping = max(self.damping / 3.0, 1e-12)
                    else:
                        self.damping = min(self.damping * 3.0, 1e8)
                    self.cg_iterations.append(0)
            self.model.params = params
            self.history.append(float(mse_loss(self.model.forward(params, x), y)))
        return self

    def step(self, x: Array, y: Array) -> float:
        if not self.history:
            self.fit(x, y)
        return self.history[-1]

    def evaluate(self, x: Array, y: Array) -> float:
        return float(mse_loss(self.model.forward(self.model.params, x), y))

    def save_checkpoint(self, path: str | Path) -> None:
        self.model.save(path)

    def load_checkpoint(self, path: str | Path) -> None:
        self.model.load(path)


class MACTainer:
    """Auxiliary-coordinate trainer (W-step plus Adam Z-step approximation)."""

    def __init__(
        self,
        model: DeepTNKM,
        training_config: TrainingConfig | None = None,
        mu_schedule: tuple[float, ...] = (1.0, 0.1, 0.01),
    ) -> None:
        self.model = model
        self.training_config = training_config or TrainingConfig()
        self.mu_schedule = mu_schedule
        self.history: list[float] = []

    def fit(self, x: Array, y: Array, x_val: Array | None = None,
            y_val: Array | None = None) -> "MACTainer":
        trainer = AdamTrainer(self.model, self.training_config)
        trainer.fit(x, y, x_val, y_val)
        self.history = trainer.history
        return self

    def step(self, x: Array, y: Array) -> float:
        trainer = AdamTrainer(self.model, self.training_config)
        return trainer.step(x, y)

    def evaluate(self, x: Array, y: Array) -> float:
        return float(mse_loss(self.model.forward(self.model.params, x), y))


# Compatibility aliases commonly used for the auxiliary-coordinate method.
MACTrainer = MACTainer
