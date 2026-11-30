"""High-level DeepTNKM model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle

import jax
import jax.numpy as jnp
from jax import Array

from .configs import ModelConfig
from .layers import DeepTNKMLayer


@dataclass
class DeepTNKM:
    """Stacked TNKM regression model."""

    config: ModelConfig
    params: tuple[dict[str, object], ...] | None = None
    projections: tuple[Array | None, ...] | None = None

    def __post_init__(self) -> None:
        if self.config.dtype == "float64":
            jax.config.update("jax_enable_x64", True)
        dtype = jnp.float64 if self.config.dtype == "float64" else jnp.float32
        self.dtype = dtype
        dims = (self.config.input_dim,) + (self.config.hidden_width,) * (
            max(self.config.depth - 1, 0)
        ) + (self.config.output_dim,)
        if len(dims) < 2:
            dims = (self.config.input_dim, self.config.output_dim)
        self.layers = []
        for d in range(self.config.depth):
            input_dim = dims[d]
            output_dim = dims[d + 1]
            residual = self.config.residual
            if residual == "identity" and input_dim != output_dim:
                residual = "learned"
            layer_config = type("LocalLayerConfig", (), {})()
            from .configs import LayerConfig
            layer_config = LayerConfig(
                input_dim=input_dim,
                output_dim=output_dim,
                feature_dim=self.config.feature_dim,
                tt_rank=self.config.tt_rank,
                activation=self.config.activation,
                residual=residual,
            )
            self.layers.append(
                DeepTNKMLayer(layer_config, feature_kind=self.config.feature_kind)
            )

    def init_params(self, key: jax.Array, initializer: str = "variance") -> tuple[dict[str, object], ...]:
        """Initialize all layers and learned residual projections."""
        if self.params is None:
            keys = jax.random.split(key, self.config.depth)
            params = []
            projections = []
            for layer, layer_key in zip(self.layers, keys):
                layer_params, projection = layer.init_params(
                    layer_key, dtype=self.dtype, initializer=initializer
                )
                params.append(layer_params)
                projections.append(projection)
            self.params = tuple(params)
            self.projections = tuple(projections)
        return self.params

    def forward(self, params: tuple[dict[str, object], ...], x: Array) -> Array:
        """Forward-propagate a batch through all stacked layers."""
        projections = self.projections if self.projections is not None else (None,) * len(self.layers)
        z = jnp.asarray(x, dtype=self.dtype)
        for layer, layer_params, projection in zip(self.layers, params, projections):
            z = layer.forward(
                layer_params,
                z,
                projection,
                forward_method=self.config.forward_method,
            )
        return z

    def predict(self, x: Array) -> Array:
        if self.params is None:
            raise RuntimeError("model parameters are not initialized")
        return self.forward(self.params, jnp.asarray(x, dtype=self.dtype))

    def loss(self, params: tuple[dict[str, object], ...], x: Array, y: Array) -> Array:
        prediction = self.forward(params, x)
        target = jnp.asarray(y, dtype=prediction.dtype)
        if target.ndim == 1 and prediction.shape[-1] == 1:
            target = target[:, None]
        return jnp.mean((prediction - target) ** 2)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump({"params": self.params, "projections": self.projections,
                         "config": self.config}, handle)

    def load(self, path: str | Path) -> None:
        with Path(path).open("rb") as handle:
            state = pickle.load(handle)
        self.params = state["params"]
        self.projections = state["projections"]
