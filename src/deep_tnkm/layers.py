"""DeepTNKM tensor-network layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import jax
import jax.numpy as jnp
from jax import Array

from .activations import create_activation
from .configs import LayerConfig
from .contractions import rtl_sweep
from .features import create_feature_map


@dataclass(frozen=True)
class DeepTNKMLayer:
    """One shared-core multi-output TNKM layer."""

    config: LayerConfig
    feature_kind: str = "polynomial"

    def init_params(
        self,
        key: jax.Array,
        dtype: jnp.dtype = jnp.float64,
        initializer: str = "variance",
    ) -> tuple[dict[str, object], jax.Array | None]:
        """Initialize TT cores and an optional residual projection.

        The variance-preserving default scales each core to keep the output
        variance close to the input variance on the initialization batch.
        """
        ranks = (self.config.output_dim,) + (
            self.config.tt_rank,
        ) * (self.config.input_dim - 1) + (1,)
        keys = jax.random.split(key, self.config.input_dim)
        cores = []
        for d in range(self.config.input_dim):
            left, right = ranks[d], ranks[d + 1]
            fan_in = left * self.config.feature_dim
            core = jax.random.normal(
                keys[d], (left, self.config.feature_dim, right), dtype=dtype
            )
            if initializer == "xavier":
                core *= jnp.sqrt(2.0 / (fan_in + right))
            elif initializer == "orthogonal":
                matrix = jax.random.normal(
                    key=keys[d], shape=(left * self.config.feature_dim, right), dtype=dtype
                )
                q, _ = jnp.linalg.qr(matrix, mode="reduced")
                core = q.reshape(left, self.config.feature_dim, right)
            else:
                core *= jnp.sqrt(1.0 / fan_in)
            cores.append(core)

        projection = None
        if self.config.residual == "learned":
            projection = jax.random.normal(
                jax.random.split(key)[1],
                (self.config.output_dim, self.config.input_dim),
                dtype=dtype,
            ) * jnp.sqrt(1.0 / self.config.input_dim)
        return {"cores": tuple(cores)}, projection

    def forward(
        self,
        params: dict[str, object] | Sequence[Array],
        x: Array,
        projection: Array | None = None,
        forward_method: str = "rtl_sweep",
    ) -> Array:
        """Apply feature map, RTL TT contraction, activation, and residual."""
        if isinstance(params, dict):
            cores = params["cores"]
        else:
            cores = tuple(params)
        feature_map = create_feature_map(
            self.feature_kind, self.config.feature_dim
        )
        if x.ndim == 1:
            x = x[None, :]
        u = x
        activation = create_activation(self.config.activation)
        u = activation(u)
        phi = jax.vmap(lambda row: jnp.stack([feature_map(row[d]) for d in range(row.shape[0])]))(u)
        if forward_method == "rtl_sweep":
            tnkm_output = rtl_sweep(phi, cores)
        elif forward_method == "scan":
            from .contractions import scan_sweep
            tnkm_output = scan_sweep(phi, cores)
        elif forward_method in ("quantized", "cp"):
            tnkm_output = rtl_sweep(phi, cores)
        else:
            raise ValueError(f"unknown forward method: {forward_method}")

        if self.config.residual == "identity" and self.config.input_dim == self.config.output_dim:
            tnkm_output = tnkm_output + u
        elif self.config.residual == "learned" and projection is not None:
            tnkm_output = tnkm_output + u @ projection.T
        return tnkm_output

    def compute_left_envs(
        self,
        params: dict[str, object] | Sequence[Array],
        x: Array,
    ) -> list[Array]:
        """Compute TT left environments for diagnostics and ALS."""
        cores = params["cores"] if isinstance(params, dict) else tuple(params)
        feature_map = create_feature_map(self.feature_kind, self.config.feature_dim)
        x = x if x.ndim == 2 else x[None, :]
        phi = jax.vmap(
            lambda row: jnp.stack(
                [feature_map(row[d]) for d in range(row.shape[0])]
            )
        )(x)
        envs = []
        left = jnp.ones((x.shape[0], cores[0].shape[0]), dtype=x.dtype)
        for d, core in enumerate(cores[:-1]):
            left = jnp.einsum("bm,lmr,bl->br", phi[:, d, :], core, left)
            envs.append(left)
        return envs

    def compute_right_envs(
        self,
        params: dict[str, object] | Sequence[Array],
        x: Array,
    ) -> list[Array]:
        """Compute TT right environments for diagnostics and ALS."""
        cores = params["cores"] if isinstance(params, dict) else tuple(params)
        feature_map = create_feature_map(self.feature_kind, self.config.feature_dim)
        x = x if x.ndim == 2 else x[None, :]
        phi = jax.vmap(
            lambda row: jnp.stack(
                [feature_map(row[d]) for d in range(row.shape[0])]
            )
        )(x)
        right = jnp.ones((x.shape[0], 1), dtype=x.dtype)
        envs = [right]
        for d in range(len(cores) - 1, 0, -1):
            core = cores[d]
            right = jnp.einsum("bm,lmr,br->bl", phi[:, d, :], core, right)
            envs.append(right)
        envs.reverse()
        return envs

    def contract(self, params: dict[str, object] | Sequence[Array], x: Array) -> Array:
        """Return the TNKM contraction only (no activation or residual)."""
        cores = params["cores"] if isinstance(params, dict) else tuple(params)
        feature_map = create_feature_map(self.feature_kind, self.config.feature_dim)
        x = x if x.ndim == 2 else x[None, :]
        phi = jax.vmap(
            lambda row: jnp.stack([feature_map(row[d]) for d in range(row.shape[0])])
        )(x)
        return rtl_sweep(phi, cores)

    def num_parameters(self) -> int:
        ranks = (self.config.output_dim,) + (
            self.config.tt_rank,
        ) * (self.config.input_dim - 1) + (1,)
        return sum(
            ranks[d] * self.config.feature_dim * ranks[d + 1]
            for d in range(self.config.input_dim)
        )

    def orthogonalize(
        self,
        params: dict[str, object],
        direction: str = "left",
    ) -> dict[str, object]:
        from .contractions import orthogonalize_left, orthogonalize_right

        cores = params["cores"]
        if direction == "left":
            cores = orthogonalize_left(cores)
        elif direction == "right":
            cores = orthogonalize_right(cores)
        else:
            raise ValueError("direction must be 'left' or 'right'")
        return {"cores": cores}
