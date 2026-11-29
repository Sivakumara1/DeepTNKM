"""From-scratch Tensor Train Kernel Machine components.

The TNKM represents
    W[i1, ..., id] = G1[i1] G2[i2] ... Gd[id]
and evaluates
    f(x) = sum_{i1,...,id} W[i1,...,id] product_k phi(x_k)[i_k].

No term with shape (m**d,) or (m,...,m) is formed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray


@dataclass(frozen=True)
class LocalFeatureMap:
    """A fixed local feature map phi: R -> R^m."""

    feature_dim: int
    offset: float = 0.0
    scale: float = 1.0
    basis: Literal["chebyshev", "polynomial"] = "chebyshev"

    def __post_init__(self) -> None:
        if self.feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        if self.scale <= 0.0:
            raise ValueError("scale must be positive")

    def map_scalar(self, value: jax.Array) -> Float[Array, "m"]:
        """Map one scalar.

        z = (value - offset) / scale, z in approximately [-1, 1].
        Output phi(z) = [T0(z), ..., T_(m-1)(z)] for Chebyshev.
        """
        z = (value - self.offset) / self.scale
        if self.basis == "polynomial":
            powers = jnp.arange(self.feature_dim, dtype=jnp.float32)
            return z**powers

        basis = jnp.empty((self.feature_dim,), dtype=jnp.float32)
        basis = basis.at[0].set(1.0)
        if self.feature_dim > 1:
            basis = basis.at[1].set(z)
        for degree in range(2, self.feature_dim):
            basis = basis.at[degree].set(2.0 * z * basis[degree - 1] - basis[degree - 2])
        return basis

    def map_vector(self, x: Float[Array, "d"]) -> Float[Array, "d m"]:
        """Map every input coordinate and stack the local feature vectors."""
        return jax.vmap(self.map_scalar)(x)

    def tree_flatten(self) -> tuple[tuple[object, ...], tuple[object, ...]]:
        return (), (self.feature_dim, self.offset, self.scale, self.basis)

    @classmethod
    def tree_unflatten(cls, aux_data: tuple[object, ...], children: tuple[object, ...]):
        return cls(*aux_data)

jax.tree_util.register_pytree_node_class(LocalFeatureMap)


@dataclass(frozen=True)
class TNKMConfig:
    """Architecture configuration for a single TNKM layer."""

    input_dim: int
    feature_dim: int
    tt_rank: int
    output_dim: int = 1
    basis: Literal["chebyshev", "polynomial"] = "chebyshev"

    def __post_init__(self) -> None:
        for name, value in (
            ("input_dim", self.input_dim),
            ("feature_dim", self.feature_dim),
            ("tt_rank", self.tt_rank),
            ("output_dim", self.output_dim),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")


@dataclass(frozen=True)
class TTParameters:
    """Trainable TT cores W = {G1, ..., Gd}.

    Cores are represented explicitly as a tuple for JAX pytree compatibility.
    G_k has shape (r_{k-1}, m, r_k), with r_0=r_d=1.
    """

    cores: tuple[jax.Array, ...]
    ranks: tuple[int, ...]
    feature_dim: int

    @classmethod
    def initialize(
        cls,
        key: PRNGKeyArray,
        config: TNKMConfig,
    ) -> "TTParameters":
        """Initialize TT cores with an internal uniform TT rank."""
        ranks = (1,) + (config.tt_rank,) * (config.input_dim - 1) + (1,)
        keys = jax.random.split(key, config.input_dim)
        cores = []
        for k in range(config.input_dim):
            left_rank = ranks[k]
            right_rank = ranks[k + 1]
            shape = (left_rank, config.feature_dim, right_rank)
            fan_in = left_rank * config.feature_dim
            core = jax.random.normal(keys[k], shape, dtype=jnp.float32)
            core = core * jnp.sqrt(1.0 / fan_in)
            cores.append(core)
        return cls(tuple(cores), ranks, config.feature_dim)

    def stack(self) -> jax.Array:
        """Pad boundary cores and stack into shape (d, r, m, r).

        Padding makes a visual four-index stack convenient for diagnostics;
        the actual contraction uses each original core shape.
        """
        rank = max(self.ranks)
        padded = []
        for core in self.cores:
            left, m, right = core.shape
            padded_core = jnp.zeros((rank, m, rank), dtype=core.dtype)
            padded_core = padded_core.at[:left, :, :right].set(core)
            padded.append(padded_core)
        return jnp.stack(padded, axis=0)

    def tree_flatten(self) -> tuple[tuple[jax.Array, ...], tuple[object, ...]]:
        return self.cores, (self.ranks, self.feature_dim)

    @classmethod
    def tree_unflatten(cls, aux_data: tuple[object, ...], children: tuple[jax.Array, ...]):
        ranks, feature_dim = aux_data
        return cls(tuple(children), ranks, feature_dim)

jax.tree_util.register_pytree_node_class(TTParameters)


def forward_single(
    params: TTParameters,
    feature_map: LocalFeatureMap,
    x: Float[Array, "d"],
) -> Float[Array, ""]:
    """Evaluate one sample without explicitly forming the tensor Phi(x).

    Tensor contraction for core k:
        s_b = sum_{a,j} s_a phi_j G_k[a,j,b]
    """
    phi = feature_map.map_vector(x)  # (d, m)

    left = jnp.ones((1,), dtype=jnp.float32)
    for core, local_feature in zip(params.cores, phi):
        left = jnp.einsum(
            "a,j,ajb->b",
            left,
            local_feature,
            core,
            optimize=True,
        )
    return left[0]  # right boundary rank is 1


def forward_batch(
    params: TTParameters,
    feature_map: LocalFeatureMap,
    X: Float[Array, "batch d"],
) -> Float[Array, "batch"]:
    """Evaluate a batch with vmap; no Python loop over samples."""
    return jax.vmap(
        lambda x: forward_single(params, feature_map, x),
        in_axes=0,
    )(X)


def contraction_trace(
    params: TTParameters,
    feature_map: LocalFeatureMap,
    x: Float[Array, "d"],
) -> list[tuple[str, tuple[int, ...]]]:
    """Return a static description of shapes used by the contraction."""
    d = x.shape[0]
    m = feature_map.feature_dim
    ranks = params.ranks
    trace = [
        ("x", (d,)),
        ("phi", (d, m)),
    ]
    left_rank = ranks[0]
    trace.append(("left_0", (left_rank,)))
    for k in range(d):
        right_rank = ranks[k + 1]
        trace.append((f"G{k + 1}", (left_rank, m, right_rank)))
        trace.append((f"left_{k + 1}", (right_rank,)))
        left_rank = right_rank
    trace.append(("f(x)", (1,)))
    return trace
