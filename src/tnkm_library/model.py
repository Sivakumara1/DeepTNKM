"""Wrapper for the externally installed TNKM TTKM implementation."""

from dataclasses import dataclass

import jax.numpy as jnp
from jaxtyping import Array, Float

from tnkm.features import PolyFeature, ProductFeatures
from tnkm.models import TTKM


@dataclass(frozen=True)
class TNKMLibraryConfig:
    """Architecture configuration for a library TTKM."""

    input_dim: int
    feature_dim: int
    tt_rank: int

    def __post_init__(self) -> None:
        if self.input_dim < 2:
            raise ValueError("the library TTKM expects at least two input dimensions")
        for name, value in (
            ("feature_dim", self.feature_dim),
            ("tt_rank", self.tt_rank),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")


def create_tnkm(
    config: TNKMLibraryConfig,
    seed: int = 0,
) -> TTKM:
    """Create an efficient library TTKM with one polynomial map per coordinate.

    Each ProductFeatures entry has shape (N, feature_dim). TTKM predicts
    in JIT-compiled vectorized operations without explicitly forming Phi(x).
    """
    local_features = tuple(
        PolyFeature(m_order=config.feature_dim, k_col=i)
        for i in range(config.input_dim)
    )
    feature_map = ProductFeatures(local_features)
    return TTKM(feature_map, rank=config.tt_rank, seed=seed)


def predict_library_tnkm(
    model: TTKM,
    X: Float[Array, "batch d"],
) -> Float[Array, "batch"]:
    """Evaluate predictions using the external package's JIT implementation."""
    return model.predict(jnp.asarray(X, dtype=jnp.float32))
