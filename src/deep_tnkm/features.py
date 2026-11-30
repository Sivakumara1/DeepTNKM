"""Modular local feature maps."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
from jax import Array


class FeatureMap(ABC):
    """Abstract scalar-to-vector feature-map interface."""

    @abstractmethod
    def __call__(self, x: Array) -> Array:
        """Map a scalar or a batch of scalars to ``(..., feature_dim)``."""
        raise NotImplementedError

    @property
    @abstractmethod
    def feature_dim(self) -> int:
        raise NotImplementedError


@dataclass(frozen=True)
class PolynomialFeatureMap(FeatureMap):
    feature_dim: int = 8

    def __post_init__(self) -> None:
        if self.feature_dim <= 0:
            raise ValueError("feature_dim must be positive")

    def __call__(self, x: Array) -> Array:
        x = jnp.asarray(x)
        return jnp.power(x[..., None], jnp.arange(self.feature_dim, dtype=x.dtype))


@dataclass(frozen=True)
class LegendreFeatureMap(FeatureMap):
    feature_dim: int = 8

    def __call__(self, x: Array) -> Array:
        x = jnp.asarray(x)
        out = jnp.zeros(x.shape + (self.feature_dim,), dtype=x.dtype)
        if self.feature_dim == 0:
            return out
        out = out.at[..., 0].set(1.0)
        if self.feature_dim > 1:
            out = out.at[..., 1].set(jnp.clip(x, -1.0, 1.0))
        for n in range(2, self.feature_dim):
            out = out.at[..., n].set(
                ((2 * n - 1) * jnp.clip(x, -1.0, 1.0) * out[..., n - 1]
                 - (n - 1) * out[..., n - 2]) / n
            )
        return out


@dataclass(frozen=True)
class FourierFeatureMap(FeatureMap):
    feature_dim: int = 8

    def __call__(self, x: Array) -> Array:
        x = jnp.asarray(x)
        harmonics = (self.feature_dim - 1) // 2
        values = [jnp.ones_like(x)]
        for k in range(1, harmonics + 1):
            values.extend((jnp.sin(k * x), jnp.cos(k * x)))
        return jnp.stack(values[: self.feature_dim], axis=-1)


@dataclass(frozen=True)
class CustomFeatureMap(FeatureMap):
    function: Callable[[Array], Array]
    feature_dim: int

    def __call__(self, x: Array) -> Array:
        return jnp.asarray(self.function(x))


FEATURE_REGISTRY: dict[str, type[PolynomialFeatureMap] | type[LegendreFeatureMap] | type[FourierFeatureMap]] = {
    "polynomial": PolynomialFeatureMap,
    "legendre": LegendreFeatureMap,
    "fourier": FourierFeatureMap,
}


def create_feature_map(kind: str = "polynomial", feature_dim: int = 8) -> FeatureMap:
    if kind not in FEATURE_REGISTRY:
        raise ValueError(f"unknown feature-map kind: {kind}")
    return FEATURE_REGISTRY[kind](feature_dim)
