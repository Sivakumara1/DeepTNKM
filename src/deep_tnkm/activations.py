"""Activation functions and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array


class Activation(ABC):
    @abstractmethod
    def __call__(self, x: Array) -> Array:
        raise NotImplementedError


@dataclass(frozen=True)
class IdentityActivation(Activation):
    def __call__(self, x: Array) -> Array:
        return x


@dataclass(frozen=True)
class TanhActivation(Activation):
    def __call__(self, x: Array) -> Array:
        return jnp.tanh(x)


@dataclass(frozen=True)
class ReLUActivation(Activation):
    def __call__(self, x: Array) -> Array:
        return jnp.maximum(x, 0)


ACTIVATION_REGISTRY = {
    "identity": IdentityActivation,
    "tanh": TanhActivation,
    "relu": ReLUActivation,
}


def create_activation(name: str) -> Activation:
    if name not in ACTIVATION_REGISTRY:
        raise ValueError(f"unknown activation: {name}")
    return ACTIVATION_REGISTRY[name]()
