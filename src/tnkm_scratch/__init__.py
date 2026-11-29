"""Modular JAX implementation of a from-scratch Tensor Train Kernel Machine."""

from .model import (
    TNKMConfig,
    TTParameters,
    LocalFeatureMap,
    forward_single,
    forward_batch,
)
from .losses import mse_loss, binary_cross_entropy

__all__ = [
    "TNKMConfig",
    "TTParameters",
    "LocalFeatureMap",
    "forward_single",
    "forward_batch",
    "mse_loss",
    "binary_cross_entropy",
]
