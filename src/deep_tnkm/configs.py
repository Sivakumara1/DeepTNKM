"""Dataclass configuration objects for DeepTNKM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class FeatureConfig:
    feature_dim: int = 8
    kind: Literal["polynomial", "legendre", "fourier", "custom"] = "polynomial"

    def __post_init__(self) -> None:
        if self.feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        if self.kind not in ("polynomial", "legendre", "fourier", "custom"):
            raise ValueError("unknown feature-map kind")


@dataclass(frozen=True)
class LayerConfig:
    input_dim: int
    output_dim: int
    feature_dim: int = 8
    tt_rank: int = 6
    activation: Literal["identity", "tanh", "relu"] = "tanh"
    residual: Literal["disabled", "identity", "learned"] = "disabled"

    def __post_init__(self) -> None:
        for name, value in (
            ("input_dim", self.input_dim),
            ("output_dim", self.output_dim),
            ("feature_dim", self.feature_dim),
            ("tt_rank", self.tt_rank),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.residual not in ("disabled", "identity", "learned"):
            raise ValueError("unknown residual mode")


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int
    output_dim: int = 1
    hidden_width: int = 8
    feature_dim: int = 8
    tt_rank: int = 6
    depth: int = 3
    activation: Literal["identity", "tanh", "relu"] = "tanh"
    residual: Literal["disabled", "identity", "learned"] = "disabled"
    feature_kind: Literal["polynomial", "legendre", "fourier", "custom"] = "polynomial"
    forward_method: Literal["rtl_sweep", "scan", "quantized", "cp"] = "rtl_sweep"
    dtype: str = "float64"

    def __post_init__(self) -> None:
        for name, value in (
            ("input_dim", self.input_dim),
            ("output_dim", self.output_dim),
            ("hidden_width", self.hidden_width),
            ("feature_dim", self.feature_dim),
            ("tt_rank", self.tt_rank),
            ("depth", self.depth),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("dtype must be float32 or float64")


@dataclass(frozen=True)
class OptimizerConfig:
    name: Literal["adam", "lbfgs", "gn_als", "mac"] = "gn_als"
    learning_rate: float = 1e-2
    cg_maxiter: int = 50
    cg_tol: float = 1e-6
    damping: float = 1e-4
    mu_schedule: tuple[float, ...] = (1.0, 0.1, 0.01)

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.cg_maxiter <= 0 or self.cg_tol <= 0:
            raise ValueError("CG settings must be positive")


@dataclass(frozen=True)
class TrainingConfig:
    num_epochs: int = 200
    batch_size: int = 64
    learning_rate: float = 1e-2
    seed: int = 0
    dtype: str = "float64"
    loss: Literal["mse", "mae"] = "mse"

    def __post_init__(self) -> None:
        if self.num_epochs <= 0 or self.batch_size <= 0:
            raise ValueError("num_epochs and batch_size must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
