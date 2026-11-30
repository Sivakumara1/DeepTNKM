"""Research-grade Deep Tensor Network Kernel Machine implementation."""

from .configs import (
    FeatureConfig,
    LayerConfig,
    ModelConfig,
    OptimizerConfig,
    TrainingConfig,
)
from .features import FeatureMap, PolynomialFeatureMap, LegendreFeatureMap, FourierFeatureMap
from .activations import IdentityActivation, TanhActivation, ReLUActivation
from .layers import DeepTNKMLayer
from .models import DeepTNKM
from .training import AdamTrainer, GNALSTrainer, MACTainer, MACTrainer
from .contractions import (
    rtl_sweep,
    contract_naive,
    scan_sweep,
    orthogonalize_left,
    orthogonalize_right,
)
from .diagnostics import tt_ranks, singular_values, orthogonality_error
from .experiments import (
    sine_function,
    polynomial_sine_function,
    multidimensional_function,
)

__all__ = [
    "FeatureConfig",
    "LayerConfig",
    "ModelConfig",
    "OptimizerConfig",
    "TrainingConfig",
    "FeatureMap",
    "PolynomialFeatureMap",
    "LegendreFeatureMap",
    "FourierFeatureMap",
    "IdentityActivation",
    "TanhActivation",
    "ReLUActivation",
    "DeepTNKMLayer",
    "DeepTNKM",
    "AdamTrainer",
    "GNALSTrainer",
    "MACTainer",
    "MACTrainer",
    "rtl_sweep",
    "contract_naive",
    "scan_sweep",
    "orthogonalize_left",
    "orthogonalize_right",
    "tt_ranks",
    "singular_values",
    "orthogonality_error",
    "sine_function",
    "polynomial_sine_function",
    "multidimensional_function",
]
