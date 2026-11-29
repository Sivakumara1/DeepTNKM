"""Efficient gradient training adapter for the external tnkm library."""

from dataclasses import dataclass

import optax
from tnkm.dataloader import DataLoader
from tnkm.models import TTKM
from tnkm.optim import train_grad


@dataclass(frozen=True)
class TNKMLibraryTrainConfig:
    """Training settings for the external tnkm optimizer."""

    learning_rate: float = 1e-2
    num_epochs: int = 200
    batch_size: int = 64
    gamma_w: float = 1e-5
    beta_e: float = 1.0
    reg_mode: str = "cores"

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.num_epochs <= 0:
            raise ValueError("num_epochs must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.gamma_w < 0:
            raise ValueError("gamma_w must be nonnegative")
        if self.beta_e <= 0:
            raise ValueError("beta_e must be positive")
        if self.reg_mode not in ("cores", "tensor"):
            raise ValueError("reg_mode must be 'cores' or 'tensor'")


def train_library_tnkm(
    model: TTKM,
    X,
    y,
    config: TNKMLibraryTrainConfig,
) -> list[float]:
    """Train TTKM efficiently with the library DataLoader and JIT train_grad."""
    loader = DataLoader(
        X,
        y,
        batch_size=config.batch_size,
        shuffle=True,
        seed=0,
    )
    loss_fn = model.make_loss(
        gamma_w=config.gamma_w,
        beta_e=config.beta_e,
        reg_mode=config.reg_mode,
    )
    optimizer = optax.adam(learning_rate=config.learning_rate)
    return train_grad(
        model=model,
        train_loader=loader,
        solver=optimizer,
        n_epoch=config.num_epochs,
        loss_f=loss_fn,
    )
