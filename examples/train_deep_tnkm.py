"""Train a DeepTNKM on a one-dimensional sine function."""

import jax
import jax.numpy as jnp

from deep_tnkm import AdamTrainer, DeepTNKM
from deep_tnkm.configs import ModelConfig, TrainingConfig


def main() -> None:
    model = DeepTNKM(
        ModelConfig(
            input_dim=1,
            output_dim=1,
            hidden_width=8,
            feature_dim=8,
            tt_rank=6,
            depth=3,
        )
    )
    model.init_params(jax.random.PRNGKey(0))
    x = jnp.linspace(-1.0, 1.0, 200)[:, None]
    y = jnp.sin(2.0 * jnp.pi * x[:, 0])
    trainer = AdamTrainer(
        model,
        TrainingConfig(num_epochs=100, batch_size=32, learning_rate=1e-2),
    )
    trainer.fit(x, y)
    print(f"initial_loss={trainer.history[0]:.6f}")
    print(f"final_loss={trainer.history[-1]:.6f}")


if __name__ == "__main__":
    main()
