"""Train the modular JAX MLP on a synthetic 2D spiral dataset."""

import jax
import jax.numpy as jnp

from nn.data import make_spiral
from nn.mlp import MLPConfig, accuracy, initialize_mlp
from nn.train import TrainConfig, train


def main() -> None:
    key = jax.random.PRNGKey(42)
    data_key, init_key, train_key = jax.random.split(key, 3)

    x, y = make_spiral(data_key, num_classes=3, points_per_class=160)
    split = int(0.8 * x.shape[0])
    x_train, x_test = x[:split], x[split:]
    y_train, y_test = y[:split], y[split:]

    config = MLPConfig(input_size=2, hidden_size=64, num_classes=3)
    params = initialize_mlp(init_key, config)

    params = train(
        params=params,
        x_train=x_train,
        y_train=y_train,
        config=TrainConfig(learning_rate=1e-2, num_epochs=300, batch_size=64),
        key=train_key,
    )

    train_acc = float(accuracy(params, x_train, y_train))
    test_acc = float(accuracy(params, x_test, y_test))
    print(f"final train accuracy: {train_acc:.3f}")
    print(f"final test accuracy:  {test_acc:.3f}")


if __name__ == "__main__":
    main()
