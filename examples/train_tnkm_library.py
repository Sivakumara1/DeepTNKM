"""Train AlbMLpy's TTKM library implementation on a 2D function."""

import jax
import jax.numpy as jnp

from tnkm_library.data import make_spiral_function
from tnkm_library.model import (
    TNKMLibraryConfig,
    create_tnkm,
    predict_library_tnkm,
)
from tnkm_library.train import TNKMLibraryTrainConfig, train_library_tnkm


def main() -> None:
    data_key = jax.random.PRNGKey(42)
    X, y = make_spiral_function(data_key, num_samples=400, noise=0.02)
    split = int(0.8 * X.shape[0])
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    config = TNKMLibraryConfig(input_dim=2, feature_dim=8, tt_rank=4)
    model = create_tnkm(config, seed=7)

    print("Library TTKM TT core shapes:")
    for core in model.params:
        print(f"  {core.shape}")
    print(f"initial prediction shape={model.predict(X_train[:8]).shape}")

    history = train_library_tnkm(
        model,
        X_train,
        y_train,
        TNKMLibraryTrainConfig(
            learning_rate=3e-2,
            num_epochs=200,
            batch_size=64,
        ),
    )

    train_error = jnp.mean(jnp.square(predict_library_tnkm(model, X_train) - y_train))
    test_error = jnp.mean(jnp.square(predict_library_tnkm(model, X_test) - y_test))
    print(f"initial loss: {history[0]:.6f}")
    print(f"final loss:   {history[-1]:.6f}")
    print(f"train MSE:    {float(train_error):.6f}")
    print(f"test MSE:     {float(test_error):.6f}")


if __name__ == "__main__":
    main()
