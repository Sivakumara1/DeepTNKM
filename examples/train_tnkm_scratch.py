"""Train a single TNKM on the modular synthetic function-approximation data."""

import jax
import jax.numpy as jnp

from tnkm_scratch.data import make_scalar_function
from tnkm_scratch.model import (
    TNKMConfig,
    TTParameters,
    LocalFeatureMap,
    forward_batch,
    forward_single,
    contraction_trace,
)
from tnkm_scratch.train import TrainConfig, train


def main() -> None:
    key = jax.random.PRNGKey(42)
    data_key, init_key, train_key = jax.random.split(key, 3)

    X, y = make_scalar_function(data_key, num_samples=400, noise=0.02)
    split = int(0.8 * X.shape[0])
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    config = TNKMConfig(
        input_dim=1,
        feature_dim=12,
        tt_rank=4,
        basis="chebyshev",
    )
    feature_map = LocalFeatureMap(
        feature_dim=config.feature_dim,
        offset=0.0,
        scale=1.0,
        basis=config.basis,
    )
    params = TTParameters.initialize(init_key, config)

    print("Tiny TNKM forward trace:")
    for name, shape in contraction_trace(params, feature_map, X_train[0]):
        print(f"  {name:10s} shape={shape}")

    prediction = forward_single(params, feature_map, X_train[0])
    print(f"single prediction shape={prediction.shape}, value={float(prediction):.6f}")

    batch_prediction = forward_batch(params, feature_map, X_train[:8])
    print(f"batch prediction shape={batch_prediction.shape}")

    params, history = train(
        params=params,
        feature_map=feature_map,
        X=X_train,
        y=y_train,
        config=TrainConfig(learning_rate=3e-2, num_epochs=200, batch_size=64),
        key=train_key,
    )

    train_error = jnp.mean(jnp.square(forward_batch(params, feature_map, X_train) - y_train))
    test_error = jnp.mean(jnp.square(forward_batch(params, feature_map, X_test) - y_test))
    print(f"initial loss: {history[0]:.6f}")
    print(f"final loss:   {history[-1]:.6f}")
    print(f"train MSE:    {float(train_error):.6f}")
    print(f"test MSE:     {float(test_error):.6f}")


if __name__ == "__main__":
    main()
