import jax
import jax.numpy as jnp

from tnkm_library.data import make_spiral_function
from tnkm_library.model import (
    TNKMLibraryConfig,
    create_tnkm,
    predict_library_tnkm,
)
from tnkm_library.train import TNKMLibraryTrainConfig, train_library_tnkm


def test_library_tnkm_initialization_and_prediction_shapes():
    model = create_tnkm(
        TNKMLibraryConfig(input_dim=2, feature_dim=8, tt_rank=3),
        seed=0,
    )
    assert tuple(core.shape for core in model.params) == (
        (1, 8, 3),
        (3, 8, 1),
    )
    X = jnp.asarray([[0.0, 0.0], [0.5, -0.5]], dtype=jnp.float32)
    predictions = predict_library_tnkm(model, X)
    assert predictions.shape == (2,)
    assert bool(jnp.all(jnp.isfinite(predictions)))


def test_library_tnkm_gradients_are_nonzero():
    model = create_tnkm(
        TNKMLibraryConfig(input_dim=2, feature_dim=6, tt_rank=2),
        seed=1,
    )
    X = jnp.asarray([[0.0, 0.0], [0.5, 0.25]], dtype=jnp.float32)
    y = jnp.asarray([0.0, 1.0], dtype=jnp.float32)
    loss_fn = model.make_loss(gamma_w=0.0, beta_e=1.0, reg_mode="cores")

    loss, grads = jax.value_and_grad(loss_fn)(model.params, (X, y))
    assert bool(jnp.isfinite(loss))
    assert all(bool(jnp.all(jnp.isfinite(core))) for core in grads)
    assert any(bool(jnp.any(jnp.abs(core) > 1e-12)) for core in grads)


def test_library_tnkm_training_loss_decreases():
    X, y = make_spiral_function(jax.random.PRNGKey(2), num_samples=80, noise=0.01)
    model = create_tnkm(
        TNKMLibraryConfig(input_dim=2, feature_dim=6, tt_rank=3),
        seed=3,
    )
    history = train_library_tnkm(
        model,
        X,
        y,
        TNKMLibraryTrainConfig(
            learning_rate=3e-2,
            num_epochs=20,
            batch_size=16,
        ),
    )
    assert history[-1] < history[0]


def test_library_spiral_data_shapes():
    X, y = make_spiral_function(jax.random.PRNGKey(4), num_samples=60)
    assert X.shape == (60, 2)
    assert y.shape == (60,)
