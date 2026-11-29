import jax
import jax.numpy as jnp

from tnkm_scratch.data import make_scalar_function, make_spiral_function
from tnkm_scratch.losses import binary_cross_entropy, mse_loss
from tnkm_scratch.model import (
    LocalFeatureMap,
    TNKMConfig,
    TTParameters,
    contraction_trace,
    forward_batch,
    forward_single,
)
from tnkm_scratch.train import TrainConfig, train


def test_feature_map_shapes_and_values():
    feature_map = LocalFeatureMap(feature_dim=5, basis="chebyshev")
    phi = feature_map.map_vector(jnp.asarray([0.0, 0.5], dtype=jnp.float32))
    assert phi.shape == (2, 5)
    assert jnp.all(jnp.isfinite(phi))
    assert jnp.allclose(phi[0], jnp.asarray([1.0, 0.0, -1.0, 0.0, 1.0]))


def test_tt_initialization_has_boundary_and_internal_ranks():
    config = TNKMConfig(input_dim=3, feature_dim=4, tt_rank=2)
    params = TTParameters.initialize(jax.random.PRNGKey(0), config)
    assert params.ranks == (1, 2, 2, 1)
    assert tuple(core.shape for core in params.cores) == (
        (1, 4, 2),
        (2, 4, 2),
        (2, 4, 1),
    )
    assert jnp.all(jnp.isfinite(params.stack()))


def test_forward_pass_and_contraction_dimensions():
    config = TNKMConfig(input_dim=3, feature_dim=4, tt_rank=2)
    feature_map = LocalFeatureMap(feature_dim=4)
    params = TTParameters.initialize(jax.random.PRNGKey(1), config)
    x = jnp.asarray([0.1, -0.2, 0.3], dtype=jnp.float32)

    single = forward_single(params, feature_map, x)
    batch = forward_batch(params, feature_map, jnp.stack([x, x]))
    assert single.shape == ()
    assert batch.shape == (2,)
    assert jnp.all(jnp.isfinite(batch))

    trace = contraction_trace(params, feature_map, x)
    assert trace[0] == ("x", (3,))
    assert trace[1] == ("phi", (3, 4))
    assert trace[-1] == ("f(x)", (1,))


def test_loss_functions_and_gradients_are_well_defined():
    config = TNKMConfig(input_dim=1, feature_dim=6, tt_rank=3)
    feature_map = LocalFeatureMap(feature_dim=6)
    params = TTParameters.initialize(jax.random.PRNGKey(2), config)
    X = jnp.asarray([[-0.5], [0.0], [0.5]], dtype=jnp.float32)
    y = jnp.asarray([0.0, 1.0, 0.0], dtype=jnp.float32)

    mse = mse_loss(forward_batch(params, feature_map, X), y)
    bce = binary_cross_entropy(forward_batch(params, feature_map, X), y)
    assert jnp.isfinite(mse)
    assert jnp.isfinite(bce)

    def scalar_loss(tt_params):
        predictions = forward_batch(tt_params, feature_map, X)
        return mse_loss(predictions, y)

    gradients = jax.grad(scalar_loss)(params)
    assert len(gradients.cores) == 1
    assert bool(jnp.all(jnp.isfinite(gradients.cores[0])))
    assert bool(jnp.any(jnp.abs(gradients.cores[0]) > 1e-12))


def test_training_loss_decreases():
    X, y = make_scalar_function(jax.random.PRNGKey(3), num_samples=80, noise=0.01)
    split = 64
    config = TNKMConfig(input_dim=1, feature_dim=10, tt_rank=4)
    feature_map = LocalFeatureMap(feature_dim=10)
    params = TTParameters.initialize(jax.random.PRNGKey(4), config)
    params, history = train(
        params,
        feature_map,
        X[:split],
        y[:split],
        TrainConfig(learning_rate=5e-2, num_epochs=30, batch_size=16),
        jax.random.PRNGKey(5),
    )
    assert history[-1] < history[0]


def test_function_approximation_data_shapes():
    x_scalar, y_scalar = make_scalar_function(jax.random.PRNGKey(6), num_samples=50)
    x_spiral, y_spiral = make_spiral_function(jax.random.PRNGKey(7), num_samples=60)
    assert x_scalar.shape == (50, 1)
    assert y_scalar.shape == (50,)
    assert x_spiral.shape == (60, 2)
    assert y_spiral.shape == (60,)
