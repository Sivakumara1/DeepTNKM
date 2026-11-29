import jax
import jax.numpy as jnp

from nn.data import make_spiral
from nn.mlp import MLPConfig, accuracy, initialize_mlp, mlp_forward


def test_mlp_output_shape_and_finite_values():
    key = jax.random.PRNGKey(0)
    config = MLPConfig(input_size=4, hidden_size=8, num_classes=3)
    params = initialize_mlp(key, config)
    logits = mlp_forward(params, jnp.ones((10, 4), dtype=jnp.float32))

    assert logits.shape == (10, 3)
    assert bool(jnp.all(jnp.isfinite(logits)))


def test_accuracy_is_in_unit_interval():
    key = jax.random.PRNGKey(1)
    config = MLPConfig(input_size=2, hidden_size=4, num_classes=2)
    params = initialize_mlp(key, config)

    value = accuracy(
        params,
        jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float32),
        jnp.asarray([0, 1], dtype=jnp.int32),
    )
    assert 0.0 <= float(value) <= 1.0


def test_spiral_data_has_matching_feature_and_label_shapes():
    x, y = make_spiral(jax.random.PRNGKey(2), num_classes=3, points_per_class=20)

    assert x.shape == (60, 2)
    assert y.shape == (60,)
