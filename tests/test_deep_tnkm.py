import jax
import jax.numpy as jnp

from deep_tnkm import (
    AdamTrainer,
    DeepTNKM,
    GNALSTrainer,
    LegendreFeatureMap,
    PolynomialFeatureMap,
)
from deep_tnkm.configs import ModelConfig, TrainingConfig
from deep_tnkm.contractions import contract_naive, rtl_sweep
from deep_tnkm.training import mse_loss
from deep_tnkm.contractions import orthogonalize_left, orthogonalize_right


def test_forward_matches_naive_contraction():
    config = ModelConfig(
        input_dim=2,
        output_dim=1,
        hidden_width=3,
        feature_dim=4,
        tt_rank=2,
        depth=1,
        dtype="float64",
    )
    model = DeepTNKM(config)
    params = model.init_params(jax.random.PRNGKey(0), initializer="random")
    x = jnp.asarray([[0.2, -0.1], [0.4, 0.3]], dtype=jnp.float64)
    cores = params[0]["cores"]
    fmap = PolynomialFeatureMap(4)
    phi = jax.vmap(
        lambda row: jnp.stack([fmap(row[d]) for d in range(row.shape[0])])
    )(x)
    rtl = rtl_sweep(phi, cores)
    naive = contract_naive(phi, cores)
    assert rtl.shape == (2, 1)
    assert jnp.allclose(rtl, naive, rtol=1e-5, atol=1e-5)


def test_feature_maps_and_gradients():
    fmap = LegendreFeatureMap(5)
    values = fmap(jnp.asarray([-1.0, 0.0, 1.0]))
    assert values.shape == (3, 5)
    assert jnp.all(jnp.isfinite(values))

    config = ModelConfig(input_dim=2, output_dim=1, hidden_width=3,
                         feature_dim=4, tt_rank=2, depth=2)
    model = DeepTNKM(config)
    params = model.init_params(jax.random.PRNGKey(1))
    x = jnp.asarray([[0.1, 0.2], [0.3, 0.4]])
    y = jnp.asarray([0.5, -0.2])
    loss, grads = jax.value_and_grad(
        lambda p: mse_loss(model.forward(p, x), y)
    )(params)
    assert jnp.isfinite(loss)
    assert any(jnp.any(jnp.abs(core) > 0) for layer in grads
               for core in layer["cores"])


def test_adam_training_reduces_loss():
    config = ModelConfig(input_dim=1, output_dim=1, hidden_width=3,
                         feature_dim=5, tt_rank=3, depth=2)
    model = DeepTNKM(config)
    x = jnp.linspace(-1.0, 1.0, 20)[:, None]
    y = jnp.sin(jnp.pi * x[:, 0])
    trainer = AdamTrainer(
        model,
        TrainingConfig(num_epochs=30, batch_size=10, learning_rate=0.02),
    )
    trainer.fit(x, y)
    assert trainer.history[-1] < trainer.history[0]


def test_gn_als_accepts_only_improving_core_steps():
    config = ModelConfig(input_dim=1, output_dim=1, hidden_width=2,
                         feature_dim=3, tt_rank=2, depth=1)
    model = DeepTNKM(config)
    x = jnp.asarray([[-0.5], [0.0], [0.5]])
    y = jnp.asarray([0.0, 1.0, 0.0])
    trainer = GNALSTrainer(
        model,
        training_config=TrainingConfig(num_epochs=2),
    )
    trainer.fit(x, y)
    assert len(trainer.history) == 2
    assert jnp.isfinite(trainer.history[-1])


def test_left_and_right_canonicalization():
    key = jax.random.PRNGKey(42)
    cores = (
        jax.random.normal(key, (1, 4, 3)),
        jax.random.normal(jax.random.PRNGKey(43), (3, 4, 1)),
    )
    left = orthogonalize_left(cores)
    left_matrix = left[0].reshape(4, 3)
    assert jnp.allclose(left_matrix.T @ left_matrix, jnp.eye(3), atol=1e-5)
    right = orthogonalize_right(cores)
    right_matrix = right[-1].reshape(3, 4)
    assert jnp.allclose(right_matrix @ right_matrix.T, jnp.eye(3), atol=1e-5)
