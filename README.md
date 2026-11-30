# Deep Tensor Network Kernel Machine (DeepTNKM)

This repository contains a modular JAX implementation of stacked Tensor-Train
Kernel Machine (TNKM) layers. It keeps the existing educational and library
TNKM baselines and adds a reusable `deep_tnkm` package for function
approximation, end-to-end training, block Gauss-Newton ALS, and auxiliary-
coordinate training.

The main layer is

```text
z_l = activation(TNKM(z_(l-1))) + optional residual(z_(l-1))
TNKM(z) = A_1(u_1) A_2(u_2) ... A_D(u_D)
A_d(u_d) = sum_i phi_i(u_d) G_d[:, i, :]
```

The default right-to-left contraction avoids an explicit full tensor.

## Dependency map

The project reuses the following installed `tnkm` abstractions:

- `tnkm.features.PolyFeature` / `tnkm.features.ProductFeatures` for the library
  TNKM baseline and polynomial feature concept
- `tnkm.models.TTKM` for the efficient single-TT scalar regression baseline
- `tnkm.optim.train_grad` for the external gradient-training implementation
- `tnkm.optim.train_als` for the scalar TT ALS implementation
- `tnkm.tn.TTNetwork` for TT shape and core initialization conventions
- `tnkm.utils.linalg.khatri_rao_row` for local least-squares design matrices

The new `deep_tnkm` package adds stacked multi-output TT layers, JAX pytree
parameters, right-to-left sweeping, modular feature maps and activations,
projection residuals, Adam training, block GN-ALS, and MAC-style training.

## Installation

Install [uv](https://docs.astral.sh/uv/) and create the reproducible environment:

```powershell
uv sync
```

Run the DeepTNKM regression example:

```powershell
uv run python examples/train_deep_tnkm.py
```

Run tests:

```powershell
uv run pytest
```

## Quick start

```python
import jax
import jax.numpy as jnp

from deep_tnkm import DeepTNKM, AdamTrainer
from deep_tnkm.configs import ModelConfig, TrainingConfig

config = ModelConfig(
    input_dim=1,
    output_dim=1,
    hidden_width=8,
    feature_dim=8,
    tt_rank=6,
    depth=3,
)
model = DeepTNKM(config)
x = jnp.linspace(-1.0, 1.0, 200)[:, None]
y = jnp.sin(2.0 * jnp.pi * x[:, 0])

trainer = AdamTrainer(
    model,
    TrainingConfig(num_epochs=200, batch_size=32, learning_rate=1e-2),
)
trainer.fit(x, y)
print(trainer.evaluate(x, y))
```

## Training methods

- **Adam**: end-to-end JAX/Optax autodiff training.
- **GN-ALS**: block Gauss-Newton updates over TT cores with adaptive damping.
- **MAC**: alternating W-step/Z-step interface, using the Adam W-step in the
  initial implementation.

Both trainers expose `fit()`, `step()`, `evaluate()`,
`save_checkpoint()`, and `load_checkpoint()`.

## Reproducibility

Pass a JAX PRNG key to `init_params()`, select `float32` or `float64`, and set
the seed in `TrainingConfig`. Use `uv sync --locked` for a lockfile-exact
environment.

## Project structure

```text
src/deep_tnkm/
  configs.py       dataclass configurations
  features.py      polynomial, Legendre, Fourier, custom maps
  activations.py   identity, tanh, ReLU
  layers.py        shared-core multi-output TNKM layer
  models.py        stacked DeepTNKM model
  contractions.py  RTL sweep, scan, canonicalization
  training.py      Adam, GN-ALS, MAC trainers
  diagnostics.py   ranks, singular values, FLOP estimates
  utils.py         mixed-canonical TT utilities
```

## Benchmark functions

The `deep_tnkm.experiments` module provides reproducible one-dimensional sine,
polynomial-plus-sine, and three-dimensional regression targets.

## Citation

If this implementation is used in research, cite the Tensor Train and Tensor
Network Kernel Machine literature and the AlbMLpy `tnkm` project:

```text
https://github.com/AlbMLpy/tnkm
```

## Future research directions

- True JAX-implicit block GN normal equations using JVP/VJP/linear transpose
- Exact auxiliary-coordinate Z-step batching
- Quantized TT feature compression
- CP decomposition backend
- Full mixed-canonical sweep scheduling

## Setup with uv

Install `uv`, then run:

```powershell
uv sync
uv run python examples/train_mlp.py
```

`pyproject.toml` defines the Python version and all runtime/development
dependencies. `uv sync` creates `.venv` and installs the project and development
tools consistently.

## Run tests

```powershell
uv run pytest
```

## MLP math

For a batch `X` of shape `(batch_size, input_size)`, the network is:

```text
H1 = ReLU(X @ W1 + b1)
H2 = ReLU(H1 @ W2 + b2)
Z  = H2 @ W3 + b3
P  = softmax(Z)
```

The trainable parameters are `W1`, `b1`, `W2`, `b2`, `W3`, and `b3`.
For integer labels `y`, the mean cross-entropy loss is:

```text
L = -mean(log(P[batch_index, y]))
```

The implementation uses `jax.nn.log_softmax` instead of explicitly forming
probabilities and taking `log(probability)`, avoiding numerical underflow.

JAX concepts used here:

- `jax.jit` compiles repeated pure functions for efficient execution.
- `jax.value_and_grad` returns both a loss and the gradients needed for
  backpropagation.
- `jax.random.split` creates independent random streams instead of implicit
  global random state.
- Pytrees (`Params`) let JAX transform nested tuples and arrays as one object.

## TNKM

The TNKM baseline and theory are documented in
[`tnkm/README.md`](tnkm/README.md). Its implementation is modular under
[`src/tnkm/`](src/tnkm/) and can be trained with:

```powershell
uv run python examples/train_tnkm_scratch.py
```

Two TNKM implementations are available:

- `tnkm_scratch`: educational implementation that exposes the TT contraction.
- `tnkm_library`: efficient implementation using the external `tnkm` package.

Run the library version:

```powershell
uv run python examples/train_tnkm_library.py
```
