# NN

This project starts with a modular, from-scratch JAX implementation of a
three-layer multilayer perceptron (MLP). The current implementation is meant
for learning: shapes, equations, initialization, loss, and JIT behavior are
documented close to the code.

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
