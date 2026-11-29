# TNKM library implementation

This implementation uses the external AlbMLpy `tnkm` package declared in
`pyproject.toml`. It provides a separate, efficient baseline while the
`tnkm_scratch` package preserves the explicit educational contraction.

## Modules

- `src/tnkm_library/model.py`: constructs `PolyFeature` maps and `TTKM`.
- `src/tnkm_library/data.py`: uses the same 2D function-approximation style.
- `src/tnkm_library/train.py`: adapts `DataLoader`, Optax, JIT, and `train_grad`.
- `examples/train_tnkm_library.py`: runnable 2D example.
- `tests/test_tnkm_library.py`: shapes, gradients, and loss-decrease checks.

## Efficient data path

```text
X (N, d)
  -> ProductFeatures
  -> JIT-compiled TT contractions
  -> predict (N,)
  -> tnkm.make_loss
  -> tnkm.train_grad
```

The external package owns feature batching and TT prediction. It also constructs
L2-regularized MSE losses and JIT-compiled gradient updates. This avoids
reimplementing optimized library internals while keeping setup and training
modular.
