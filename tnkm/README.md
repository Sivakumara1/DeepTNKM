# Tensor Network Kernel Machines (TNKM)

This folder documents the TNKM baseline. The implementation lives in
[`src/tnkm_scratch/`](../src/tnkm_scratch/) and the runnable example is
[`examples/train_tnkm_scratch.py`](../examples/train_tnkm_scratch.py).

## 1. Mathematical objects

- `x` is an input vector in `R^d`.
- `phi(x_i)` is a fixed local feature vector in `R^m`. It replaces the scalar
  coordinate by a coordinate-local basis, implemented with Chebyshev polynomials.
- `Phi(x) = phi(x_1) tensor ... tensor phi(x_d)` is a rank-one tensor in
  `(R^m)^tensor d`. It has `m^d` entries.
- `W` is a weight tensor with the same full shape. A Tensor Train represents it
  by `d` small cores rather than storing `m^d` entries.
- Core `G_k` has shape `(r_(k-1), m, r_k)`. `r_0=r_d=1`; intermediate ranks
  control the TT bond dimension.
- The TT rank is the size of a bond between adjacent tensor dimensions.
  Larger ranks permit more correlations and more parameters.
- The scalar output is `f(x) = <W, Phi(x)>`.

## 2. Forward pass derivation

For a TT tensor,

```text
W[i1,...,id] = sum_(a1,...,a(d-1))
               G1[1,i1,a1] G2[a1,i2,a2] ... Gd[a(d-1),id,1].
```

The inner product contracts every physical feature index:

```text
f(x) =
sum_(i1,...,id)
  [G1[1,i1,a1] ... Gd[a(d-1),id,1]]
  [phi_1[i1] ... phi_d[id]].
```

Move the feature-core contractions coordinate by coordinate. Starting with
`s_0 = [1]`, for core `k`:

```text
s_k[b] = sum_(a,j) s_(k-1)[a] phi_k[j] G_k[a,j,b].
```

Shapes:

```text
s0          (1,)
phi_k       (m,)
Gk          (r_(k-1), m, r_k)
s_(k-1)     (r_(k-1),)
s_k         (r_k,)
after Gd    (1,)
```

The final scalar is `s_d[0]`. `einsum("a,j,ajb->b", ...)` implements the
contraction above.

## 3. Why the tensor-product feature is exponential

Each coordinate has `m` basis coefficients. The Kronecker tensor product has
`m^d` coefficients:

```text
Phi(x)[i1,...,id] = product_k phi_k[i_k].
```

Forming or storing it costs `O(m^d)`. TT contraction is linear in `d` and
polynomial in the bounded rank:

```text
O(d m r^2)
```

per sample for uniform rank `r`, ignoring vectorization.

## 4. Kernel interpretation

The TT may be viewed as a linear model in a tensor feature Hilbert space:

```text
f(x) = <W, Phi(x)>.
```

A pairwise kernel can also be defined by

`K(x,z) = <Phi(x), Phi(z)> = product_i <phi(x_i), phi(z_i)>`.

This TNKM uses the finite feature map directly and learns a TT weight tensor;
it does not require constructing a Gram matrix. The tensorized feature map
generates separable high-degree interactions, while the TT rank controls the
weight tensor's effective correlations.

## 5. JAX implementation map

- `LocalFeatureMap` maps each coordinate to `R^m`.
- `TTParameters` owns a tuple of TT cores.
- `forward_single` performs the left-to-right TT contraction.
- `forward_batch` uses `jax.vmap`.
- `lax.scan` walks cores without forming the full tensor.
- `mse_loss` and `binary_cross_entropy` are numerical losses.
- `train_step` uses `jax.value_and_grad`, `optax`, and JIT.
- `train` performs shuffled mini-batch updates.

For every TT core `Gk`, reverse-mode autodiff traverses the einsum and the
scan's reverse contraction. JAX builds the computational graph and computes

```text
dL/dGk
```

without manual derivatives. The contraction graph stores needed intermediates
for reverse pass, so runtime is about `O(d m r^2)` and memory has rank/batch
and core-activation implications.

## 6. Validation

Run:

```powershell
uv run python examples/train_tnkm_scratch.py
uv run pytest
```

The tests cover feature-map values and shapes, TT initialization, forward
dimensions, finite gradients, training loss decrease, and synthetic data.

## 7. Computational graph and tensor-network views

The computational graph is:

```text
x -> map_vector -> phi_1,...,phi_d
                              \
G1, G2,... -> scan of einsums -> loss
                              /
batch targets ----------------'
```

The tensor-network view is a chain of nodes `G1--G2--...--Gd`, with an
open physical leg on each core carrying `phi_k[j]`. Each contraction removes
that core and propagates a bond vector to the next core.

For each `Gk`, reverse-mode JAX creates the derivative of the full loss with
respect to that core. This reuses all right and left environment contractions
implicitly. No manual gradient derivation is needed. JIT compiles the primitive
operations and `value_and_grad` traces them together.

## 8. Research interpretation

- **Feature extraction:** `LocalFeatureMap` and the tensor product create
  `Phi(x)`.
- **Weights:** the TT cores are trainable coefficients of a linear model in
  the tensor feature space.
- **Kernel assumptions:** the finite feature map defines an inner product and
  induces the separable kernel
  `K(x,z)=product_i <phi(x_i),phi(z_i)>`.
- **Neural-network assumptions:** optimization is by differentiable
  loss minimization, with JAX autodiff and mini-batch gradient updates.
- A single TNKM layer is a linear span in one fixed feature space. TT rank
  changes which multilinear correlations are available, but it cannot learn
  a hierarchical nonlinear feature representation.
- Rank growth increases parameters, expressivity, and capacity for overfitting.
  For a uniform rank `r`, parameters scale as
  `O(d m r^2)`, dominated by the TT core interior.

Per-sample complexity is `O(d m r^2)`; a batch costs `O(B d m r^2)`. Memory
for forward activations is about `O(B d r)` plus `O(d m r^2)` for cores.

| Representation | Parameters / evaluation |
|---|---|
| Explicit polynomial features | `O(m^d)` |
| Standard kernel method | `O(N^2)` Gram setup; `O(N)` prediction |
| TNKM | `O(d m r^2)` plus `O(d m r^2)` parameters |
| Dense d-input, H-hidden MLP | `O(dH + H^2)` typically |

## 9. Future Deep TNKM interface

For a later Deep TNKM, expose a TNKM layer interface conceptually as:

```text
forward(params, feature_map, X) -> output
initialize(key, config) -> params
```

Reuse without modification:

- `LocalFeatureMap`
- `mse_loss`
- `binary_cross_entropy`
- the batch `vmap` pattern
- JIT and `value_and_grad` concepts

Require minor modification:

- `TTParameters` if storing a multi-layer pytree
- `forward_single` if the output becomes a hidden feature vector
- `train_step` if loss or output dimensions change

Require redesign:

- `TNKMConfig.output_dim=1` behavior for one hidden block
- the explicit core contraction if TNKM layers are stacked with nonlinearities
- any kernel interpretation using only a final scalar output

A Deep TNKM can turn the scalar contraction into a vector of `H` hidden outputs
and apply a separate final TNKM or linear readout. Multiple layer params would
be a JAX pytree such as `tuple[TTParameters, ...]`, allowing standard
reverse-mode autodiff to traverse the complete stack naturally.
