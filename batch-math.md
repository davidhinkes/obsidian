# Batch Input/Output Migration — Math

Convention: **X** is (B×n) and **Y** is (B×m), where B is the batch size.

---

## Interface change

```
// current — one example at a time
F(dst *VecDense, x Vector, h []float64)
D(dLdX *VecDense, dLdH *VecDense, dLdY Vector, x Vector, h []float64)

// batch — B examples at once
F(dst *Dense, X *Dense, h []float64)           // X: (B×n), dst: (B×m)
D(dLdX *Dense, dLdH *VecDense, dLdY *Dense, X *Dense, h []float64)
//              ^^^^^^^^ still a vector — summed over the batch
```

`dLdH` stays `*VecDense` because the model owns one flat weight vector regardless of batch size. Each layer is now responsible for summing the per-example weight gradients internally.

---

## Perceptron

**Current (GEMV):** `y = Wx` — one matrix-vector multiply per example.

```
Forward:  y = W·x                       (m,) = (m×n)·(n,)
Backward: dLdX = Wᵀ·dLdY               (n,) = (n×m)·(m,)
          dLdW_ij = dLdY_i · x_j        outer product, one example
```

**Batch (GEMM):** All B examples in one call.

```
Forward:  Y = X·Wᵀ                      (B×m) = (B×n)·(n×m)
Backward: dLdX = dLdY·W                 (B×n) = (B×m)·(m×n)
          dLdW = dLdYᵀ·X               (m×n) = (m×B)·(B×n)
```

### Deriving dLdX from the chain rule

Start from the forward pass written component-wise. W is (m×n), X is (B×n), Y is (B×m):

```
Y_bi = Σ_j  X_bj · W_ij
```

We want ∂L/∂X_bj. Apply the chain rule, summing over every output that X_bj influences. Since Y_bi depends on X_bj (they share index j), but Y_bi does *not* depend on X_b'j for b' ≠ b (different batch rows are independent), the sum is only over the output dimension i:

```
∂L/∂X_bj = Σ_i  (∂L/∂Y_bi) · (∂Y_bi/∂X_bj)
```

The two factors are:

```
∂L/∂Y_bi   = dLdY_bi                    (given — the upstream gradient)
∂Y_bi/∂X_bj = W_ij                      (differentiate Σ_k X_bk·W_ik w.r.t. X_bj;
                                          only the k=j term survives)
```

Substituting:

```
dLdX_bj = Σ_i  dLdY_bi · W_ij
```

Reading this as a matrix product: the sum is over i, which is the column index of dLdY and the row index of W. That is exactly the definition of matrix multiplication `(dLdY · W)_bj = Σ_i dLdY_bi · W_ij`:

```
dLdX = dLdY · W                         (B×n) = (B×m) · (m×n)  ✓
```

**Equivalence to the single-example formula.** Fix one batch row b and read the same sum as a dot product between row b of dLdY and column j of W:

```
dLdX_bj = Σ_i  W_ij · dLdY_bi  =  (Wᵀ · dLdY_b)_j
```

That's exactly the current code's `dLdX = Wᵀ · dLdY` applied to one example. The batch formula `dLdY · W` computes all B of these row-level GEMVs in a single GEMM.

The `dLdW` line is the key win. Currently `train.go:28-33` loops over B examples, computing one outer product each and accumulating with `dLdW.AddVec`. The batch version replaces that entire loop with a single **GEMM** — the matrix multiply `dLdYᵀ·X` *is* the sum of B outer products:

```
dLdYᵀ·X = Σ_b  dLdY_b ⊗ x_b
```

This is exactly the identity `(AB)_ij = Σ_k A_ik B_kj` where the summation over k (the batch index) performs the accumulation for free.

---

## Bias

**Current:** `y = x + b`, `dLdX = dLdY`, `dLdB = dLdY`.

**Batch:**

```
Forward:  Y_bi = X_bi + b_i             broadcast add across rows
Backward: dLdX = dLdY                   (B×n), copy
          dLdB_i = Σ_b dLdY_bi          column sum: (n,) = 1ᵀ·dLdY
```

The column sum `1ᵀ · dLdY` is a single GEMV. Currently the gradient accumulation `dLdW.AddVec(dLdW, dLdWi)` in the train loop does this summation one-at-a-time.

---

## Scalar

**Current:** `y_i = x_i · h_i`, element-wise.

**Batch:**

```
Forward:  Y_bi = X_bi · h_i             broadcast element-wise multiply
Backward: dLdX_bi = dLdY_bi · h_i       broadcast element-wise multiply
          dLdH_i = Σ_b (dLdY_bi · X_bi) dot product per column
```

The weight gradient is a column-wise dot product. In gonum terms, that's element-wise multiply `dLdY ⊙ X` then column sum — two operations but entirely vectorizable.

---

## Sigmoid / ReLU (staticFunc)

**Current:** `y_i = σ(x_i)`, `dLdX_i = dLdY_i · σ'(x_i)`.

**Batch:**

```
Forward:  Y_bi = σ(X_bi)                element-wise, trivially batched
Backward: dLdX_bi = dLdY_bi · σ'(X_bi)  element-wise, trivially batched
```

No weights, so no aggregation. The math is identical, just applied to a matrix instead of a vector. The element-wise loop becomes a loop over B×n elements (or a gonum `Apply`).

---

## Radial

**Current:** `y_i = ||x - w_i||`.

**Batch:**

```
Forward:  Y_bi = ||X_b - w_i||          B×m distances
Backward: dLdX_bj += dLdY_bi · (X_bj - w_ij) / Y_bi    (B×n)
          dLdW_ij = Σ_b -dLdY_bi · (X_bj - w_ij) / Y_bi
```

Let `D_bi` = `(X_b - w_i)` (the difference vector for example b, center i) and `S_bi = dLdY_bi / Y_bi`. Then:

```
dLdW_ij = -Σ_b S_bi · D_bij
```

This is a weighted sum of difference vectors — expressible as a matrix product on the reshaped tensors, though it doesn't reduce as cleanly to a single BLAS call as Perceptron does.

---

## Serial

The math doesn't change, but the **intermediate activation** grows from a vector to a matrix:

```
Current:  y = left(x),         shape (k,)     ← one vector cached for backward
Batch:    Y_mid = left(X),     shape (B×k)    ← entire batch cached for backward
```

The backward pass chains the same way:

```
dLdY_mid = right.D(dLdY, Y_mid, ...)     (B×k)
dLdX     = left.D(dLdY_mid, X, ...)      (B×n)
```

Memory cost scales linearly with B for each serial node in the recursion. For a deep Serial chain with L layers, you store L intermediate matrices of shape (B × width).

---

## Train loop

The current loop in `train.go`:

```go
for i, x := range xs {
    model.Eval(y, x)                        // one GEMV per layer
    loss += lossFunction.F(dLdY, y, yHats[i])
    model.layer.D(dLdX, dLdWi, dLdY, x, model.weights)
    dLdW.AddVec(dLdW, dLdWi)               // manual accumulation
}
dLdW.ScaleVec(1./float64(n), dLdW)
```

Becomes:

```go
model.layer.F(Y, X, model.weights)          // one GEMM per layer
loss := lossFunction.F(dLdY, Y, YHat)       // batch loss
model.layer.D(dLdX, dLdW, dLdY, X, model.weights)  // accumulation inside GEMM
dLdW.ScaleVec(1./float64(n), dLdW)
```

The entire example loop vanishes. Gradient accumulation moves from Go-level iteration into BLAS.

---

## Where the speedup comes from

| | Current | Batch |
|---|---|---|
| Perceptron forward | B × GEMV (level-2 BLAS) | 1 × GEMM (level-3 BLAS) |
| Perceptron backward dLdX | B × GEMV | 1 × GEMM |
| Perceptron backward dLdW | B × outer product + B adds | 1 × GEMM |
| Bias backward dLdB | B × vector adds | 1 × column sum |
| Go loop overhead | B iterations | 0 |

Level-2 BLAS (GEMV) has O(n²) ops on O(n²) data — arithmetic intensity ~1. Level-3 BLAS (GEMM) has O(n³) ops on O(n²) data — arithmetic intensity ~n. GEMM saturates CPU caches and SIMD pipelines in a way that GEMV cannot. For batch size B with layer width n, you go from B separate O(mn) calls to one O(Bmn) call that the BLAS library can tile and vectorize optimally.

---

## The cost

- **Memory**: you store full (B×width) intermediate matrices at each serial node instead of one vector. For a 5-layer network with width 64 and batch 128, that's 5 × 128 × 64 × 8 bytes = 320 KB — negligible.
- **Interface complexity**: `LossFunction` also needs a batch variant. The `matrixpool` needs `Dense` pools keyed on (rows, cols) instead of just length.
- **Radial doesn't simplify as cleanly** — it's inherently per-example-per-center, so the batch version is still a double loop (though the inner work can be vectorized).
