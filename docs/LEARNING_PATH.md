# All-Ages Learning Path — `Math-for-ML`

This repository is intentionally designed so **anyone from a curious 12-year-old to a senior AI engineer** can learn at their own pace without hitting a wall of unexplained notation.

---

## Track A — Curious Beginners & Teens (Ages 12+, Zero Setup)

Start by **playing** before reading a single equation!

1. Open the **[Live Interactive Visual Playground](https://joao-pedro-mb.github.io/Math-for-ML/)** directly in your browser (laptop, Chromebook, or tablet).
2. Try these 4 mini-challenges:
   - **Mirror Bear Lab:** Drag basis vectors `b₁` and `b₂` until they almost point in the same direction. Notice the shaded area (`det(B)`) shrinks to zero!
   - **PageRank Lab:** Turn on *Geoff's Spider Trap*, slide Damping `d` to `1.00`, and click *Converge (×50)* — watch Geoff steal almost all 100 explorers! Now slide `d` to `0.85` to rescue the web.
   - **Canyon Race Lab:** Click high up on the valley wall and compare why plain **SGD (red)** zig-zags wildly while **Adam (green)** glides smoothly to the bottom.
   - **PCA Shadow Lab:** Rotate the line until the **red shadow error lines** are as short as possible, then click **+ Add Outlier** to see how one extreme point pulls the best-fit line!
3. Read **Layer 1 ("Everyday Intuition")** in Notebooks `1.3` (Reflecting Bear), `1.4` (PageRank), `2.1` (Gradient Descent), and `3.4` (PCA), or click **"Open in Colab"** to tweak sliders and colors!

---

## Track B — University Students (CS, Data Science, Math & Engineering)

Follow the full Imperial College London Coursera progression in order (`1.1 → 3.4`), running every invariant check:

| Week | Notebooks | Core Mathematical Invariants You Verify in Code |
| :---: | :--- | :--- |
| **1** | `1.1`, `1.2` | Partial pivoting, $\kappa(\mathbf{X}^T\mathbf{X})$, Modified vs. Classical Gram-Schmidt $\|\mathbf{Q}^T\mathbf{Q}-\mathbf{I}\|_F$ |
| **2** | `1.3`, `1.4` | Reflection $\mathbf{T}^2=\mathbf{I}, \det(\mathbf{T})=-1$; Markov stochasticity & sparse `csc_array` power iteration |
| **3** | `2.1`, `2.2` | Analytical $\nabla \chi^2$ vs. `jax.value_and_grad` (`<1e-14`), Matrix Chain Rule + finite-difference gradient check |
| **4** | `3.1`, `3.2` | Affine laws $\mathbf{A}\boldsymbol{\mu}+\mathbf{b}$, $\mathbf{A}\mathbf{S}\mathbf{A}^T$; clipped `arccos` & Cosine vs. $L_2$ RAG search |
| **5** | `3.3`, `3.4` | Projection idempotence $\mathbf{P}^2=\mathbf{P}=\mathbf{P}^T$; 4-way PCA parity (Primal, High-$D$ Dual, SVD, Randomized SVD) |

---

## Track C — Practicing ML & AI Engineers (2026 Production Refresh)

Start from the terminal in 2 commands:

```bash
uv sync --dev
uv run math-for-ml tour
```

Then inspect the deep modules under `src/math_for_ml/` to see how classic foundations map onto the **2026 scientific ML stack**:
- **Backend-Agnostic Python Array API (`src/math_for_ml/array_api.py`):** Write cosine retrieval, subspace projection, and thin-SVD PCA once using `array_api_compat.array_namespace` and run identically on **NumPy 2.5** and **JAX 0.12** tensors.
- **Autodiff & XLA JIT (`src/math_for_ml/calculus.py`):** Compare `einops.einsum` manual matrix backprop against `jax.value_and_grad` (`~1e-17` float64 parity!) and `jax.lax.scan` XLA-compiled Adam.
- **Web-Scale Sparse Arrays (`src/math_for_ml/linear_algebra.py`):** Modern `scipy.sparse.csc_array` PageRank running on 10,000 nodes / 53k edges in `< 2 ms`.
- **High-Dimensional Statistics (`src/math_for_ml/pca.py`):** Dual $O(N^3)$ Gram PCA vs. `scikit-learn 1.9` Randomized SVD and `LedoitWolf` shrinkage covariance when $D > N$.
