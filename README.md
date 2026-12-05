<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./assets/hero-light.svg">
  <img alt="Mathematics for Machine Learning — All-Ages Visual Math Lab & 2026 Modern ML Stack" src="./assets/hero-dark.svg" width="100%">
</picture>

<p align="center">
  <a href="https://github.com/Joao-Pedro-MB/Math-for-ML/actions/workflows/ci.yml"><img src="https://github.com/Joao-Pedro-MB/Math-for-ML/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://joao-pedro-mb.github.io/Math-for-ML/"><img src="https://img.shields.io/badge/Interactive_Lab-Play_Live-2563EB.svg" alt="Live Interactive Lab"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-059669.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB.svg" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/Stack-NumPy%202.5%20%7C%20JAX%200.12%20%7C%20SciPy%201.18%20%7C%20sklearn%201.9-7C3AED.svg" alt="2026 Scientific ML Stack">
  <img src="https://img.shields.io/badge/Web_Lab-TypeScript%207%20%7C%20Vite%208-D97706.svg" alt="TypeScript 7 + Vite 8">
</p>

**An all-ages, intuition-first laboratory and modern 2026/2027 engineering curriculum inspired by Imperial College London's [*Mathematics for Machine Learning*](https://www.coursera.org/specializations/mathematics-machine-learning) specialization.**

Every topic climbs a **3-Layer Learning Ladder**:
1. **Everyday Intuition (Ages 12+):** Visual analogies and zero-install browser sandboxes anyone can explore immediately.
2. **Clean Mathematics & Glass-Box Code:** Explicit tensor shapes, mathematical invariant tests, and transparent from-scratch implementations.
3. **Real-World AI/ML Experiments + 2026 Production Stack:** Direct side-by-side bridges to **Python Array API (`array-api-compat`)**, **JAX `0.12` (`value_and_grad`, `@jax.jit`)**, **SciPy `1.18` (`sparse.csc_array`)**, **`scikit-learn 1.9` (`Randomized SVD`, `LedoitWolf`)**, and **`einops`**.

> **[Launch the Live Interactive Visual Playground →](https://joao-pedro-mb.github.io/Math-for-ML/)**  
> Drag basis vectors to reflect Panda Bear, trap or rescue PageRank surfers from Geoff's spider trap, race SGD vs. Momentum vs. Adam inside a steep canyon, and rotate 2D PCA shadow lines live in your browser!

---

## Visual Tour of the Real-World Experiments

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="./assets/figures/01_linear_algebra_showcase.png" alt="Hilbert Gram-Schmidt stability and Collinear Sensor Ridge Regression" width="100%" />
      <p align="center"><sub><strong>Pillar I:</strong> Modified vs. Classical Gram-Schmidt stability on Hilbert matrices &amp; Ridge stabilization of collinear IoT sensors.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="./assets/figures/02_pagerank_and_basis.png" alt="Reflecting Panda Bear and Personalized PageRank on ML landmark papers" width="100%" />
      <p align="center"><sub><strong>Pillar I:</strong> Change-of-basis mirror reflections (<code>T = E diag(1,-1) Eᵀ</code>) &amp; Personalized PageRank on landmark AI papers.</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="./assets/figures/03_calculus_and_backprop.png" alt="Gradient Descent optimizer contour trajectories and JAX XLA 2D curve painting" width="100%" />
      <p align="center"><sub><strong>Pillar II:</strong> SGD vs. Momentum vs. Adam trajectories on biometric χ² contours &amp; pure-NumPy / JAX XLA neural 2D curve painting.</sub></p>
    </td>
    <td width="50%" valign="top">
      <img src="./assets/figures/04_pca_and_embeddings.png" alt="PCA digit compression and 2D PCA embedding map" width="100%" />
      <p align="center"><sub><strong>Pillar III:</strong> 31× handwritten digit compression (784 px → 25 components) &amp; 2D PCA latent geometry.</sub></p>
    </td>
  </tr>
</table>

---

## Complete 10-Notebook Curriculum (Pre-Executed & Colab-Ready)

Every notebook is **100% self-contained** (zero broken Coursera `readonly/` files, zero external dataset downloads) and **pre-executed with inline plots** so you can read them directly on GitHub or launch them in 1 click on Google Colab.

| # | Pillar | Notebook | Real-World AI/ML Experiment & 2026 Stack Bridge | Launch |
| :-: | :--- | :--- | :--- | :-: |
| **1.1** | Linear Algebra | [Gaussian Elimination & Conditioning](./notebooks/01_linear_algebra/01_gaussian_elimination_and_conditioning.ipynb) | Collinear IoT sensor calibration (`cond > 1e14`), `np.linalg.svdvals` & `sklearn.linear_model.Ridge` parity | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/Math-for-ML/blob/main/notebooks/01_linear_algebra/01_gaussian_elimination_and_conditioning.ipynb) |
| **1.2** | Linear Algebra | [Gram-Schmidt & QR Decomposition](./notebooks/01_linear_algebra/02_gram_schmidt_and_qr.ipynb) | Classical vs. Modified GS vs. `scipy.linalg.qr` on Hilbert matrices (`67,000×` better orthogonality) & QR polynomial regression | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/Math-for-ML/blob/main/notebooks/01_linear_algebra/02_gram_schmidt_and_qr.ipynb) |
| **1.3** | Linear Algebra | [Change of Basis & Reflections](./notebooks/01_linear_algebra/03_change_of_basis_and_transformations.ipynb) | Reflecting Panda Bear (`Householder` parity) & `einops` RGB → YCbCr JPEG color-space decorrelation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/Math-for-ML/blob/main/notebooks/01_linear_algebra/03_change_of_basis_and_transformations.ipynb) |
| **1.4** | Linear Algebra | [PageRank & Markov Chains](./notebooks/01_linear_algebra/04_pagerank_and_markov_chains.ipynb) | Escaping Geoff's spider trap, Personalized PageRank on AI papers & **10,000-node `scipy.sparse.csc_array` PageRank (`<2 ms`)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/Math-for-ML/blob/main/notebooks/01_linear_algebra/04_pagerank_and_markov_chains.ipynb) |
| **2.1** | Multivariate Calculus | [Gradient Descent & Curve Fitting](./notebooks/02_multivariate_calculus/01_gradient_descent_and_curve_fitting.ipynb) | Analytical $\nabla\chi^2$ verified to `<1e-14` vs. `jax.value_and_grad`, plus SGD vs. Momentum vs. Adam contour race | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/Math-for-ML/blob/main/notebooks/02_multivariate_calculus/01_gradient_descent_and_curve_fitting.ipynb) |
| **2.2** | Multivariate Calculus | [Backpropagation from Scratch](./notebooks/02_multivariate_calculus/02_backpropagation_from_scratch.ipynb) | Named-axis `einops.einsum` Chain Rule verified to `1e-17` vs. **`jax.value_and_grad`**, vanishing gradients & `@jax.jit` XLA curve painting | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/Math-for-ML/blob/main/notebooks/02_multivariate_calculus/02_backpropagation_from_scratch.ipynb) |
| **3.1** | Geometry & PCA | [Mean, Covariance & Affine Transforms](./notebooks/03_dimensionality_reduction_and_pca/01_mean_covariance_and_affine_transforms.ipynb) | Loop vs. vectorized covariance speedup, ZCA whitening, Mahalanobis & high-$D$ **`sklearn.covariance.LedoitWolf`** anomaly detection | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/Math-for-ML/blob/main/notebooks/03_dimensionality_reduction_and_pca/01_mean_covariance_and_affine_transforms.ipynb) |
| **3.2** | Geometry & PCA | [Distances, Angles & RAG Similarity](./notebooks/03_dimensionality_reduction_and_pca/02_distances_angles_and_similarity.ipynb) | **Python Array API (`array-api-compat`)** Cosine vs. Euclidean RAG retrieval (`4/4` vs. `0/4` accuracy) across NumPy & JAX | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/Math-for-ML/blob/main/notebooks/03_dimensionality_reduction_and_pca/02_distances_angles_and_similarity.ipynb) |
| **3.3** | Geometry & PCA | [Orthogonal Projections & Least Squares](./notebooks/03_dimensionality_reduction_and_pca/03_orthogonal_projections_and_least_squares.ipynb) | Projection invariants ($P^2=P=P^T$), Eigenface subspace denoising sweet-spot & $O(1/\sqrt{N})$ regression law | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/Math-for-ML/blob/main/notebooks/03_dimensionality_reduction_and_pca/03_orthogonal_projections_and_least_squares.ipynb) |
| **3.4** | Geometry & PCA | [PCA: Primal, High-D Dual & SVD](./notebooks/03_dimensionality_reduction_and_pca/04_pca_and_high_dimensional_svd.ipynb) | 4-solver shootout (**Primal vs. Dual Gram `40×+` faster vs. SVD vs. `sklearn` Randomized SVD**), digit Pareto curve & 2D map | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Joao-Pedro-MB/Math-for-ML/blob/main/notebooks/03_dimensionality_reduction_and_pca/04_pca_and_high_dimensional_svd.ipynb) |

> New to the topic? Start with **[`docs/LEARNING_PATH.md`](./docs/LEARNING_PATH.md)** (Tracks for Ages 12+, Undergrads, and Practicing Engineers) and keep **[`docs/FORMULA_COMPENDIUM.md`](./docs/FORMULA_COMPENDIUM.md)** open as your cheat sheet!

---

## Subtle Numerical Bugs Caught & Fixed (2021 Coursera Notebooks → 2026 Edition)

Upgrading the original coursework uncovered real numerical bugs that make awesome teaching moments:
1. **Hidden `1/N²` PCA Covariance Scaling Bug:** The legacy `PCA-week4.ipynb` computed `np.cov(X_normalized / N, bias=True)` — dividing by $N$ *twice*! Because eigenvectors are scale-invariant, projections still passed while every eigenvalue was silently wrong by $1/N^2$.
2. **Dual Gram PCA Eigenvector Dimension Bug:** Legacy `PCA_high_dim` returned Gram eigenvectors $\mathbf{c}_i \in \mathbb{R}^N$ instead of mapping back to unit-norm feature space $\mathbf{u}_i = \frac{\bar{\mathbf{X}}^T \mathbf{c}_i}{\|\bar{\mathbf{X}}^T \mathbf{c}_i\|_2} \in \mathbb{R}^D$ (masked by a Coursera test typo `assert_allclose(pca_pcs, pca_pcs)`).
3. **Unclipped `np.arccos` NaN Crash:** Computing the angle between identical float64 vectors can produce $\cos\theta = 1.0000000000000002 \implies \arccos(\cos\theta) = \text{NaN}$. Fixed with `np.clip(..., -1.0, 1.0)`.
4. **Symmetric `eigh` vs. Complex `eig`:** On rank-deficient $784\times 784$ covariance matrices, `np.linalg.eig` injects tiny imaginary rounding noise (`0j`); switching to `np.linalg.eigh` + deterministic sign canonicalization guarantees real orthonormal bases.
5. **NumPy 2.x & Modern Ecosystem Readiness:** Eliminated removed `np.float_`, `np.int`, `np.asmatrix`, `%pylab notebook`, global mutable MLP weights, and missing Coursera `readonly/` files.

---

## Quickstart (≤ 2 Commands)

### 1. Run the Live 2026 Benchmarks in Your Terminal
```bash
uv sync --dev
uv run math-for-ml tour
```

### 2. Verify the Entire Python + TypeScript Test Suites
```bash
# Python 3.12+ (Ruff + Astral ty 1.2 + Pytest across all modules & 10 notebooks)
uv run ruff check . && uv run ty check src && uv run pytest -v

# Interactive Web Lab (Biome 2 + TypeScript 7 + Vitest 5 + Vite 8)
cd web && npm install && npm run lint && npm run typecheck && npm test && npm run build
```

### 3. Re-Execute All 10 Notebooks or Launch Locally
```bash
uv run python scripts/build_notebooks.py   # Re-executes all 10 notebooks end-to-end (~25s)
cd web && npm run dev                      # Launch the interactive browser playground locally
```

---

## Repository Structure

```text
├── src/math_for_ml/          # Deep, typed modules: linear_algebra, calculus, pca, array_api, datasets, cli
├── notebooks/
│   ├── 01_linear_algebra/    # 4 pre-executed notebooks (Conditioning/Ridge, QR, Basis/Bear, Sparse PageRank)
│   ├── 02_multivariate_calculus/ # 2 pre-executed notebooks (Optimizer Race, Backprop == JAX Autodiff)
│   └── 03_dimensionality_reduction_and_pca/ # 4 pre-executed notebooks (LedoitWolf, Array-API RAG, Eigenfaces, 4-Way PCA)
├── web/                      # TypeScript 7 + Vite 8 + Vitest 5 Interactive Visual Playground (GitHub Pages)
├── docs/                     # All-ages LEARNING_PATH.md & FORMULA_COMPENDIUM.md
├── scripts/                  # Deterministic notebook builder/executor & visual figure generator
├── tests/                    # 36 unit, mathematical-invariant, Array-API, JAX-parity & notebook tests
└── assets/                   # Dark/light hero SVGs & generated high-DPI showcase figures
```

---

## License & Acknowledgments

- Released under the **[MIT License](./LICENSE)**.
- Inspired by Imperial College London's *Mathematics for Machine Learning* specialization on Coursera (David Dye, Samuel J. Cooper, A. Freddie Page, and Marc Peter Deisenroth), rebuilt from the ground up with original offline datasets, interactive visual sandboxes, and 2026/2027 engineering standards.
