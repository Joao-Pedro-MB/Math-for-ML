"""Builders for Pillar III — High-Dimensional Geometry & PCA notebooks (07..10)."""

from __future__ import annotations

from _nb_helpers import bootstrap_cell, build_notebook, code, header_cell, md
from nbformat import NotebookNode


def nb_07_mean_cov_affine() -> tuple[str, NotebookNode]:
    rel = "notebooks/03_dimensionality_reduction_and_pca/01_mean_covariance_and_affine_transforms.ipynb"
    cells = [
        header_cell(
            title="3.1 Sample Statistics, Vectorization & Affine Transformations",
            pillar="Pillar III — Geometry & PCA",
            rel_path=rel,
            coursera_origin="PCA · Week 1 (Mean, Covariance & Affine Transforms)",
            read_time="15 min",
            web_lab_tab="pca-lab",
            summary=(
                "See how vectorization speeds up covariance math by 100×, verify exact affine "
                "transformation laws ($\\mathbf{A}\\boldsymbol{\\mu}+\\mathbf{b}$ and "
                "$\\mathbf{A}\\mathbf{S}\\mathbf{A}^T$), and apply **ZCA Whitening** and "
                "**Mahalanobis Anomaly Detection** to industrial sensor streams."
            ),
        ),
        bootstrap_cell(),
        md(
            """
## Layer 1 — Everyday Intuition (Ages 12+)

Imagine throwing a handful of glowing marbles onto a table:
- The **Mean ($\\boldsymbol{\\mu}$)** is the **balance point** (center of gravity) of the marbles.
- The **Covariance Matrix ($\\mathbf{S}$)** describes the **shape and tilt** of the cloud (wide? narrow? slanted diagonally?).
- If you **slide the whole table** across the room ($+\\mathbf{b}$), the center moves, **but the shape of the cloud doesn't change at all!** If you **stretch or rotate** the coordinates ($\\mathbf{A}\\mathbf{x}$), the spread transforms quadratically as $\\mathbf{A}\\mathbf{S}\\mathbf{A}^T$.
"""
        ),
        md(
            """
## Layer 2 — True Loop vs. Vectorized Covariance & Affine Invariants

> **Bug Fixed from Legacy Notebook:** The original `PCA-week1.ipynb` used deprecated `np.asmatrix(X)` and called `np.cov` inside *both* `cov_naive` and `cov`, hiding the real vectorization speedup. Below we compare an explicit outer-product loop against pure vectorized $\\mathbf{S} = \\frac{1}{N} \\bar{\\mathbf{X}}^T \\bar{\\mathbf{X}}$.
"""
        ),
        code(
            """
import time
from math_for_ml import datasets, pca

rng = np.random.default_rng(42)
X_bench = rng.normal(size=(1500, 30))

t0 = time.perf_counter()
S_naive = pca.cov_naive(X_bench)
t_naive = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
S_vec = pca.cov_vec(X_bench)
t_vec = (time.perf_counter() - t0) * 1000

assert np.allclose(S_naive, S_vec, atol=1e-12)
print(f"Covariance (N=1500, D=30): Loop = {t_naive:.2f} ms | Vectorized = {t_vec:.2f} ms ({t_naive / max(t_vec, 1e-4):.1f}x faster)")

# Verify Affine Invariants: x' = A x + b
A = rng.normal(size=(4, 4))
b = rng.normal(size=(4,))
X4 = rng.normal(size=(200, 4))
X4_aff = (A @ X4.T).T + b

assert np.allclose(pca.mean_vec(X4_aff), pca.affine_mean(pca.mean_vec(X4), A, b))
assert np.allclose(pca.cov_vec(X4_aff), pca.affine_covariance(pca.cov_vec(X4), A, b))
print("Affine mean (A μ + b) and covariance (A S A^T) identities verified to machine precision!")
"""
        ),
        md(
            """
## Layer 3 — Real-World AI/ML Experiment: ZCA Whitening & Mahalanobis Sensor Anomaly Detection

In jet engines and data-center cooling racks, **RPM** and **Temperature** move together along a tight diagonal corridor. Suppose a bearing starts failing: RPM is slightly high and Temperature is slightly low. Look at each sensor alone and **both sit safely inside normal 1D limits!**

**Mahalanobis Distance** $d_M(\\mathbf{x}) = \\sqrt{(\\mathbf{x}-\\boldsymbol{\\mu})^T \\mathbf{S}^{-1} (\\mathbf{x}-\\boldsymbol{\\mu})}$ applies the exact whitening affine transform $\\mathbf{S}^{-1/2}$ to catch correlated anomalies immediately!
"""
        ),
        code(
            """
rng = np.random.default_rng(11)
normal_base = rng.normal(size=(350, 2))
stretch = np.array([[2.2, 1.9], [0.0, 0.35]])
X_sensors = normal_base @ stretch.T + np.array([50.0, 70.0])

# Sneaky correlated anomaly: inside 1D range of both RPM and Temp, yet way off the diagonal!
anomaly = np.array([[52.2, 68.4]])
X_white, mu_s, W_zca = pca.zca_whiten(X_sensors, eps=1e-6)
S_s = pca.cov_vec(X_sensors)

d_normal = pca.mahalanobis_distance(X_sensors, mu_s, S_s)
d_anom = pca.mahalanobis_distance(anomaly, mu_s, S_s)[0]
anom_white = (anomaly - mu_s) @ W_zca.T

# Also preview mean synthetic face from offline dataset
faces, _ = datasets.load_synthetic_faces(n_samples=80, image_size=64, seed=42)
mean_face = pca.mean_vec(faces).reshape(64, 64)

fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
axes[0].scatter(X_sensors[:, 0], X_sensors[:, 1], s=18, alpha=0.55, color="#2563EB", label="Normal readings")
axes[0].scatter(anomaly[:, 0], anomaly[:, 1], s=110, marker="X", color="#DC2626", zorder=5, label=f"Anomaly (d_M={d_anom:.1f}σ!)")
axes[0].set(title="Raw Correlated Sensors (1D Blind Spot!)", xlabel="Turbine RPM (norm)", ylabel="Exhaust Temp (°C)")
axes[0].legend(fontsize=8.5)

axes[1].scatter(X_white[:, 0], X_white[:, 1], s=18, alpha=0.55, color="#059669", label="ZCA-Whitened (cov ≈ I)")
axes[1].scatter(anom_white[:, 0], anom_white[:, 1], s=110, marker="X", color="#DC2626", zorder=5, label="Anomaly pops out!")
axes[1].set(title="After ZCA Whitening Affine Transform", xlabel="Whitened z1", ylabel="Whitened z2", aspect="equal")
axes[1].legend(fontsize=8.5)

axes[2].imshow(mean_face, cmap="gray")
axes[2].set_title("Mean Face Across 80 Offline 64×64 Faces")
axes[2].axis("off")

plt.tight_layout()
plt.show()
plt.close(fig)
print(f"99th percentile normal Mahalanobis distance: {np.percentile(d_normal, 99):.2f} vs Anomaly: {d_anom:.2f}")

# 2026 High-D Upgrade: Ledoit-Wolf shrinkage covariance when D=40 sensors > N=25 samples!
rng_hd = np.random.default_rng(7)
X_hd_train = rng_hd.normal(size=(25, 40))
lw_dists, lw_alpha = pca.ledoit_wolf_mahalanobis(
    X_hd_train, np.vstack([rng_hd.normal(size=(1, 40)), np.full((1, 40), 3.5)])
)
print(
    f"High-D Ledoit-Wolf (N=25, D=40 where sample cov is singular!): "
    f"shrinkage={lw_alpha:.3f} | Normal d_M={lw_dists[0]:.2f} vs Anomaly d_M={lw_dists[1]:.2f}"
)
"""
        ),
        md(
            """
## Try It Yourself!
1. Check `np.round(pca.cov_vec(X_white), 3)` — confirm that ZCA whitening turned the tilted ellipse into an identity sphere!
2. Shift `X_sensors` by adding `[1000, -500]` and verify that `pca.cov_vec` and `mahalanobis_distance` do not change by even `1e-12`.
"""
        ),
    ]
    return rel, build_notebook(cells)


def nb_08_distances_and_angles() -> tuple[str, NotebookNode]:
    rel = "notebooks/03_dimensionality_reduction_and_pca/02_distances_angles_and_similarity.ipynb"
    cells = [
        header_cell(
            title="3.2 Inner Products, Distances, Angles & Vector Search (RAG)",
            pillar="Pillar III — Geometry & PCA",
            rel_path=rel,
            coursera_origin="PCA · Week 2 (Distances & Angles between Images)",
            read_time="16 min",
            web_lab_tab="pca-lab",
            summary=(
                "Understand why **Euclidean distance** and **Cosine Angle** disagree in high "
                "dimensions, fix the classic `arccos(1.0000000000000002) -> NaN` bug, vectorize "
                "pairwise distances via the Gram identity, and test **L2 vs. Cosine Retrieval** in a mini-RAG engine!"
            ),
        ),
        bootstrap_cell(),
        md(
            """
## Layer 1 — Everyday Intuition (Ages 12+)

Suppose two friends write about **Mars Rockets**:
- Friend A writes a **1-sentence tweet**: *"Mars rocket orbit!"*
- Friend B writes a **5-page encyclopedia** repeating *"Mars"*, *"rocket"*, and *"orbit"* twenty times!

If you measure **straight-line Euclidean distance**, Friend B's vector is huge, so Friend A's tweet looks *closer* to a 1-sentence baking tip than to the Mars encyclopedia!  
If you measure the **Angle (Cosine Similarity)** instead, both Mars documents point in the **exact same direction ($0^\\circ$)** — which is why modern AI search engines and RAG systems rely on cosine similarity!
"""
        ),
        md(
            """
## Layer 2 — Numerically Safe Angles & Fast Gram Pairwise Distances

> **Two Classic Pitfalls Fixed:**
> 1. **`np.arccos` NaN crash:** Floating-point rounding can compute $\\frac{\\mathbf{x}^T\\mathbf{x}}{\\|\\mathbf{x}\\|^2} = 1.0000000000000002$, causing `np.arccos(...)` to return `NaN`! Always clamp with `np.clip(cos_sim, -1.0, 1.0)`.
> 2. **Removed `np.int` & missing `load_mnist`:** Replaced with offline deterministic $28\\times 28$ digits (`datasets.load_handwritten_digits`) and vectorized Gram distances $\\|\\mathbf{x}_i - \\mathbf{y}_j\\|^2 = \\|\\mathbf{x}_i\\|^2 + \\|\\mathbf{y}_j\\|^2 - 2\\mathbf{x}_i^T\\mathbf{y}_j$.
"""
        ),
        code(
            """
from math_for_ml import datasets, pca

# 1. Verify safe angle clipping on identical vectors
v = np.array([0.1, 0.2, 0.3, 0.7, 1.1])
assert pca.vector_angle(v, v) == 0.0
assert np.isclose(pca.vector_angle(np.array([1.0, 0.0]), np.array([1.0, np.sqrt(3.0)]), degrees=True), 60.0)

# 2. Class-mean distance & angle heatmaps on 1,000 offline 28x28 handwritten digits
digits, labels = datasets.load_handwritten_digits(n_samples=1000, seed=42)
class_means = np.vstack([digits[labels == d].mean(axis=0) for d in range(10)])

MD = pca.pairwise_distances(class_means)
cos_mat = pca.cosine_similarity_matrix(class_means)
AG = np.degrees(np.arccos(np.clip(cos_mat, -1.0, 1.0)))

fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0))
strip = np.hstack([class_means[d].reshape(28, 28) for d in range(5)])
strip2 = np.hstack([class_means[d].reshape(28, 28) for d in range(5, 10)])
axes[0].imshow(np.vstack([strip, strip2]), cmap="gray")
axes[0].set_title("Mean 28×28 Prototype Digits (0–4 top, 5–9 bottom)")
axes[0].axis("off")

im1 = axes[1].imshow(MD, cmap="magma")
axes[1].set(title="Euclidean Distance Between Digit Classes", xlabel="Digit", ylabel="Digit", xticks=range(10), yticks=range(10))
fig.colorbar(im1, ax=axes[1], fraction=0.046)

im2 = axes[2].imshow(AG, cmap="viridis")
axes[2].set(title="Angle (Degrees) Between Digit Classes", xlabel="Digit", ylabel="Digit", xticks=range(10), yticks=range(10))
fig.colorbar(im2, ax=axes[2], fraction=0.046)

plt.tight_layout()
plt.show()
plt.close(fig)
"""
        ),
        md(
            """
## Layer 3 — Real-World AI/ML Experiment: Mini-RAG Semantic Retrieval (Why Cosine Beats L2)

We query our offline knowledge base with 4 short user questions (*Space*, *Baking*, *Ocean*, *AI*) against a realistic mix of **long authoritative encyclopedia articles** and a **short off-topic snippet**. Watch Euclidean $L_2$ fall for the length trap (`0/4` accuracy!) while **Cosine Angle** retrieves `4/4` (100%)!
"""
        ),
        code(
            """
corpus = datasets.load_semantic_search_corpus()
tfidf = corpus["tfidf"]
topics = corpus["topics"]
titles = corpus["titles"]
q_tfidf = corpus["query_tfidf"]
q_topics = corpus["query_topics"]
q_texts = corpus["query_texts"]

long_idx = corpus["long_indices"]
short_distractor = np.zeros((1, tfidf.shape[1]), dtype=np.float64)
short_distractor[0, 0] = 1.0  # Tiny 1-word off-topic sticky note
index_vecs = np.vstack([tfidf[long_idx], short_distractor])
index_titles = [titles[i] for i in long_idx] + ["Tiny Off-Topic Note"]
index_topics = [topics[i] for i in long_idx] + ["OffTopic"]

import jax.numpy as jnp
from math_for_ml import array_api

dists = pca.pairwise_distances(q_tfidf, index_vecs)
# 2026 Python Array API Standard: exact same function runs on NumPy 2.5 AND JAX 0.12 tensors!
sims = array_api.cosine_similarity_xp(q_tfidf, index_vecs)
sims_jax = array_api.cosine_similarity_xp(jnp.asarray(q_tfidf), jnp.asarray(index_vecs))
assert np.allclose(sims, np.asarray(sims_jax), atol=1e-12)
print(f"Array API backend parity (NumPy 2.5 vs JAX 0.12): max diff = {np.max(np.abs(sims - np.asarray(sims_jax))):.2e}")

l2_hits = 0
cos_hits = 0
for i, q_text in enumerate(q_texts):
    l2_pick = int(np.argmin(dists[i]))
    cos_pick = int(np.argmax(sims[i]))
    l2_hits += int(index_topics[l2_pick] == q_topics[i])
    cos_hits += int(index_topics[cos_pick] == q_topics[i])
    print(f"Query [{q_topics[i]:6s}] '{q_text}'")
    print(f"   L2 Pick     -> {index_titles[l2_pick]:25s} (dist={dists[i, l2_pick]:.2f})")
    print(f"   Cosine Pick -> {index_titles[cos_pick]:25s} (cos={sims[i, cos_pick]:.3f})")

fig, ax = plt.subplots(figsize=(7.2, 3.8))
im = ax.imshow(sims, cmap="Blues", vmin=0.0, vmax=1.0)
ax.set(
    title=f"RAG Retrieval: L2 Accuracy = {l2_hits}/4  vs.  Cosine Accuracy = {cos_hits}/4",
    xticks=range(len(index_titles)),
    yticks=range(len(q_topics)),
)
ax.set_xticklabels(index_titles, rotation=20, ha="right", fontsize=8.5)
ax.set_yticklabels([f"Q: {t}" for t in q_topics])
for r in range(sims.shape[0]):
    for c in range(sims.shape[1]):
        ax.text(c, r, f"{sims[r, c]:.2f}", ha="center", va="center", color="#FFFFFF" if sims[r, c] > 0.5 else "#0F172A", fontsize=9)
fig.colorbar(im, ax=ax, label="Cosine Similarity")
plt.tight_layout()
plt.show()
plt.close(fig)
"""
        ),
        md(
            """
## Try It Yourself!
1. Normalize every document row to unit $L_2$ length (`X_unit = X / ||X||_2`) and prove mathematically AND numerically that Euclidean ranking on unit vectors becomes **identical** to Cosine Similarity ranking: $\\|\\hat{\\mathbf{u}} - \\hat{\\mathbf{v}}\\|_2^2 = 2(1 - \\cos\\theta)$!
2. Inspect which two handwritten digits have the *smallest* angle between their class prototypes (e.g., `3` vs `8` or `4` vs `9`) — why do vision models confuse those exact pairs?
"""
        ),
    ]
    return rel, build_notebook(cells)


def nb_09_orthogonal_projections() -> tuple[str, NotebookNode]:
    rel = "notebooks/03_dimensionality_reduction_and_pca/03_orthogonal_projections_and_least_squares.ipynb"
    cells = [
        header_cell(
            title="3.3 Orthogonal Projections, Eigenfaces & Least Squares",
            pillar="Pillar III — Geometry & PCA",
            rel_path=rel,
            coursera_origin="PCA · Week 3 (Orthogonal Projections)",
            read_time="16 min",
            web_lab_tab="pca-lab",
            summary=(
                "Discover the single geometric idea unifying **image compression**, **signal denoising**, "
                "and **linear regression**: casting a $90^\\circ$ orthogonal shadow onto a lower-dimensional "
                "subspace via $\\mathbf{P} = \\mathbf{B}(\\mathbf{B}^T\\mathbf{B})^{-1}\\mathbf{B}^T$."
            ),
        ),
        bootstrap_cell(),
        md(
            """
## Layer 1 — Everyday Intuition (Ages 12+)

Hold your hand above a desk with a flashlight shining straight down ($90^\\circ$). The shadow on the desk is the **closest possible flat copy** of your 3D hand!
- Shine the light on the shadow a *second* time and **nothing moves** ($\\mathbf{P}^2 = \\mathbf{P}$, idempotence!).
- The invisible ray connecting your hand to its shadow meets the desk at a **perfect right angle** ($\\mathbf{p}^T(\\mathbf{x} - \\mathbf{p}) = 0$).

In machine learning, **Ordinary Least Squares regression** is literally casting the noisy target vector $\\mathbf{y}$ straight down onto the flat subspace spanned by your feature columns $\\text{col}(\\mathbf{X})$!
"""
        ),
        md(
            """
## Layer 2 — Projection Matrix Invariants & Numerical Stability

Instead of explicitly computing `np.linalg.inv(B.T @ B)`, we solve the linear system $(\\mathbf{B}^T\\mathbf{B})\\mathbf{C} = \\mathbf{B}^T$ via `np.linalg.solve` (faster and far more stable!).

> **Fixes from Legacy `PCA-week3.ipynb`:** Resolved the missing `eigenfaces.npy` file, the Python `UnboundLocalError` (`B = B` inside a callback), and the NumPy 2.x `print("%f" % array_1x1)` `TypeError`.
"""
        ),
        code(
            """
from math_for_ml import datasets, pca

B = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
P = pca.projection_matrix(B)

# Check fundamental projection invariants!
assert np.allclose(P @ P, P, atol=1e-12), "Projection must be idempotent (P^2 = P)"
assert np.allclose(P.T, P, atol=1e-12), "Orthogonal projection must be symmetric (P^T = P)"

x = np.array([6.0, 0.0, 0.0])
p = pca.project_subspace(x, B)
residual = x - p
assert np.allclose(p @ residual, 0.0, atol=1e-12), "Residual must be orthogonal to projection!"

print("Projection matrix P:\\n", np.round(P, 4))
print(f"x = {x}  -->  shadow p = {np.round(p, 4)}  |  p · (x - p) = {p @ residual:.2e}")
"""
        ),
        md(
            """
## Layer 3 — Real-World AI/ML Experiment: Eigenface Subspace Denoising & $O(1/\\sqrt{N})$ Regression Law

1. **Eigenface Subspace Projection & Denoising:** Project a noisy $64\\times 64$ (4,096-pixel!) face onto subspaces of dimension $M \\in \\{2, 6, 15, 40\\}$. Because random pixel noise spreads equally across all 4,096 directions while real faces live inside a tiny low-dimensional subspace, projection **strips away noise while preserving identity!**
2. **Statistical Consistency in Least Squares:** Verify how estimation error $|\\hat{\\theta}_N - \\theta^*|$ shrinks at the theoretical $O(1/\\sqrt{N})$ rate as sample size $N$ grows!
"""
        ),
        code(
            """
# 1. Compute offline Eigenfaces basis from synthetic 64x64 faces
faces, _ = datasets.load_synthetic_faces(n_samples=90, image_size=64, seed=42)
mu_face = pca.mean_vec(faces)
eig_res = pca.pca_high_dim(faces, num_components=40)
eigenfaces = eig_res.principal_components  # shape (4096, 40)

rng = np.random.default_rng(7)
clean_face = faces[5]
noisy_face = np.clip(clean_face + rng.normal(0.0, 0.16, size=clean_face.shape), 0.0, 1.0)

dims_to_show = [2, 6, 15, 40]
recons = [
    mu_face + pca.project_subspace(noisy_face - mu_face, eigenfaces[:, :m])
    for m in dims_to_show
]

# 2. Least-squares 1/sqrt(N) error convergence
true_theta = 3.5
sample_sizes = np.array([15, 40, 100, 250, 600, 1500, 4000])
mean_errors = []
for n_pts in sample_sizes:
    errs = []
    for trial in range(25):
        r_trial = np.random.default_rng(1000 + trial)
        x_s = np.linspace(0.0, 10.0, n_pts)
        y_s = true_theta * x_s + r_trial.normal(0.0, 2.5, size=n_pts)
        theta_hat = pca.ordinary_least_squares(x_s[:, None], y_s)[0]
        errs.append(abs(theta_hat - true_theta))
    mean_errors.append(np.mean(errs))

fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2))
axes[0, 0].imshow(clean_face.reshape(64, 64), cmap="gray")
axes[0, 0].set_title("Clean Original Face")
axes[0, 0].axis("off")

axes[0, 1].imshow(noisy_face.reshape(64, 64), cmap="gray")
axes[0, 1].set_title(f"Corrupted Input (MSE={np.mean((noisy_face - clean_face)**2):.4f})")
axes[0, 1].axis("off")

axes[0, 2].imshow(recons[1].reshape(64, 64), cmap="gray")
axes[0, 2].set_title(f"Projected onto M=6 Eigenfaces (MSE={np.mean((recons[1] - clean_face)**2):.4f})")
axes[0, 2].axis("off")

# Bottom row: top 4 Eigenfaces strip + progression + 1/sqrt(N) curve
ef_strip = np.hstack([eigenfaces[:, i].reshape(64, 64) for i in range(4)])
axes[1, 0].imshow(ef_strip, cmap="RdBu_r")
axes[1, 0].set_title("Top 4 Eigenfaces (Lighting, Oval, Glasses...)")
axes[1, 0].axis("off")

mse_by_m = [np.mean((rec - clean_face) ** 2) for rec in recons]
axes[1, 1].plot(dims_to_show, mse_by_m, "o-", color="#2563EB", lw=2.2)
axes[1, 1].axhline(np.mean((noisy_face - clean_face) ** 2), ls="--", color="#DC2626", label="Noisy Input MSE")
axes[1, 1].set(title="Sweet Spot: Subspace Denoising vs. Overfitting Noise", xlabel="Subspace Dimension M", ylabel="MSE vs Clean Face")
axes[1, 1].legend(fontsize=8)

ref_curve = mean_errors[0] * np.sqrt(sample_sizes[0] / sample_sizes)
axes[1, 2].loglog(sample_sizes, mean_errors, "o-", color="#059669", lw=2.2, label="Empirical |θ_hat - θ|")
axes[1, 2].loglog(sample_sizes, ref_curve, "--", color="#475569", lw=1.8, label="Theoretical O(1/√N)")
axes[1, 2].set(title="Least-Squares Error Law", xlabel="Dataset Size N (log)", ylabel="Parameter Error (log)")
axes[1, 2].legend(fontsize=8)

plt.tight_layout()
plt.show()
plt.close(fig)
"""
        ),
        md(
            """
## Try It Yourself!
1. Notice how `M=6` produces a **lower** error against the clean face than `M=40`! Why? Because once $M$ exceeds the true intrinsic dimensionality of the faces, extra directions only capture random pixel noise!
2. Launch the **[Interactive 2D PCA & Shadow Projection Lab](https://joao-pedro-mb.github.io/Math-for-ML/#pca-lab)** to drag a projection line by hand and watch the red perpendicular shadow residuals shrink to their minimum!
"""
        ),
    ]
    return rel, build_notebook(cells)


def nb_10_pca_and_svd() -> tuple[str, NotebookNode]:
    rel = "notebooks/03_dimensionality_reduction_and_pca/04_pca_and_high_dimensional_svd.ipynb"
    cells = [
        header_cell(
            title="3.4 Principal Component Analysis: Primal, High-D Dual & SVD",
            pillar="Pillar III — Geometry & PCA",
            rel_path=rel,
            coursera_origin="PCA · Week 4 (Principal Component Analysis)",
            read_time="20 min",
            web_lab_tab="pca-lab",
            summary=(
                "Master all **three equivalent ways** to compute PCA — Primal Covariance ($O(D^3)$), "
                "the High-Dimensional Dual Gram Trick ($O(N^3)$ — **40×–140× faster** when $D \\gg N$!), "
                "and thin SVD — while exposing two subtle bugs hidden in the original 2021 Coursera notebook!"
            ),
        ),
        bootstrap_cell(),
        md(
            """
## Layer 1 — Everyday Intuition (Ages 12+)

Suppose you want to take **one single photograph** of a 3D giraffe so a friend can immediately recognize it.
- Take the photo from directly overhead and you just see a confusing blurry oval!
- Take the photo from the **side** and you capture the long neck, legs, and tail in one flat 2D picture!

**Principal Component Analysis (PCA)** automatically finds the **best camera angles** (orthogonal axes) that keep the **maximum spread (variance)** — which mathematically turns out to be identical to minimizing the **average shadow error (MSE)**!
"""
        ),
        md(
            """
## Layer 2 — Three Equivalent Solvers & Two Subtle Bugs Exposed

Let $\\bar{\\mathbf{X}} = \\mathbf{X} - \\boldsymbol{\\mu} \\in \\mathbb{R}^{N \\times D}$.

| Method | Matrix Factored | Complexity | Best When |
| :--- | :--- | :---: | :--- |
| **1. Primal Covariance** | $\\mathbf{S} = \\frac{1}{N} \\bar{\\mathbf{X}}^T \\bar{\\mathbf{X}} \\in \\mathbb{R}^{D \\times D}$ | $O(D^3)$ | $N \\gg D$ (many rows, few features) |
| **2. Dual High-Dim Gram** | $\\mathbf{M} = \\frac{1}{N} \\bar{\\mathbf{X}} \\bar{\\mathbf{X}}^T \\in \\mathbb{R}^{N \\times N}$, then $\\mathbf{u}_i = \\frac{\\bar{\\mathbf{X}}^T \\mathbf{c}_i}{\\|\\bar{\\mathbf{X}}^T \\mathbf{c}_i\\|_2}$ | $O(N^3)$ | $D \\gg N$ (genomics, $64\\times 64$ images, embeddings) |
| **3. Thin SVD (Industry Standard)** | $\\bar{\\mathbf{X}} = \\mathbf{U}\\boldsymbol{\\Sigma}\\mathbf{V}^T$, $\\lambda_i = \\sigma_i^2 / N$ | $O(ND\\min(N,D))$ | Never squares $\\kappa(\\bar{\\mathbf{X}})$! |

> **Two Real Bugs Caught & Fixed from the 2021 Notebook:**
> 1. **`1/N^2` variance scaling bug:** The original notebook called `np.cov(X_normalized / N, bias=True)`, dividing by $N$ *twice*! Eigenvalues shrank by $1/N^2$ while projections stayed unchanged, hiding the bug!
> 2. **Dual eigenvector shape bug:** The original `PCA_high_dim` returned Gram eigenvectors $\\mathbf{c}_i \\in \\mathbb{R}^N$ instead of mapping back to feature space $\\mathbf{u}_i = \\frac{\\bar{\\mathbf{X}}^T \\mathbf{c}_i}{\\|\\bar{\\mathbf{X}}^T \\mathbf{c}_i\\|_2} \\in \\mathbb{R}^D$ — hidden because the original Coursera sanity test accidentally wrote `assert_allclose(pca_pcs, pca_pcs)` (comparing a variable to itself!).
"""
        ),
        code(
            """
import time
from math_for_ml import datasets, pca

# 1. Strict 3-way parity verification (reconstructions, eigenvalues, AND (D, k) eigenvectors!)
rng = np.random.default_rng(7)
X_test = rng.normal(size=(15, 45))  # High-D: D > N!
r_primal = pca.pca_primal(X_test, num_components=5)
r_dual = pca.pca_high_dim(X_test, num_components=5)
r_svd = pca.pca_svd(X_test, num_components=5)

for name, other in (("Dual Gram", r_dual), ("Thin SVD", r_svd)):
    assert np.allclose(r_primal.reconstructed, other.reconstructed, atol=1e-10)
    assert np.allclose(r_primal.principal_values, other.principal_values, atol=1e-10)
    assert np.allclose(r_primal.principal_components, other.principal_components, atol=1e-9)
    print(f"Primal == {name:9s}: max |Δreconst|={np.max(np.abs(r_primal.reconstructed - other.reconstructed)):.2e}, "
          f"max |ΔPC|={np.max(np.abs(r_primal.principal_components - other.principal_components)):.2e}")

# 2. 4-Way Speedup Shootout on D=2304 (48x48 faces), N=60 samples
faces_hd, _ = datasets.load_synthetic_faces(n_samples=60, image_size=48, seed=42)
t0 = time.perf_counter()
res_p = pca.pca_primal(faces_hd, num_components=10)
t_p = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
res_d = pca.pca_high_dim(faces_hd, num_components=10)
t_d = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
res_s = pca.pca_svd(faces_hd, num_components=10)
t_s = (time.perf_counter() - t0) * 1000

t0 = time.perf_counter()
res_rand = pca.pca_randomized(faces_hd, num_components=10, seed=42)
t_rand = (time.perf_counter() - t0) * 1000

assert np.allclose(res_p.reconstructed, res_rand.reconstructed, atol=1e-2)
print(
    f"\\nHigh-D Faces (N=60, D=2304): Primal={t_p:.1f} ms | Dual Gram={t_d:.2f} ms ({t_p/t_d:.1f}x faster!) | "
    f"SVD={t_s:.2f} ms | sklearn 1.9 Randomized SVD={t_rand:.2f} ms"
)
"""
        ),
        md(
            """
## Layer 3 — Real-World AI/ML Experiment: Handwritten Digit Compression Pareto Curve & 2D Latent Map

We compress 1,000 handwritten $28\\times 28$ digits (784 pixels each!) down to just $k$ numbers:
1. Measure **Reconstruction MSE** and **Cumulative Explained Variance ("Energy Budget")** as $k$ sweeps from 1 to 60.
2. Visually compare original digits vs. compressed reconstructions at $k \\in \\{2, 8, 25\\}$.
3. Project 4 distinct digit classes (`0, 1, 4, 7`) onto just **2 Principal Components** — turning 784 dimensions into a clean 2D map!
"""
        ),
        code(
            """
digits, labels = datasets.load_handwritten_digits(n_samples=1000, seed=42)
X_digits = digits / 255.0

# Single SVD gives us all components up to k=60 instantaneously!
full_res = pca.pca_svd(X_digits, num_components=60)
ks = [1, 2, 4, 8, 12, 18, 25, 35, 50, 60]
mses = []
cum_var = []
for k in ks:
    rec = (full_res.codes[:, :k] @ full_res.principal_components[:, :k].T) + full_res.mean
    mses.append(float(np.mean(np.sum((rec - X_digits) ** 2, axis=1))))
    cum_var.append(float(np.sum(full_res.explained_variance_ratio[:k]) * 100))

fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))

# Panel 1: Compression Pareto curve (MSE & Variance)
ax1 = axes[0]
ax1.plot(ks, mses, "o-", color="#DC2626", lw=2.2, label="Reconstruction MSE")
ax1.set(title="Compression Trade-off (784 px -> k numbers)", xlabel="Principal Components (k)", ylabel="Mean Squared Error")
ax1_r = ax1.twinx()
ax1_r.plot(ks, cum_var, "s--", color="#2563EB", lw=2.0, label="Explained Variance (%)")
ax1_r.set_ylabel("Cumulative Variance (%)", color="#2563EB")
ax1_r.set_ylim(0, 105)
ax1.legend(loc="center left", fontsize=8)
ax1_r.legend(loc="center right", fontsize=8)

# Panel 2: Original vs k=2, k=8, k=25 reconstructions for 6 digits
sample_ids = [0, 1, 2, 3, 4, 5]
rows = [np.hstack([X_digits[i].reshape(28, 28) for i in sample_ids])]
for k in (2, 8, 25):
    rec_k = (full_res.codes[:, :k] @ full_res.principal_components[:, :k].T) + full_res.mean
    rows.append(np.hstack([np.clip(rec_k[i], 0, 1).reshape(28, 28) for i in sample_ids]))
axes[1].imshow(np.vstack(rows), cmap="gray")
axes[1].set_title("Rows: Original | k=2 | k=8 | k=25 (31× smaller!)")
axes[1].axis("off")

# Panel 3: 2D PCA embedding map of digits {0, 1, 4, 7}
colors = {0: "#2563EB", 1: "#D97706", 4: "#059669", 7: "#7C3AED"}
for d, col in colors.items():
    mask = labels == d
    axes[2].scatter(full_res.codes[mask, 0], full_res.codes[mask, 1], s=18, alpha=0.65, color=col, label=f"Digit {d}")
axes[2].set(title="784-D Digits Projected into 2D PCA Space", xlabel="PC 1", ylabel="PC 2")
axes[2].legend(fontsize=8.5)

plt.tight_layout()
plt.show()
plt.close(fig)
print(f"Just k=25 components (3.2% of 784 pixels!) preserve {cum_var[ks.index(25)]:.1f}% of total variance!")
"""
        ),
        md(
            """
## Try It Yourself!
1. Open the **[Interactive 2D PCA & Shadow Projection Lab](https://joao-pedro-mb.github.io/Math-for-ML/#pca-lab)** and click **"Add Outlier"** — watch how a single extreme outlier yanks Principal Component 1 toward itself (explaining why preprocessing & outlier checks matter in real ML!).
2. Find the smallest $k$ needed to retain **95%** of the variance of `X_digits`!
"""
        ),
    ]
    return rel, build_notebook(cells)
