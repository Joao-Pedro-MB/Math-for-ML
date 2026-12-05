"""Builders for Pillar I — Linear Algebra notebooks (01..04)."""

from __future__ import annotations

from _nb_helpers import bootstrap_cell, build_notebook, code, header_cell, md
from nbformat import NotebookNode


def nb_01_gaussian_elimination() -> tuple[str, NotebookNode]:
    rel = "notebooks/01_linear_algebra/01_gaussian_elimination_and_conditioning.ipynb"
    cells = [
        header_cell(
            title="1.1 Gaussian Elimination, Singularity & Conditioning",
            pillar="Pillar I — Linear Algebra",
            rel_path=rel,
            coursera_origin="Linear Algebra · Identifying Special Matrices",
            read_time="15 min",
            web_lab_tab="basis-lab",
            summary=(
                "Discover when a system of linear equations has a unique solution, why two "
                "*almost identical* equations can cause machine learning weights to explode by "
                "a factor of 10,000, and how **Ridge Regularization** rescues real-world models."
            ),
        ),
        bootstrap_cell(),
        md(
            """
## Layer 1 — Everyday Intuition (Ages 12+)

Imagine you are trying to figure out the secret prices of **Apples**, **Bananas**, and **Cherries** from grocery receipts:
- If someone hands you **3 genuinely different receipts**, you can solve the puzzle cleanly (an **invertible** matrix!).
- If Receipt #2 is just **twice Receipt #1** (buying double the exact same basket), you don't actually have new information — infinite price combinations fit! Mathematicians call that matrix **singular**.
- **The Sneaky Real-World Twist (Ill-Conditioning):** What if Receipt #2 is *almost* twice Receipt #1, differing by just 1 penny? In theory the matrix is invertible, **but even a tiny 0.1% sensor rounding error blows up your answer wildly!**
"""
        ),
        md(
            """
## Layer 2 — Clean Mathematics & Glass-Box Implementation

Given a matrix $\\mathbf{A} \\in \\mathbb{R}^{n \\times n}$, **Gaussian elimination** applies row operations to turn $\\mathbf{A}$ into **row-echelon form** with ones along the diagonal.

### Numerical Pitfall Fixed from 2021 Naive Implementations
1. **NumPy 2.x compatibility:** Replaced removed `dtype=np.float_` with `dtype=np.float64`.
2. **Partial pivoting (`argmax |A[r:, c]|`):** Checking exact equality `A[k, k] == 0` fails when a pivot is `1e-16` due to floating-point rounding. Selecting the largest-magnitude pivot in the column prevents catastrophic amplification!
3. **Condition number $\\kappa(\\mathbf{A}) = \\sigma_{\\max} / \\sigma_{\\min}$:** Tells us *how close* a matrix is to being singular — not just a binary `True/False`!
"""
        ),
        code(
            """
from math_for_ml import linear_algebra as la

# Glass-box row echelon with partial pivoting (mirrors math_for_ml.linear_algebra.row_echelon)
A_singular = np.array(
    [
        [2, 0, 0, 0],
        [0, 3, 0, 0],
        [0, 0, 4, 4],  # Row 2 and Row 3 are proportional!
        [0, 0, 5, 5],
    ],
    dtype=np.float64,
)

A_invertible = np.array(
    [
        [0, 7, -5, 3],
        [2, 8, 0, 4],
        [3, 12, 0, 5],
        [1, 3, 1, 3],
    ],
    dtype=np.float64,
)

res_s = la.row_echelon(A_singular)
res_i = la.row_echelon(A_invertible)

print("Singular matrix  -> is_singular:", res_s.is_singular, "| rank:", res_s.rank)
print("Invertible matrix -> is_singular:", res_i.is_singular, "| rank:", res_i.rank, "| cond:", f"{res_i.condition_number:.2f}")
print("\\nRow-echelon form of invertible matrix:\\n", np.round(res_i.echelon, 3))
assert res_s.is_singular and not res_i.is_singular
"""
        ),
        md(
            """
## Layer 3 — Real-World AI/ML Experiment: Collinear IoT Sensor Calibration & Ridge Regularization

Suppose a smart-building thermostat logs **two nearly redundant sensors**:
- Sensor 1 measures room temperature in **Celsius** ($x_1$).
- Sensor 2 measures the same room in **Fahrenheit** ($x_2 \\approx 1.8 x_1 + 32 + \\epsilon_{\\text{noise}}$).

We want to predict energy usage $y = 5 + 2 x_1 + \\text{noise}$. Watch how **Ordinary Least Squares** $(\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T\\mathbf{y}$ explodes because $\\mathbf{X}^T\\mathbf{X}$ is nearly singular, and how adding a tiny **Ridge penalty** $(\\mathbf{X}^T\\mathbf{X} + \\lambda \\mathbf{I})$ shifts every eigenvalue away from zero!
"""
        ),
        code(
            """
from sklearn.linear_model import Ridge

rng = np.random.default_rng(42)
n = 120
temp_c = rng.uniform(15.0, 35.0, size=n)
noise_levels = np.logspace(-6, -1, 18)

cond_numbers = []
ols_norms = []
ridge_norms = []

for sensor_jitter in noise_levels:
    temp_f = 1.8 * temp_c + 32.0 + rng.normal(0.0, sensor_jitter, size=n)
    X = np.column_stack([np.ones(n), temp_c, temp_f])
    y = 5.0 + 2.0 * temp_c + rng.normal(0.0, 0.4, size=n)

    cond_numbers.append(np.linalg.cond(X.T @ X))
    w_ols = la.ridge_regression_fit(X, y, reg_lambda=0.0)
    w_ridge = la.ridge_regression_fit(X, y, reg_lambda=1.0)
    ols_norms.append(np.linalg.norm(w_ols))
    ridge_norms.append(np.linalg.norm(w_ridge))

# 2026 Production Parity: verify our closed-form Ridge against scikit-learn 1.9 Ridge
w_sk = Ridge(alpha=1.0, fit_intercept=False).fit(X, y).coef_
assert np.allclose(w_ridge, w_sk, atol=1e-10)
print(f"scikit-learn Ridge parity error: {np.max(np.abs(w_ridge - w_sk)):.2e}")
print(f"Singular-value spectrum (np.linalg.svdvals): {np.round(la.singular_values(X), 4)}")

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
axes[0].loglog(noise_levels, cond_numbers, marker="o", linewidth=2.2, color="#DC2626")
axes[0].set(
    title="How Collinearity Explodes Condition Number",
    xlabel="Sensor 2 jitter (std dev)",
    ylabel="cond(X^T X)",
)
axes[0].invert_xaxis()

axes[1].loglog(noise_levels, ols_norms, marker="s", linewidth=2.2, label="Unregularized OLS (λ=0)", color="#DC2626")
axes[1].loglog(noise_levels, ridge_norms, marker="^", linewidth=2.2, label="Ridge Regression (λ=1)", color="#059669")
axes[1].set(
    title="Weight Norm Explosion vs. Ridge Stabilization",
    xlabel="Sensor 2 jitter (std dev)",
    ylabel="Weight vector norm ||w||_2",
)
axes[1].invert_xaxis()
axes[1].legend()

plt.tight_layout()
plt.show()
plt.close(fig)

print(f"Tightest collinearity cond(X^T X) = {cond_numbers[0]:.2e}")
print(f"  OLS ||w||_2   = {ols_norms[0]:,.1f}  (wildly cancelling +million / -million weights!)")
print(f"  Ridge ||w||_2 = {ridge_norms[0]:.2f}  (clean, stable generalization)")
"""
        ),
        md(
            """
## Try It Yourself!
1. Change `reg_lambda=1.0` to `1e-4`, `0.01`, and `100.0`. How does prediction RMSE trade off against weight stability (the classic **bias-variance trade-off**)?
2. Construct a $4 \\times 4$ matrix whose third row is `row0 + 2 * row1` and verify `la.is_singular(M)` returns `True`.
"""
        ),
    ]
    return rel, build_notebook(cells)


def nb_02_gram_schmidt_and_qr() -> tuple[str, NotebookNode]:
    rel = "notebooks/01_linear_algebra/02_gram_schmidt_and_qr.ipynb"
    cells = [
        header_cell(
            title="1.2 Orthonormal Bases, Gram-Schmidt & QR Decomposition",
            pillar="Pillar I — Linear Algebra",
            rel_path=rel,
            coursera_origin="Linear Algebra · Gram-Schmidt Process",
            read_time="15 min",
            web_lab_tab="basis-lab",
            summary=(
                "Learn how to turn skewed, messy directions into crisp perpendicular unit axes, "
                "why **Modified Gram-Schmidt** defeats Classical Gram-Schmidt by 5+ orders of "
                "magnitude on real floating-point computers, and how **QR decomposition** solves regression stably."
            ),
        ),
        bootstrap_cell(),
        md(
            """
## Layer 1 — Everyday Intuition (Ages 12+)

Imagine describing where a treasure chest sits in a park using two skewed paths: *"Walk Northeast"* and *"Walk slightly-more-East Northeast"*. Those directions overlap, so moving along one accidentally shifts you along the other!

**Gram-Schmidt** fixes this in two joyful steps for each new vector:
1. **Subtract its shadow** along every perpendicular compass direction you already built.
2. **Stretch or shrink** what remains so its length is exactly **1** (a clean unit ruler!). If nothing remains, the vector was redundant — throw it away and mark its column as zero.
"""
        ),
        md(
            """
## Layer 2 — Classical vs. Modified Gram-Schmidt & Matrix Shapes

Given columns $\\mathbf{a}_1, \\dots, \\mathbf{a}_n \\in \\mathbb{R}^m$:
- **Classical Gram-Schmidt (CGS)** subtracts all projections against the *original* $\\mathbf{a}_k$ at once:
  $$\\mathbf{u}_k = \\mathbf{a}_k - \\sum_{j=1}^{k-1} (\\mathbf{a}_k^T \\mathbf{q}_j)\\mathbf{q}_j, \\quad \\mathbf{q}_k = \\frac{\\mathbf{u}_k}{\\|\\mathbf{u}_k\\|_2}$$
- **Modified Gram-Schmidt (MGS)** updates $\\mathbf{v}$ *sequentially* after subtracting each component:
  $$\\mathbf{v} \\leftarrow \\mathbf{v} - (\\mathbf{v}^T \\mathbf{q}_j)\\mathbf{q}_j \\quad \\text{for } j = 1, \\dots, k-1$$

In exact pencil-and-paper arithmetic, CGS and MGS are **100% identical**. In 64-bit floating point, they behave dramatically differently!
"""
        ),
        code(
            """
from math_for_ml import linear_algebra as la

V = np.array(
    [
        [1, 0, 2, 6],
        [0, 1, 8, 2],
        [2, 8, 3, 1],
        [1, -6, 2, 3],
    ],
    dtype=np.float64,
)
Q = la.gram_schmidt(V, method="modified")
print("Orthonormal basis Q:\\n", np.round(Q, 4))
print("Q^T @ Q (must be Identity):\\n", np.round(Q.T @ Q, 10))
assert np.allclose(Q.T @ Q, np.eye(4), atol=1e-12)

# Dependent columns drop to zero -> subspace dimension = 2
C = np.array([[1, 0, 2], [0, 1, -3], [1, 0, 2]], dtype=np.float64)
print(f"Column-space dimension of 3x3 rank-deficient C: {la.subspace_dimension(C)}")
assert la.subspace_dimension(C) == 2
"""
        ),
        md(
            """
## Layer 3 — Real-World Experiment: Numerical Stability on Hilbert Matrices & QR Polynomial Fitting

In scientific computing, recommendation systems, and orthogonal LoRA/adapter layers, we often orthogonalize **nearly collinear feature matrices** (like polynomial Vandermonde matrices $[1, x, x^2, \\dots, x^d]$ or **Hilbert matrices** $H_{ij} = \\frac{1}{i+j-1}$).

Below we:
1. Measure orthogonality loss $\\|\\mathbf{Q}^T\\mathbf{Q} - \\mathbf{I}\\|_F$ for Classical GS vs. Modified GS vs. Householder QR (`np.linalg.qr`).
2. Fit a high-degree polynomial via **Normal Equations** $(\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T\\mathbf{y}$ (which squares the condition number $\\kappa(\\mathbf{X})^2$!) versus **QR Least Squares** (`R w = Q^T y`).
"""
        ),
        code(
            """
from scipy import linalg as sp_linalg

dims = np.arange(2, 13)
err_cgs, err_mgs, err_hh = [], [], []

for d in dims:
    H = 1.0 / (np.arange(1, d + 1)[:, None] + np.arange(1, d + 1)[None, :] - 1.0)
    Qc = la.gram_schmidt(H, method="classical")
    Qm = la.gram_schmidt(H, method="modified")
    Qh, _ = sp_linalg.qr(H, mode="economic")
    eye_d = np.eye(d)
    err_cgs.append(np.linalg.norm(Qc.T @ Qc - eye_d))
    err_mgs.append(np.linalg.norm(Qm.T @ Qm - eye_d))
    err_hh.append(np.linalg.norm(Qh.T @ Qh - eye_d))

# QR Polynomial Regression on noisy wave
rng = np.random.default_rng(7)
x_data = np.linspace(-1.0, 1.0, 45)
y_true = np.sin(2.5 * x_data) + 0.35 * np.cos(5.0 * x_data)
y_obs = y_true + rng.normal(0.0, 0.12, size=x_data.shape)
deg = 7
Phi = np.vander(x_data, N=deg + 1, increasing=True)
w_qr = la.qr_least_squares(Phi, y_obs)
y_pred = Phi @ w_qr

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
axes[0].semilogy(dims, err_cgs, "o-", label="Classical Gram-Schmidt", color="#DC2626", lw=2.2)
axes[0].semilogy(dims, err_mgs, "s-", label="Modified Gram-Schmidt", color="#2563EB", lw=2.2)
axes[0].semilogy(dims, err_hh, "^--", label="Householder QR (LAPACK)", color="#059669", lw=2.2)
axes[0].set(
    title="Orthogonality Loss on Hilbert Matrices",
    xlabel="Matrix Dimension d",
    ylabel="||Q^T Q - I||_F (log scale)",
)
axes[0].legend()

axes[1].scatter(x_data, y_obs, s=28, alpha=0.75, label="Noisy measurements", color="#475569")
axes[1].plot(x_data, y_true, "--", label="True signal", color="#059669", lw=2.0)
axes[1].plot(x_data, y_pred, label=f"QR Polynomial fit (deg={deg})", color="#2563EB", lw=2.4)
axes[1].set(title="Stable Least-Squares Fitting via QR (A = Q R)", xlabel="x", ylabel="y")
axes[1].legend()

plt.tight_layout()
plt.show()
plt.close(fig)
print(f"At d=10 Hilbert: CGS loss = {err_cgs[8]:.2e} | MGS loss = {err_mgs[8]:.2e} | Householder = {err_hh[8]:.2e}")
"""
        ),
        md(
            """
## Try It Yourself!
1. Open the **[Interactive Basis & Gram-Schmidt Lab](https://joao-pedro-mb.github.io/Math-for-ML/#basis-lab)** and drag two basis vectors nearly on top of each other to see what happens to the area $\\det(B)$ and Gram-Schmidt orthogonal frame!
2. Increase polynomial `deg` from `7` to `15` and compare `qr_least_squares` against naive `np.linalg.solve(Phi.T @ Phi, Phi.T @ y_obs)`.
"""
        ),
    ]
    return rel, build_notebook(cells)


def nb_03_change_of_basis() -> tuple[str, NotebookNode]:
    rel = "notebooks/01_linear_algebra/03_change_of_basis_and_transformations.ipynb"
    cells = [
        header_cell(
            title="1.3 Change of Basis, Mirror Reflections & Color Spaces",
            pillar="Pillar I — Linear Algebra",
            rel_path=rel,
            coursera_origin="Linear Algebra · Reflecting Bear",
            read_time="15 min",
            web_lab_tab="basis-lab",
            summary=(
                "Master the most reusable trick in linear algebra — **change of basis** "
                "($\\mathbf{T} = \\mathbf{E}\\,\\mathbf{T}_E\\,\\mathbf{E}^T$) — by reflecting "
                "Panda Bear across a tilted mirror and then applying the exact same math to "
                "**RGB → YCbCr** image compression!"
            ),
        ),
        bootstrap_cell(),
        md(
            """
## Layer 1 — Everyday Intuition (Ages 12+)

Suppose you want to draw Panda Bear's reflection in a **diagonal mirror**. Doing the geometry directly in standard horizontal/vertical coordinates looks messy!

Instead, follow a 3-step trick any kid can picture:
1. **Tilt your head** so the mirror lies flat along your horizontal axis ($\\mathbf{E}^T$).
2. **Flip up-to-down** — super easy! Just multiply the vertical coordinate by $-1$: $\\mathbf{T}_E = \\begin{bmatrix}1 & 0 \\\\ 0 & -1\\end{bmatrix}$.
3. **Tilt your head back** to normal world coordinates ($\\mathbf{E}$).

Put all three steps into one matrix product: $\\mathbf{T} = \\mathbf{E}\\,\\mathbf{T}_E\\,\\mathbf{E}^T$.
"""
        ),
        md(
            """
## Layer 2 — Reflecting Panda Bear & Householder Invariants

In the original Coursera notebook, Panda Bear's polygons lived inside a missing hidden file `readonly/bearNecessities.py`. Here we provide a self-contained geometric Panda Bear (`datasets.load_panda_bear_polygons()`) and verify every mathematical invariant of a true reflection:
- **Involution:** $\\mathbf{T}^2 = \\mathbf{I}$ (reflecting twice brings Panda Bear right back!).
- **Distance preservation (Orthogonality):** $\\mathbf{T}^T \\mathbf{T} = \\mathbf{I}$.
- **Orientation flip:** $\\det(\\mathbf{T}) = -1$.
"""
        ),
        code(
            """
from math_for_ml import datasets, linear_algebra as la

bear_basis = np.array([[1.0, -1.0], [1.5, 2.0]])  # Column 0 = mirror axis!
E = la.gram_schmidt(bear_basis)
T_reflect = la.reflection_matrix_2d(bear_basis)

# Verify reflection invariants
assert np.allclose(T_reflect @ T_reflect, np.eye(2), atol=1e-12)
assert np.allclose(np.linalg.det(T_reflect), -1.0, atol=1e-12)
# Compare against D-dimensional Householder reflection across normal E[:, 1]
H = la.householder_reflection(E[:, 1])
assert np.allclose(T_reflect, H, atol=1e-12)

bear = datasets.load_panda_bear_polygons()

fig, ax = plt.subplots(figsize=(6.8, 6.2))
# Draw mirror line along E[:, 0]
t_line = np.linspace(-3.2, 3.2, 2)
ax.plot(t_line * E[0, 0], t_line * E[1, 0], "--", color="#0284C7", lw=2.4, label="Mirror axis (e1)")

def draw_bear(ax_obj, parts, *, transform=None, alpha=1.0, label_prefix=""):
    def tf(pts):
        return pts if transform is None else transform @ pts
    styles = [
        ("head_white", "#F8FAFC", "#0F172A", 2),
        ("left_ear_black", "#1E293B", "#0F172A", 1),
        ("right_ear_black", "#1E293B", "#0F172A", 1),
        ("left_patch_black", "#1E293B", "#1E293B", 3),
        ("right_patch_black", "#1E293B", "#1E293B", 3),
        ("left_eye_white", "#FFFFFF", "#FFFFFF", 4),
        ("right_eye_white", "#FFFFFF", "#FFFFFF", 4),
        ("nose_black", "#0F172A", "#0F172A", 4),
    ]
    for key, fc, ec, z in styles:
        p = tf(parts[key])
        ax_obj.fill(p[0], p[1], facecolor=fc, edgecolor=ec, lw=1.2, alpha=alpha, zorder=z)
    sm = tf(parts["smile_line"])
    ax_obj.plot(sm[0], sm[1], color="#0F172A", lw=1.8, alpha=alpha, zorder=5)
    head = tf(parts["head_white"])
    cx, cy = head[0].mean(), head[1].mean()
    ax_obj.text(cx, cy - 0.92, label_prefix, ha="center", fontweight="bold", fontsize=10)

draw_bear(ax, bear, alpha=1.0, label_prefix="Original Panda")
draw_bear(ax, bear, transform=T_reflect, alpha=0.85, label_prefix="Reflected (T @ x)")

ax.quiver(0, 0, E[0, 0], E[1, 0], angles="xy", scale_units="xy", scale=1, color="#2563EB", width=0.01, zorder=6)
ax.quiver(0, 0, E[0, 1], E[1, 1], angles="xy", scale_units="xy", scale=1, color="#DC2626", width=0.01, zorder=6)
ax.set(xlim=(-2.8, 3.0), ylim=(-2.8, 3.0), aspect="equal", title="Reflecting Panda Bear via T = E diag(1, -1) E^T")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
plt.close(fig)
"""
        ),
        md(
            """
## Layer 3 — Real-World AI/ML Experiment: Change of Basis in JPEG & Computer Vision (RGB → YCbCr)

Why do JPEG photos, H.264/AV1 video streams, and vision pipelines convert pixels from **Red-Green-Blue (`RGB`)** into a new basis **Luminance + Chroma (`YCbCr`)**?

Because natural RGB channels are heavily correlated (when sunlight gets brighter, R, G, and B all rise together!). Changing basis with the standard ITU-R BT.601 matrix concentrates **>85% of the visual energy into a single brightness axis `Y`**, allowing chroma channels `Cb` and `Cr` to be heavily compressed with almost zero visible loss!
"""
        ),
        code(
            """
import einops

# Generate a synthetic natural sunset gradient patch (correlated RGB pixels)
h, w = 64, 64
gx, gy = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
sun = np.exp(-((gx - 0.65) ** 2 + (gy - 0.35) ** 2) / 0.08)
R = np.clip(0.25 + 0.55 * (1 - gy) + 0.45 * sun, 0, 1)
G = np.clip(0.20 + 0.48 * (1 - gy) + 0.38 * sun, 0, 1)
B = np.clip(0.28 + 0.42 * (1 - gy) + 0.15 * sun, 0, 1)
rgb_img = np.stack([R, G, B], axis=-1)
# 2026 einops: self-documenting named-axis tensor reshaping instead of cryptic .reshape(-1, 3)
pixels = einops.rearrange(rgb_img, "h w c -> (h w) c")

# Standard BT.601 change-of-basis matrix: RGB -> YCbCr
M_ycbcr = np.array(
    [
        [0.299, 0.587, 0.114],
        [-0.168736, -0.331264, 0.5],
        [0.5, -0.418688, -0.081312],
    ]
)
ycbcr = einops.einsum(pixels, M_ycbcr, "pix rgb, ycc rgb -> pix ycc")

rgb_var = np.var(pixels, axis=0)
ycbcr_var = np.var(ycbcr, axis=0)

fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6))
axes[0].imshow(rgb_img)
axes[0].set_title("Original RGB Patch")
axes[0].axis("off")

axes[1].bar(["R", "G", "B"], rgb_var / rgb_var.sum() * 100, color=["#DC2626", "#059669", "#2563EB"])
axes[1].set(title="Energy Spread in RGB Basis (%)", ylabel="% of Total Variance", ylim=(0, 100))

axes[2].bar(["Y (Luma)", "Cb (Blue-diff)", "Cr (Red-diff)"], ycbcr_var / ycbcr_var.sum() * 100, color=["#0F172A", "#0284C7", "#D97706"])
axes[2].set(title="Energy Concentrated in YCbCr Basis (%)", ylim=(0, 100))

plt.tight_layout()
plt.show()
plt.close(fig)
print(f"Variance in Y channel alone: {ycbcr_var[0] / ycbcr_var.sum() * 100:.1f}% (vs max RGB channel: {rgb_var.max() / rgb_var.sum() * 100:.1f}%)")
"""
        ),
        md(
            """
## Try It Yourself!
1. Change `bear_basis` to `np.array([[1.0, 0.0], [1.0, 1.0]])` (a 45° mirror!) and verify that reflecting $(x, y)$ swaps coordinates into $(y, x)$.
2. Invert `M_ycbcr` via `np.linalg.inv(M_ycbcr)` and reconstruct the sunset image after setting `Cb` and `Cr` to their mean — notice how readable the scene stays!
"""
        ),
    ]
    return rel, build_notebook(cells)


def nb_04_pagerank() -> tuple[str, NotebookNode]:
    rel = "notebooks/01_linear_algebra/04_pagerank_and_markov_chains.ipynb"
    cells = [
        header_cell(
            title="1.4 Eigenvectors, Markov Chains & Personalized PageRank",
            pillar="Pillar I — Linear Algebra",
            rel_path=rel,
            coursera_origin="Linear Algebra · PageRank",
            read_time="18 min",
            web_lab_tab="pagerank-lab",
            summary=(
                "See how eigenvalues powered Google Search, why **spider traps** break naive "
                "random walks, and how **Personalized PageRank** powers modern citation ranking, "
                "recommendation engines, and GraphRAG retrieval!"
            ),
        ),
        bootstrap_cell(),
        md(
            """
## Layer 1 — Everyday Intuition (Ages 12+)

Imagine **100 curious explorers ("Procrastinating Pats")** surfing a mini-internet of 6 websites. Every minute, each explorer clicks a random link on the page they're on. After a few dozen clicks, traffic settles into an **equilibrium** — popular pages that receive links from *other* popular pages hold the most explorers!

**What can go wrong?** Enter *Geoff's Website* — a sneaky page that only links to **itself** (a **spider trap**!). Without a safety hatch, every explorer who lands on Geoff's page is trapped forever.  
**The Fix (Damping $d \\approx 0.85$):** With probability $1 - d = 15\\%$, an explorer gets bored and **teleports** to a random page!
"""
        ),
        md(
            """
## Layer 2 — Power Iteration vs. Exact Spectral Eigenvector

The column-stochastic link matrix $\\mathbf{L} \\in \\mathbb{R}^{n \\times n}$ has $L_{ij} = \\Pr(\\text{jump } j \\to i)$. With teleportation distribution $\\mathbf{v}$ (uniform $\\mathbf{1}/n$ for standard PageRank, or topic-weighted for **Personalized PageRank**):

$$\\mathbf{r}^{(t+1)} = d \\left( \\mathbf{L}\\mathbf{r}^{(t)} + \\mathbf{v} \\sum_{j \\in \\text{dangling}} r_j^{(t)} \\right) + (1 - d)\\mathbf{v}$$

Notice we **never materialize** the dense $n \\times n$ matrix $\\mathbf{M} = d\\mathbf{L} + (1-d)\\mathbf{v}\\mathbf{1}^T$ — keeping memory $O(\\text{edges})$ instead of $O(n^2)$!
"""
        ),
        code(
            """
from math_for_ml import datasets, linear_algebra as la

# 1. Imperial's 6-website micro-internet
L6, names6 = datasets.load_micro_internet(with_spider_trap=False)
res6 = la.pagerank(L6, damping=1.0, scale=100.0)
spec6 = la.pagerank_spectral(L6, damping=1.0, scale=100.0)
assert np.allclose(res6.scores, spec6, atol=1e-6)

# 2. Expanded 7-website internet with Geoff's spider trap
L7, names7 = datasets.load_micro_internet(with_spider_trap=True)
res7_trap = la.pagerank(L7, damping=1.0, scale=100.0, max_iter=300)
res7_damped = la.pagerank(L7, damping=0.85, scale=100.0)

fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
axes[0].bar(names6, res6.scores, color="#2563EB")
axes[0].set(title=f"6-Site Micro-Internet (converged in {res6.iterations} steps)", ylabel="Expected Surfers (out of 100)")
axes[0].tick_params(axis="x", rotation=25)

x_idx = np.arange(len(names7))
w = 0.36
axes[1].bar(x_idx - w / 2, res7_trap.scores, width=w, label="No Damping (d=1.0) — Trapped!", color="#DC2626")
axes[1].bar(x_idx + w / 2, res7_damped.scores, width=w, label="With Damping (d=0.85)", color="#059669")
axes[1].set(title="Escaping Geoff's Spider Trap via Teleportation", ylabel="Expected Surfers (out of 100)")
axes[1].set_xticks(x_idx)
axes[1].set_xticklabels(names7, rotation=25)
axes[1].legend()

plt.tight_layout()
plt.show()
plt.close(fig)
"""
        ),
        md(
            """
## Layer 3 — Real-World AI/ML Experiment: Personalized PageRank on an ML Citation Graph & Scaling Benchmark

Modern **GraphRAG**, **Pinterest Pixie**, and **GitHub/academic recommender engines** replace uniform teleportation $\\mathbf{v} = \\frac{1}{n}\\mathbf{1}$ with a **user-personalized seed vector $\\mathbf{v}$**!

Below we rank 10 landmark AI papers under two different researcher profiles (*Computer Vision* vs. *NLP & Retrieval*) and compare the runtime of full `np.linalg.eig` ($O(n^3)$) vs. Power Iteration ($O(k \\cdot n^2)$ dense / $O(k \\cdot |E|)$ sparse).
"""
        ),
        code(
            """
import time

L_ml, titles, domains = datasets.load_ml_citation_graph()
v_vision = np.array([1.0 if d == "Vision" else 0.0 for d in domains])
v_nlp = np.array([1.0 if d in ("NLP", "Retrieval") else 0.0 for d in domains])

pr_vision = la.pagerank(L_ml, damping=0.80, personalization=v_vision)
pr_nlp = la.pagerank(L_ml, damping=0.80, personalization=v_nlp)

# Runtime scaling: Dense np.linalg.eig vs Dense Power Iter vs 2026 SciPy 1.18 Sparse csc_array
sizes = [40, 100, 200, 350]
t_eig, t_pow = [], []
for sz in sizes:
    G = datasets.generate_web_graph(sz, seed=42)
    t0 = time.perf_counter()
    la.pagerank_spectral(G, damping=0.85)
    t_eig.append((time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    la.pagerank(G, damping=0.85, tol=1e-7)
    t_pow.append((time.perf_counter() - t0) * 1000)

# Web-Scale 2026 Benchmark: 10,000 web pages via scipy.sparse.csc_array (O(nnz) memory!)
sparse_web = datasets.generate_sparse_web_graph(n=10_000, avg_out_degree=6, seed=42)
t0 = time.perf_counter()
pr_10k = la.pagerank_sparse(sparse_web, damping=0.85, tol=1e-7)
t_10k_ms = (time.perf_counter() - t0) * 1000
print(
    f"10,000-Page Sparse PageRank (scipy.sparse.csc_array, {sparse_web.nnz:,} edges): "
    f"{t_10k_ms:.2f} ms ({pr_10k.iterations} iters, dense equivalent would need 800 MB RAM!)"
)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
y_pos = np.arange(len(titles))
h = 0.36
axes[0].barh(y_pos - h / 2, pr_vision.scores * 100, height=h, label="Vision Researcher Seed", color="#2563EB")
axes[0].barh(y_pos + h / 2, pr_nlp.scores * 100, height=h, label="NLP / RAG Researcher Seed", color="#D97706")
axes[0].set(title="Personalized PageRank on Landmark AI Papers", xlabel="Importance Score (%)")
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(titles, fontsize=8.5)
axes[0].invert_yaxis()
axes[0].legend()

axes[1].plot(sizes, t_eig, "o-", label="Exact np.linalg.eig  O(n^3)", color="#DC2626", lw=2.2)
axes[1].plot(sizes, t_pow, "s-", label="Power Iteration", color="#059669", lw=2.2)
axes[1].set(title="Why Web-Scale Search Uses Power Iteration", xlabel="Number of Web Pages (n)", ylabel="Wall-Clock Time (ms)")
axes[1].legend()

plt.tight_layout()
plt.show()
plt.close(fig)
print(f"At n={sizes[-1]} pages: eig = {t_eig[-1]:.1f} ms vs Power Iteration = {t_pow[-1]:.2f} ms ({t_eig[-1] / max(t_pow[-1], 1e-4):.1f}x faster)")
"""
        ),
        md(
            """
## Try It Yourself!
1. Play with the **[Live Interactive PageRank & Spider-Trap Lab](https://joao-pedro-mb.github.io/Math-for-ML/#pagerank-lab)** and toggle Geoff's website on and off while sliding damping $d$ from `0.50` to `1.00`.
2. Set `personalization` to concentrate 100% on `"RAG (2020)"` and inspect which earlier foundational papers rank highest as its intellectual ancestors!
"""
        ),
    ]
    return rel, build_notebook(cells)
