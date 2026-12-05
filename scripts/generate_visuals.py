"""Generate deterministic showcase figures under assets/figures/ for README and docs."""

from __future__ import annotations

import os
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg as sp_linalg

from math_for_ml import calculus, datasets, pca, plotting
from math_for_ml import linear_algebra as la

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "assets" / "figures"


def fig_01_linear_algebra() -> None:
    """Hilbert Gram-Schmidt stability + Collinear Sensor Ridge stabilization."""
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

    rng = np.random.default_rng(42)
    n = 120
    temp_c = rng.uniform(15.0, 35.0, size=n)
    jitters = np.logspace(-6, -1, 16)
    ols_norms, ridge_norms = [], []
    for jit in jitters:
        temp_f = 1.8 * temp_c + 32.0 + rng.normal(0.0, jit, size=n)
        X = np.column_stack([np.ones(n), temp_c, temp_f])
        y = 5.0 + 2.0 * temp_c + rng.normal(0.0, 0.4, size=n)
        ols_norms.append(np.linalg.norm(la.ridge_regression_fit(X, y, reg_lambda=0.0)))
        ridge_norms.append(np.linalg.norm(la.ridge_regression_fit(X, y, reg_lambda=1.0)))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].semilogy(dims, err_cgs, "o-", color="#DC2626", lw=2.3, label="Classical Gram-Schmidt")
    axes[0].semilogy(dims, err_mgs, "s-", color="#2563EB", lw=2.3, label="Modified Gram-Schmidt")
    axes[0].semilogy(dims, err_hh, "^--", color="#059669", lw=2.3, label="SciPy Householder QR")
    axes[0].set(
        title="Orthogonality Loss on Hilbert Matrices",
        xlabel="Matrix Dimension d",
        ylabel="||Q^T Q - I||_F (log)",
    )
    axes[0].legend(fontsize=8.5)

    axes[1].loglog(jitters, ols_norms, "o-", color="#DC2626", lw=2.3, label="OLS (λ=0) — Explodes!")
    axes[1].loglog(
        jitters, ridge_norms, "s-", color="#059669", lw=2.3, label="Ridge (λ=1) — Stable"
    )
    axes[1].set(
        title="Collinear Sensor Calibration: OLS vs. Ridge",
        xlabel="Sensor 2 Jitter (std dev)",
        ylabel="Weight Norm ||w||_2",
    )
    axes[1].invert_xaxis()
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "01_linear_algebra_showcase.png", bbox_inches="tight")
    plt.close(fig)


def fig_02_pagerank_and_basis() -> None:
    """Reflecting Panda Bear + Personalized PageRank on ML landmark papers."""
    bear_basis = np.array([[1.0, -1.0], [1.5, 2.0]])
    E = la.gram_schmidt(bear_basis)
    T = la.reflection_matrix_2d(bear_basis)
    bear = datasets.load_panda_bear_polygons()

    L_ml, titles, domains = datasets.load_ml_citation_graph()
    v_vis = np.array([1.0 if d == "Vision" else 0.0 for d in domains])
    v_nlp = np.array([1.0 if d in ("NLP", "Retrieval") else 0.0 for d in domains])
    pr_vis = la.pagerank(L_ml, damping=0.80, personalization=v_vis)
    pr_nlp = la.pagerank(L_ml, damping=0.80, personalization=v_nlp)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    ax = axes[0]
    t_line = np.linspace(-3.0, 3.0, 2)
    ax.plot(
        t_line * E[0, 0], t_line * E[1, 0], "--", color="#0284C7", lw=2.2, label="Mirror Axis e1"
    )
    for tf, alpha in ((None, 1.0), (T, 0.82)):
        for key, fc, ec, z in (
            ("left_ear_black", "#1E293B", "#0F172A", 1),
            ("right_ear_black", "#1E293B", "#0F172A", 1),
            ("head_white", "#F8FAFC", "#0F172A", 2),
            ("left_patch_black", "#1E293B", "#1E293B", 3),
            ("right_patch_black", "#1E293B", "#1E293B", 3),
            ("left_eye_white", "#FFFFFF", "#FFFFFF", 4),
            ("right_eye_white", "#FFFFFF", "#FFFFFF", 4),
            ("nose_black", "#0F172A", "#0F172A", 4),
        ):
            pts = bear[key] if tf is None else tf @ bear[key]
            ax.fill(pts[0], pts[1], facecolor=fc, edgecolor=ec, lw=1.0, alpha=alpha, zorder=z)
    ax.set(
        xlim=(-2.7, 2.9),
        ylim=(-2.7, 2.9),
        aspect="equal",
        title="Change of Basis: Reflecting Bear (T = E diag(1,-1) E^T)",
    )
    ax.legend(loc="lower right", fontsize=8.5)

    y_pos = np.arange(len(titles))
    h = 0.36
    axes[1].barh(y_pos - h / 2, pr_vis.scores * 100, height=h, color="#2563EB", label="Vision Seed")
    axes[1].barh(
        y_pos + h / 2, pr_nlp.scores * 100, height=h, color="#D97706", label="NLP / RAG Seed"
    )
    axes[1].set(title="Personalized PageRank on Landmark AI Papers", xlabel="Authority Score (%)")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(titles, fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "02_pagerank_and_basis.png", bbox_inches="tight")
    plt.close(fig)


def fig_03_calculus_and_backprop() -> None:
    """Biometric Gaussian optimizer contour race + JAX XLA 2D curve painting MLP."""
    xh, yh = datasets.load_population_heights()

    def obj(p: np.ndarray) -> tuple[float, np.ndarray]:
        return calculus.chi_squared_objective(xh, yh, p)

    start = np.array([156.0, 4.5])
    bounds = [(145.0, 200.0), (1.5, 20.0)]
    tr_sgd = calculus.minimize_objective(
        obj, start, optimizer="sgd", lr=900.0, steps=100, bounds=bounds
    )
    tr_mom = calculus.minimize_objective(
        obj, start, optimizer="momentum", lr=350.0, momentum=0.8, steps=100, bounds=bounds
    )
    tr_adam = calculus.minimize_objective(
        obj, start, optimizer="adam", lr=0.45, steps=100, bounds=bounds
    )

    mu_g = np.linspace(154.0, 182.0, 70)
    sig_g = np.linspace(3.5, 13.0, 70)
    MU, SIG = np.meshgrid(mu_g, sig_g)
    Z = np.zeros_like(MU)
    for r in range(MU.shape[0]):
        for c in range(MU.shape[1]):
            Z[r, c], _ = obj(np.array([MU[r, c], SIG[r, c]]))

    t_curve, y_curve = datasets.load_parametric_curve(n_points=180, noise=0.01, seed=42)
    net0 = calculus.init_mlp([1, 14, 14, 2], activation="tanh", output_activation="sigmoid", seed=7)
    pred0 = calculus.mlp_forward(net0, t_curve).output
    net_trained, _ = calculus.train_mlp_jax(net0, t_curve, y_curve, epochs=500, lr=0.03)
    pred_fin = calculus.mlp_forward(net_trained, t_curve).output

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
    axes[0].contourf(MU, SIG, np.log10(Z + 1e-5), levels=20, cmap="viridis", alpha=0.88)
    axes[0].plot(
        tr_sgd.path[:, 0], tr_sgd.path[:, 1], "o-", ms=2.4, lw=1.8, color="#F87171", label="SGD"
    )
    axes[0].plot(
        tr_mom.path[:, 0],
        tr_mom.path[:, 1],
        "s-",
        ms=2.4,
        lw=1.8,
        color="#FBBF24",
        label="Momentum",
    )
    axes[0].plot(
        tr_adam.path[:, 0], tr_adam.path[:, 1], "^-", ms=2.4, lw=2.0, color="#34D399", label="Adam"
    )
    axes[0].set(
        title="Optimizer Trajectories on log10(χ²) Landscape",
        xlabel="Mean μ (cm)",
        ylabel="Std Dev σ (cm)",
    )
    axes[0].legend(fontsize=8.5)

    axes[1].scatter(
        y_curve[0], y_curve[1], s=14, alpha=0.35, color="#059669", label="Target 2D Curve"
    )
    axes[1].plot(pred0[0], pred0[1], ":", color="#94A3B8", lw=1.8, label="Epoch 0 (random)")
    axes[1].plot(
        pred_fin[0], pred_fin[1], color="#2563EB", lw=2.6, label="Epoch 500 (JAX XLA Adam)"
    )
    axes[1].set(
        title="Backpropagation Painting a Parametric Curve",
        xlabel="x(t)",
        ylabel="y(t)",
        xlim=(0.05, 0.95),
        ylim=(0.05, 0.95),
    )
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "03_calculus_and_backprop.png", bbox_inches="tight")
    plt.close(fig)


def fig_04_pca_and_embeddings() -> None:
    """Digit compression reconstructions + 2D PCA cluster map."""
    digits, labels = datasets.load_handwritten_digits(n_samples=1000, seed=42)
    X_digits = digits / 255.0
    res = pca.pca_svd(X_digits, num_components=30)

    sample_ids = [0, 1, 2, 3, 4, 5]
    rows = [np.hstack([X_digits[i].reshape(28, 28) for i in sample_ids])]
    for k in (2, 8, 25):
        rec_k = (res.codes[:, :k] @ res.principal_components[:, :k].T) + res.mean
        rows.append(np.hstack([np.clip(rec_k[i], 0, 1).reshape(28, 28) for i in sample_ids]))

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
    axes[0].imshow(np.vstack(rows), cmap="gray")
    axes[0].set_title("PCA Digit Compression: Original | k=2 | k=8 | k=25")
    axes[0].axis("off")

    for d, col in ((0, "#2563EB"), (1, "#D97706"), (4, "#059669"), (7, "#7C3AED")):
        mask = labels == d
        axes[1].scatter(
            res.codes[mask, 0], res.codes[mask, 1], s=18, alpha=0.65, color=col, label=f"Digit {d}"
        )
    axes[1].set(
        title="784-D Handwritten Digits in 2D PCA Space",
        xlabel="Principal Component 1",
        ylabel="Principal Component 2",
    )
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "04_pca_and_embeddings.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plotting.apply_style()
    fig_01_linear_algebra()
    fig_02_pagerank_and_basis()
    fig_03_calculus_and_backprop()
    fig_04_pca_and_embeddings()
    print(f"Generated 4 showcase figures in {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
