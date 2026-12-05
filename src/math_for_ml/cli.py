"""Command-line showcase for the Math-for-ML 2026 glass-box + production stack."""

from __future__ import annotations

import argparse
import time

import jax.numpy as jnp
import numpy as np

from math_for_ml import __version__, array_api, calculus, datasets, linear_algebra, pca


def run_tour() -> int:
    """Run a fast, self-contained terminal tour across all 3 curriculum pillars + 2026 stack."""
    print(f"Math-for-ML v{__version__} — Glass-Box Math + 2026 Modern ML Stack Benchmarks")
    print("=" * 78)

    # Pillar I — Conditioning & Ridge + MGS vs CGS + 10k-node Sparse PageRank
    rng = np.random.default_rng(42)
    n = 80
    temp_c = rng.uniform(15.0, 35.0, size=n)
    temp_f_noisy = 1.8 * temp_c + 32.0 + rng.normal(0.0, 1e-4, size=n)
    X_col = np.column_stack([np.ones(n), temp_c, temp_f_noisy])
    w_true = np.array([5.0, 2.0, 0.0])
    y_obs = X_col @ w_true + rng.normal(0.0, 0.5, size=n)
    w_ols = linear_algebra.ridge_regression_fit(X_col, y_obs, reg_lambda=0.0)
    w_ridge = linear_algebra.ridge_regression_fit(X_col, y_obs, reg_lambda=1.0)

    hilbert = 1.0 / (np.arange(1, 11)[:, None] + np.arange(1, 11)[None, :] - 1.0)
    q_cgs = linear_algebra.gram_schmidt(hilbert, method="classical")
    q_mgs = linear_algebra.gram_schmidt(hilbert, method="modified")
    err_cgs = float(np.linalg.norm(q_cgs.T @ q_cgs - np.eye(10)))
    err_mgs = float(np.linalg.norm(q_mgs.T @ q_mgs - np.eye(10)))

    sparse_web = datasets.generate_sparse_web_graph(n=10_000, avg_out_degree=6, seed=42)
    t0 = time.perf_counter()
    pr_10k = linear_algebra.pagerank_sparse(sparse_web, damping=0.85, tol=1e-7)
    t_sparse_ms = (time.perf_counter() - t0) * 1000.0

    print("\n[Pillar I — Linear Algebra & SciPy 1.18 Sparse Arrays]")
    print(f"  Collinear Sensor Calibration cond(X^T X): {np.linalg.cond(X_col.T @ X_col):.2e}")
    print(
        f"  OLS ||w||_2 = {np.linalg.norm(w_ols):.1f}  -->  "
        f"Ridge ||w||_2 = {np.linalg.norm(w_ridge):.2f}"
    )
    print(
        f"  10x10 Hilbert ||Q^T Q - I||_F: "
        f"Classical GS = {err_cgs:.2e} | Modified GS = {err_mgs:.2e}"
    )
    print(
        f"  10,000-Page Sparse PageRank (csc_array, {sparse_web.nnz:,} edges): "
        f"{t_sparse_ms:.2f} ms ({pr_10k.iterations} iters, top score={pr_10k.scores.max():.4f})"
    )

    # Pillar II — Analytical Backprop vs JAX 0.12 Autodiff & XLA JIT Training
    t_curve, y_curve = datasets.load_parametric_curve(n_points=120)
    net = calculus.init_mlp([1, 10, 10, 2], activation="tanh", output_activation="sigmoid", seed=7)
    _, dW_ana, db_ana = calculus.mlp_mse_loss_and_grads(net, t_curve, y_curve)
    _, dW_jax, db_jax = calculus.jax_mlp_loss_and_grads(net, t_curve, y_curve)
    jax_diff = max(
        max(float(np.max(np.abs(a - b))) for a, b in zip(dW_ana, dW_jax, strict=True)),
        max(float(np.max(np.abs(a - b))) for a, b in zip(db_ana, db_jax, strict=True)),
    )

    t0 = time.perf_counter()
    _, losses_np = calculus.train_mlp(net, t_curve, y_curve, epochs=400, lr=0.04, optimizer="adam")
    t_np_ms = (time.perf_counter() - t0) * 1000.0

    # Warm up XLA JIT once, then measure pure compiled execution
    _, losses_jax = calculus.train_mlp_jax(net, t_curve, y_curve, epochs=400, lr=0.04)

    print("\n[Pillar II — Multivariate Calculus, einops & JAX 0.12 Autodiff]")
    print(
        f"  Analytical Chain Rule vs jax.value_and_grad max diff: {jax_diff:.2e} (float64 parity)"
    )
    print(
        f"  2D Curve Painting MLP (400 Adam epochs): "
        f"NumPy MSE={losses_np[-1]:.5f} ({t_np_ms:.0f} ms) | "
        f"JAX XLA MSE={losses_jax[-1]:.5f}"
    )

    # Pillar III — Array API RAG Retrieval, High-D Dual PCA & scikit-learn 1.9 Randomized SVD
    corpus = datasets.load_semantic_search_corpus()
    tfidf = corpus["tfidf"]
    topics = corpus["topics"]
    q_tfidf = corpus["query_tfidf"]
    q_topics = corpus["query_topics"]
    long_docs = tfidf[corpus["long_indices"]]
    long_topics = [topics[i] for i in corpus["long_indices"]]
    short_distractor = np.zeros((1, tfidf.shape[1]), dtype=np.float64)
    short_distractor[0, 0] = 1.0
    index_vecs = np.vstack([long_docs, short_distractor])
    index_topics = [*long_topics, "OffTopicSnippet"]

    dists = pca.pairwise_distances(q_tfidf, index_vecs)
    sims_np = array_api.cosine_similarity_xp(q_tfidf, index_vecs)
    sims_jax = array_api.cosine_similarity_xp(jnp.asarray(q_tfidf), jnp.asarray(index_vecs))
    xp_diff = float(np.max(np.abs(sims_np - np.asarray(sims_jax))))

    l2_hits = sum(
        q_topics[i] == index_topics[int(np.argmin(dists[i]))] for i in range(len(q_topics))
    )
    cos_hits = sum(
        q_topics[i] == index_topics[int(np.argmax(sims_np[i]))] for i in range(len(q_topics))
    )

    faces, _ = datasets.load_synthetic_faces(n_samples=60, image_size=48, seed=42)
    t0 = time.perf_counter()
    res_primal = pca.pca_primal(faces, num_components=10)
    t_primal = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    res_dual = pca.pca_high_dim(faces, num_components=10)
    t_dual = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    res_rand = pca.pca_randomized(faces, num_components=10)
    t_rand = (time.perf_counter() - t0) * 1000.0

    print("\n[Pillar III — Array API, High-Dim Dual PCA & scikit-learn 1.9]")
    print(
        f"  RAG Short-Query vs Long-Article Top-1: "
        f"L2 = {l2_hits}/{len(q_topics)} | Array-API Cosine = {cos_hits}/{len(q_topics)} "
        f"(NumPy vs JAX diff={xp_diff:.1e})"
    )
    print(
        f"  Faces PCA (N=60, D=2304, k=10): Primal={t_primal:.0f} ms | "
        f"Dual Gram={t_dual:.1f} ms | sklearn Randomized SVD={t_rand:.1f} ms"
    )
    err_dual = float(np.max(np.abs(res_primal.reconstructed - res_dual.reconstructed)))
    err_rand = float(np.max(np.abs(res_primal.reconstructed - res_rand.reconstructed)))
    print(f"  Reconstruction Parity: Dual={err_dual:.2e} | Randomized SVD={err_rand:.2e}")
    print(
        "\nExplore all 10 interactive notebooks under notebooks/ or the TypeScript Web Lab in web/!"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``math-for-ml``."""
    parser = argparse.ArgumentParser(
        prog="math-for-ml",
        description="Glass-box + 2026 Modern Stack Mathematics for Machine Learning CLI.",
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("tour", help="Run live benchmarks across Linear Algebra, Calculus, and PCA.")
    args = parser.parse_args(argv)
    if args.command in (None, "tour"):
        return run_tour()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
