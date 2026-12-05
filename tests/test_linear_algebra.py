"""Mathematical invariant and edge-case tests for Pillar I (Linear Algebra)."""

from __future__ import annotations

import numpy as np
import pytest

from math_for_ml import datasets
from math_for_ml import linear_algebra as la


def test_row_echelon_and_singularity_detection() -> None:
    singular = np.array(
        [
            [2, 0, 0, 0],
            [0, 3, 0, 0],
            [0, 0, 4, 4],
            [0, 0, 5, 5],
        ],
        dtype=np.float64,
    )
    res_s = la.row_echelon(singular)
    assert res_s.is_singular is True
    assert res_s.rank == 3
    assert la.is_singular(singular) is True

    invertible = np.array(
        [
            [0, 7, -5, 3],
            [2, 8, 0, 4],
            [3, 12, 0, 5],
            [1, 3, 1, 3],
        ],
        dtype=np.float64,
    )
    orig_copy = invertible.copy()
    res_i = la.row_echelon(invertible)
    assert res_i.is_singular is False
    assert res_i.rank == 4
    assert res_i.pivot_swaps >= 1
    np.testing.assert_array_equal(invertible, orig_copy)


def test_ridge_regression_stabilizes_collinear_features() -> None:
    rng = np.random.default_rng(123)
    n = 100
    x1 = rng.uniform(0.0, 10.0, size=n)
    x2 = 2.0 * x1 + rng.normal(0.0, 1e-5, size=n)
    X = np.column_stack([np.ones(n), x1, x2])
    y = 3.0 + 1.5 * x1 + rng.normal(0.0, 0.25, size=n)

    w_ols = la.ridge_regression_fit(X, y, reg_lambda=0.0)
    w_ridge = la.ridge_regression_fit(X, y, reg_lambda=1.0)
    assert np.linalg.norm(w_ridge) < 0.05 * np.linalg.norm(w_ols)
    # Predictions remain accurate under Ridge
    rmse_ridge = float(np.sqrt(np.mean((X @ w_ridge - y) ** 2)))
    assert rmse_ridge < 0.4


def test_gram_schmidt_orthonormality_and_mgs_beats_cgs_on_hilbert() -> None:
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
    np.testing.assert_allclose(Q.T @ Q, np.eye(4), atol=1e-12)
    # Idempotence: applying Gram-Schmidt again reproduces Q
    np.testing.assert_allclose(la.gram_schmidt(Q), Q, atol=1e-12)

    # Linearly dependent column becomes zero and subspace dimension drops
    C = np.array([[1, 0, 2], [0, 1, -3], [1, 0, 2]], dtype=np.float64)
    assert la.subspace_dimension(C) == 2

    # On an ill-conditioned 10x10 Hilbert matrix, Modified GS preserves orthogonality far better
    H = 1.0 / (np.arange(1, 11)[:, None] + np.arange(1, 11)[None, :] - 1.0)
    Q_cgs = la.gram_schmidt(H, method="classical")
    Q_mgs = la.gram_schmidt(H, method="modified")
    err_cgs = float(np.linalg.norm(Q_cgs.T @ Q_cgs - np.eye(10)))
    err_mgs = float(np.linalg.norm(Q_mgs.T @ Q_mgs - np.eye(10)))
    assert err_mgs < err_cgs * 1e-2


def test_qr_factorize_and_least_squares() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 5))
    true_w = np.array([1.0, -2.5, 0.7, 3.2, -0.4])
    y = X @ true_w

    Q, R = la.qr_factorize(X)
    np.testing.assert_allclose(Q @ R, X, atol=1e-12)
    np.testing.assert_allclose(Q.T @ Q, np.eye(5), atol=1e-12)
    np.testing.assert_allclose(np.tril(R, k=-1), 0.0, atol=1e-12)
    np.testing.assert_allclose(la.qr_least_squares(X, y), true_w, atol=1e-11)


def test_reflection_and_householder_invariants() -> None:
    bear_basis = np.array([[1.0, -1.0], [1.5, 2.0]])
    T = la.reflection_matrix_2d(bear_basis)
    # Orthogonal involution with determinant -1
    np.testing.assert_allclose(T @ T, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(T.T @ T, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(T), -1.0, atol=1e-12)
    # Mirror axis vector is an eigenvector with eigenvalue +1
    mirror_vec = bear_basis[:, 0]
    np.testing.assert_allclose(T @ mirror_vec, mirror_vec, atol=1e-12)

    H = la.householder_reflection(np.array([1.0, -2.0, 3.0]))
    np.testing.assert_allclose(H @ H, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(H), -1.0, atol=1e-12)


def test_pagerank_matches_spectral_handles_dangling_and_personalization() -> None:
    L, names = datasets.load_micro_internet(with_spider_trap=False)
    res = la.pagerank(L, damping=1.0, tol=1e-11, scale=100.0)
    spec = la.pagerank_spectral(L, damping=1.0, scale=100.0)
    assert res.converged is True
    np.testing.assert_allclose(res.scores, spec, atol=1e-6)
    assert names[int(np.argmax(res.scores))] == "CatBabel"

    # Dangling node (column 2 has zero outgoing links) still sums to 1.0
    L_dangling = np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    res_d = la.pagerank(L_dangling, damping=0.85, tol=1e-11)
    spec_d = la.pagerank_spectral(L_dangling, damping=0.85)
    np.testing.assert_allclose(np.sum(res_d.scores), 1.0, atol=1e-12)
    np.testing.assert_allclose(res_d.scores, spec_d, atol=1e-7)

    # Personalized PageRank shifts mass toward selected domain
    L_ml, _, domains = datasets.load_ml_citation_graph()
    v_vision = np.array([1.0 if d == "Vision" else 0.0 for d in domains])
    v_nlp = np.array([1.0 if d == "NLP" else 0.0 for d in domains])
    pr_vision = la.pagerank(L_ml, damping=0.85, personalization=v_vision)
    pr_nlp = la.pagerank(L_ml, damping=0.85, personalization=v_nlp)
    vision_idx = [i for i, d in enumerate(domains) if d == "Vision"]
    nlp_idx = [i for i, d in enumerate(domains) if d == "NLP"]
    assert np.sum(pr_vision.scores[vision_idx]) > np.sum(pr_nlp.scores[vision_idx])
    assert np.sum(pr_nlp.scores[nlp_idx]) > np.sum(pr_vision.scores[nlp_idx])


def test_validation_errors() -> None:
    with pytest.raises(ValueError):
        la.pagerank(np.eye(3), damping=1.5)
    with pytest.raises(ValueError):
        la.householder_reflection(np.zeros(3))


def test_sparse_pagerank_and_sklearn_ridge_parity() -> None:
    from scipy import sparse
    from sklearn.linear_model import Ridge

    # 1. Sparse PageRank matches dense PageRank exactly
    L_dense = datasets.generate_web_graph(n=40, seed=9)
    L_sparse = sparse.csc_array(L_dense)
    r_dense = la.pagerank(L_dense, damping=0.85, tol=1e-11)
    r_sparse = la.pagerank_sparse(L_sparse, damping=0.85, tol=1e-11)
    assert r_sparse.converged is True
    np.testing.assert_allclose(r_sparse.scores, r_dense.scores, atol=1e-9)

    # 2. Web-scale 2,000-node sparse graph converges cleanly and sums to 1
    big_graph = datasets.generate_sparse_web_graph(n=2000, avg_out_degree=5, seed=7)
    res_big = la.pagerank_sparse(big_graph, damping=0.85, tol=1e-7)
    assert res_big.converged is True
    np.testing.assert_allclose(np.sum(res_big.scores), 1.0, atol=1e-12)

    # 3. Ridge regression matches scikit-learn Ridge(fit_intercept=False)
    rng = np.random.default_rng(7)
    X = rng.normal(size=(50, 4))
    y = rng.normal(size=(50,))
    w_ours = la.ridge_regression_fit(X, y, reg_lambda=2.5)
    w_sk = Ridge(alpha=2.5, fit_intercept=False).fit(X, y).coef_
    np.testing.assert_allclose(w_ours, w_sk, atol=1e-11)
    assert la.singular_values(X).shape == (4,)
