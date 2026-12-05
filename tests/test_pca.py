"""Tests for Pillar III (Statistics, Distances/Angles, Projections & 3-Way PCA Parity)."""

from __future__ import annotations

import numpy as np
import pytest

from math_for_ml import datasets, pca


def test_mean_cov_and_affine_invariants() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 4))
    np.testing.assert_allclose(pca.mean_naive(X), pca.mean_vec(X), atol=1e-12)
    np.testing.assert_allclose(pca.cov_naive(X), pca.cov_vec(X), atol=1e-12)
    np.testing.assert_allclose(pca.cov_vec(X), np.cov(X, rowvar=False, bias=True), atol=1e-12)

    A = rng.normal(size=(4, 4))
    b = rng.normal(size=(4,))
    X_aff = (A @ X.T).T + b
    np.testing.assert_allclose(
        pca.mean_vec(X_aff), pca.affine_mean(pca.mean_vec(X), A, b), atol=1e-12
    )
    np.testing.assert_allclose(
        pca.cov_vec(X_aff), pca.affine_covariance(pca.cov_vec(X), A, b), atol=1e-11
    )


def test_zca_whitening_and_mahalanobis_anomaly() -> None:
    rng = np.random.default_rng(9)
    base = rng.normal(size=(400, 2))
    stretch = np.array([[2.0, 1.8], [0.0, 0.35]])
    X = base @ stretch.T + np.array([10.0, 20.0])

    X_white, mu, _ = pca.zca_whiten(X, eps=1e-6)
    np.testing.assert_allclose(pca.mean_vec(X_white), np.zeros(2), atol=1e-12)
    np.testing.assert_allclose(pca.cov_vec(X_white), np.eye(2), atol=1e-3)

    # An off-diagonal point looks normal in 1D margins yet has huge Mahalanobis distance
    normal_pt = np.array([[10.0, 20.0]])
    off_corr_anomaly = np.array([[12.0, 19.0]])
    d_norm = pca.mahalanobis_distance(normal_pt, mu, pca.cov_vec(X))[0]
    d_anom = pca.mahalanobis_distance(off_corr_anomaly, mu, pca.cov_vec(X))[0]
    assert d_anom > d_norm + 3.0


def test_distances_angles_clipping_and_semantic_search() -> None:
    a = np.array([1.0, 0.0])
    b = np.array([1.0, np.sqrt(3.0)])
    np.testing.assert_allclose(pca.euclidean_distance(a, b), np.sqrt(3.0), rtol=1e-7)
    np.testing.assert_allclose(pca.vector_angle(a, b, degrees=True), 60.0, rtol=1e-6)

    # Identical high-precision vectors must return exact 0.0 (no NaN or sqrt(eps) drift)
    v = np.array([0.1, 0.2, 0.3, 0.7, 1.1])
    np.testing.assert_allclose(pca.vector_angle(v, v), 0.0, atol=1e-14)
    np.testing.assert_allclose(pca.vector_angle(v, -v, degrees=True), 180.0, atol=1e-12)

    with pytest.raises(ValueError):
        pca.vector_angle(np.zeros(3), a)

    # Pairwise distances match scalar distance
    X = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]])
    D = pca.pairwise_distances(X)
    np.testing.assert_allclose(D, [[0.0, 5.0, 10.0], [5.0, 0.0, 5.0], [10.0, 5.0, 0.0]], atol=1e-12)

    # Semantic search: Cosine beats Euclidean on multi-length corpus
    corpus = datasets.load_semantic_search_corpus()
    tfidf = corpus["tfidf"]
    topics = corpus["topics"]
    sims = pca.cosine_similarity_matrix(tfidf)
    np.fill_diagonal(sims, -np.inf)
    cos_acc = sum(topics[i] == topics[int(np.argmax(sims[i]))] for i in range(len(topics))) / len(
        topics
    )
    assert cos_acc == 1.0


def test_projection_matrix_invariants() -> None:
    B = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    P = pca.projection_matrix(B)
    expected = np.array([[5.0, 2.0, -1.0], [2.0, 2.0, 2.0], [-1.0, 2.0, 5.0]]) / 6.0
    np.testing.assert_allclose(P, expected, atol=1e-12)
    # Idempotence & symmetry
    np.testing.assert_allclose(P @ P, P, atol=1e-12)
    np.testing.assert_allclose(P.T, P, atol=1e-12)

    x = np.array([6.0, 0.0, 0.0])
    p = pca.project_subspace(x, B)
    np.testing.assert_allclose(p, np.array([5.0, 2.0, -1.0]), atol=1e-12)
    # Residual is orthogonal to projection
    np.testing.assert_allclose(p @ (x - p), 0.0, atol=1e-12)


@pytest.mark.parametrize(("n_samples", "n_features", "k"), [(30, 8, 3), (12, 40, 5)])
def test_three_pca_solvers_are_strictly_equivalent(
    n_samples: int,
    n_features: int,
    k: int,
) -> None:
    rng = np.random.default_rng(101 + n_features)
    X = rng.normal(size=(n_samples, n_features))

    r_primal = pca.pca_primal(X, num_components=k)
    r_dual = pca.pca_high_dim(X, num_components=k)
    r_svd = pca.pca_svd(X, num_components=k)

    for res in (r_primal, r_dual, r_svd):
        assert res.reconstructed.shape == X.shape
        assert res.mean.shape == (n_features,)
        assert res.principal_values.shape == (k,)
        assert res.principal_components.shape == (n_features, k)
        assert res.codes.shape == (n_samples, k)
        np.testing.assert_allclose(
            res.principal_components.T @ res.principal_components, np.eye(k), atol=1e-10
        )

    # Exact parity across Primal, Dual High-D, and SVD (fixing both 1/N^2 and (N,k) bugs!)
    for other in (r_dual, r_svd):
        np.testing.assert_allclose(r_primal.reconstructed, other.reconstructed, atol=1e-10)
        np.testing.assert_allclose(r_primal.mean, other.mean, atol=1e-12)
        np.testing.assert_allclose(r_primal.principal_values, other.principal_values, atol=1e-10)
        np.testing.assert_allclose(
            r_primal.principal_components, other.principal_components, atol=1e-9
        )
        np.testing.assert_allclose(
            r_primal.explained_variance_ratio, other.explained_variance_ratio, atol=1e-10
        )


def test_sklearn_randomized_pca_and_ledoit_wolf_shrinkage() -> None:
    faces, _ = datasets.load_synthetic_faces(n_samples=40, image_size=32, seed=42)
    r_svd = pca.pca_svd(faces, num_components=6)
    r_rand = pca.pca_randomized(faces, num_components=6, seed=42)
    np.testing.assert_allclose(r_svd.reconstructed, r_rand.reconstructed, atol=1e-5)
    np.testing.assert_allclose(r_svd.principal_values, r_rand.principal_values, rtol=1e-4)

    # High-D sensor regime where D=40 > N=25 (sample cov is singular, LedoitWolf succeeds!)
    rng = np.random.default_rng(7)
    X_train = rng.normal(size=(25, 40))
    normal_pt = rng.normal(size=(1, 40))
    anomaly_pt = np.full((1, 40), 4.0)
    dists, shrinkage = pca.ledoit_wolf_mahalanobis(X_train, np.vstack([normal_pt, anomaly_pt]))
    assert 0.0 < shrinkage <= 1.0
    assert dists[1] > dists[0] * 2.0
