"""Pillar III — Geometry, Projections, Whitening & Principal Component Analysis (PCA)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA as SklearnPCA

type FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class PCAResult:
    """Structured output returned by all three equivalent PCA solvers."""

    reconstructed: FloatArray
    mean: FloatArray
    principal_values: FloatArray
    principal_components: FloatArray
    explained_variance_ratio: FloatArray
    codes: FloatArray


def mean_naive(X: ArrayLike) -> FloatArray:
    """Compute sample mean vector via explicit Python loops (pedagogical baseline)."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D array (N, D), got shape {X_arr.shape}")
    n_samples, n_features = X_arr.shape
    mu = np.zeros(n_features, dtype=np.float64)
    for j in range(n_features):
        total = 0.0
        for i in range(n_samples):
            total += float(X_arr[i, j])
        mu[j] = total / n_samples
    return mu


def mean_vec(X: ArrayLike) -> FloatArray:
    """Compute sample mean vector using vectorized NumPy reduction."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D array (N, D), got shape {X_arr.shape}")
    return np.mean(X_arr, axis=0)


def cov_naive(X: ArrayLike) -> FloatArray:
    """Compute biased (1/N) sample covariance via explicit loops over samples."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D array (N, D), got shape {X_arr.shape}")
    n_samples, n_features = X_arr.shape
    mu = mean_naive(X_arr)
    S = np.zeros((n_features, n_features), dtype=np.float64)
    for i in range(n_samples):
        diff = X_arr[i] - mu
        S += np.outer(diff, diff)
    return S / n_samples


def cov_vec(X: ArrayLike) -> FloatArray:
    """Compute biased (1/N) sample covariance ``S = (1/N) X_bar^T X_bar`` cleanly."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D array (N, D), got shape {X_arr.shape}")
    n_samples = X_arr.shape[0]
    centered = X_arr - np.mean(X_arr, axis=0)
    return (centered.T @ centered) / n_samples


def affine_mean(mean: ArrayLike, A: ArrayLike, b: ArrayLike) -> FloatArray:
    """Transform sample mean under ``x' = A x + b``."""
    return np.asarray(A, dtype=np.float64) @ np.asarray(mean, dtype=np.float64) + np.asarray(
        b, dtype=np.float64
    )


def affine_covariance(S: ArrayLike, A: ArrayLike, b: ArrayLike) -> FloatArray:
    """Transform sample covariance under ``x' = A x + b`` (independent of shift ``b``)."""
    del b  # Translation shifts the cloud without changing its spread.
    A_arr = np.asarray(A, dtype=np.float64)
    S_arr = np.asarray(S, dtype=np.float64)
    return A_arr @ S_arr @ A_arr.T


def zca_whiten(X: ArrayLike, *, eps: float = 1e-5) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Apply ZCA (Zero-phase Component Analysis) whitening to decorrelate features.

    Returns ``(X_whitened, mean, W_zca)`` where ``cov(X_whitened) ~= I``.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    mu = mean_vec(X_arr)
    centered = X_arr - mu
    S = (centered.T @ centered) / X_arr.shape[0]
    eigvals, eigvecs = eig_sorted(S)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 0.0) + eps)
    W_zca = (eigvecs * inv_sqrt[np.newaxis, :]) @ eigvecs.T
    return centered @ W_zca.T, mu, W_zca


def mahalanobis_distance(
    X: ArrayLike,
    mean: ArrayLike,
    cov: ArrayLike,
    *,
    reg: float = 1e-8,
) -> FloatArray:
    """Compute multivariate Mahalanobis distance for every row of ``X``."""
    X_arr = np.asarray(X, dtype=np.float64)
    mu = np.asarray(mean, dtype=np.float64)
    S = np.asarray(cov, dtype=np.float64)
    diff = X_arr - mu
    S_reg = S + reg * np.eye(S.shape[0], dtype=np.float64)
    solved = np.linalg.solve(S_reg, diff.T).T
    sq_dist = np.sum(diff * solved, axis=1)
    return np.sqrt(np.maximum(sq_dist, 0.0))


def euclidean_distance(x0: ArrayLike, x1: ArrayLike) -> float:
    """Compute Euclidean distance ``||x0 - x1||_2`` between two 1D vectors."""
    diff = np.asarray(x0, dtype=np.float64).ravel() - np.asarray(x1, dtype=np.float64).ravel()
    return float(np.sqrt(diff @ diff))


def pairwise_distances(X: ArrayLike, Y: ArrayLike | None = None) -> FloatArray:
    """Compute pairwise Euclidean distances via ``||x||^2 + ||y||^2 - 2 x^T y``."""
    X_arr = np.asarray(X, dtype=np.float64)
    Y_arr = X_arr if Y is None else np.asarray(Y, dtype=np.float64)
    x_sq = np.sum(X_arr**2, axis=1, keepdims=True)
    y_sq = np.sum(Y_arr**2, axis=1, keepdims=True).T
    sq_dists = x_sq + y_sq - 2.0 * (X_arr @ Y_arr.T)
    return np.sqrt(np.maximum(sq_dists, 0.0))


def vector_angle(x0: ArrayLike, x1: ArrayLike, *, degrees: bool = False) -> float:
    """Compute the angle between two non-zero vectors using Kahan's stable ``2 * atan2`` formula.

    Uses ``2 * atan2(|| ||v|| u - ||u|| v ||, || ||v|| u + ||u|| v ||)``, eliminating both
    the ``arccos(>1.0) -> NaN`` hazard and the ``sqrt(eps)`` precision loss of ``arccos``
    for small angles across all floating-point/SIMD architectures.
    """
    u = np.asarray(x0, dtype=np.float64).ravel()
    v = np.asarray(x1, dtype=np.float64).ravel()
    norm_u = float(np.linalg.norm(u))
    norm_v = float(np.linalg.norm(v))
    if norm_u <= 1e-24 or norm_v <= 1e-24:
        raise ValueError("Angle is undefined for zero-norm vectors")
    u_scaled = norm_v * u
    v_scaled = norm_u * v
    theta = float(
        2.0
        * np.arctan2(
            np.linalg.norm(u_scaled - v_scaled),
            np.linalg.norm(u_scaled + v_scaled),
        )
    )
    return float(np.degrees(theta)) if degrees else theta


def cosine_similarity_matrix(X: ArrayLike, Y: ArrayLike | None = None) -> FloatArray:
    """Compute pairwise cosine similarity between rows of ``X`` and ``Y`` (RAG/retrieval)."""
    X_arr = np.asarray(X, dtype=np.float64)
    Y_arr = X_arr if Y is None else np.asarray(Y, dtype=np.float64)
    X_norm = X_arr / np.maximum(np.linalg.norm(X_arr, axis=1, keepdims=True), 1e-12)
    Y_norm = Y_arr / np.maximum(np.linalg.norm(Y_arr, axis=1, keepdims=True), 1e-12)
    return np.clip(X_norm @ Y_norm.T, -1.0, 1.0)


def projection_matrix_1d(b: ArrayLike) -> FloatArray:
    """Compute orthogonal projection matrix ``P = (b b^T) / ||b||^2`` onto ``span(b)``."""
    b_vec = np.asarray(b, dtype=np.float64).ravel()
    denom = float(b_vec @ b_vec)
    if denom <= 1e-24:
        raise ValueError("Basis vector b must be non-zero")
    return np.outer(b_vec, b_vec) / denom


def project_1d(x: ArrayLike, b: ArrayLike) -> FloatArray:
    """Project vector ``x`` orthogonally onto the 1D line spanned by ``b``."""
    x_vec = np.asarray(x, dtype=np.float64).ravel()
    b_vec = np.asarray(b, dtype=np.float64).ravel()
    denom = float(b_vec @ b_vec)
    if denom <= 1e-24:
        raise ValueError("Basis vector b must be non-zero")
    return b_vec * (float(x_vec @ b_vec) / denom)


def projection_matrix(B: ArrayLike) -> FloatArray:
    """Compute orthogonal projection matrix ``P = B (B^T B)^{-1} B^T`` stably via linear solve."""
    B_arr = np.asarray(B, dtype=np.float64)
    if B_arr.ndim != 2:
        raise ValueError(f"Expected 2D basis matrix (D, M), got shape {B_arr.shape}")
    gram = B_arr.T @ B_arr
    return B_arr @ np.linalg.solve(gram, B_arr.T)


def project_subspace(X: ArrayLike, B: ArrayLike) -> FloatArray:
    """Project vector ``(D,)``, column ``(D, 1)``, or row batch ``(N, D)`` onto ``col(B)``."""
    X_arr = np.asarray(X, dtype=np.float64)
    B_arr = np.asarray(B, dtype=np.float64)
    D = B_arr.shape[0]
    gram = B_arr.T @ B_arr

    if X_arr.ndim == 1:
        if X_arr.shape[0] != D:
            raise ValueError(f"Vector length {X_arr.shape[0]} != basis dim {D}")
        coords = np.linalg.solve(gram, B_arr.T @ X_arr)
        return B_arr @ coords
    if X_arr.ndim == 2 and X_arr.shape == (D, 1):
        coords = np.linalg.solve(gram, B_arr.T @ X_arr)
        return B_arr @ coords
    if X_arr.ndim == 2 and X_arr.shape[1] == D:
        coords = np.linalg.solve(gram, B_arr.T @ X_arr.T)
        return (B_arr @ coords).T
    raise ValueError(f"Incompatible shapes X={X_arr.shape} and B={B_arr.shape}")


def ordinary_least_squares(X: ArrayLike, y: ArrayLike) -> FloatArray:
    """Compute OLS weights ``w_hat`` minimizing ``||X w - y||_2``."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    weights, *_ = np.linalg.lstsq(X_arr, y_arr, rcond=None)
    return weights


def canonicalize_eigenvectors(V: ArrayLike) -> FloatArray:
    """Fix eigenvector sign ambiguity: largest-magnitude entry in every column is positive."""
    V_arr = np.array(V, dtype=np.float64, copy=True)
    if V_arr.ndim != 2 or V_arr.shape[1] == 0:
        return V_arr
    max_rows = np.argmax(np.abs(V_arr), axis=0)
    cols = np.arange(V_arr.shape[1])
    signs = np.sign(V_arr[max_rows, cols])
    signs[signs == 0.0] = 1.0
    return V_arr * signs[np.newaxis, :]


def eig_sorted(S: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Symmetric real eigendecomposition sorted in descending eigenvalue order."""
    S_arr = np.asarray(S, dtype=np.float64)
    sym = 0.5 * (S_arr + S_arr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = canonicalize_eigenvectors(eigvecs[:, order])
    return eigvals, eigvecs


def _validate_pca_inputs(X: ArrayLike, num_components: int) -> tuple[FloatArray, int, int]:
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D data matrix (N, D), got shape {X_arr.shape}")
    n_samples, n_features = X_arr.shape
    if not (1 <= num_components <= n_features):
        raise ValueError(
            f"num_components must satisfy 1 <= k <= D ({n_features}), got {num_components}"
        )
    return X_arr, n_samples, n_features


def _finalize_pca(
    centered: FloatArray,
    mu: FloatArray,
    principal_values: FloatArray,
    principal_components: FloatArray,
    total_variance: float,
) -> PCAResult:
    codes = centered @ principal_components
    reconstructed = codes @ principal_components.T + mu
    ratio = (
        principal_values / total_variance
        if total_variance > 1e-24
        else np.zeros_like(principal_values)
    )
    return PCAResult(
        reconstructed=reconstructed,
        mean=mu,
        principal_values=principal_values,
        principal_components=principal_components,
        explained_variance_ratio=ratio,
        codes=codes,
    )


def pca_primal(X: ArrayLike, num_components: int) -> PCAResult:
    """Standard covariance-matrix PCA solving ``S = (1/N) X_bar^T X_bar`` in ``O(D^3)``."""
    X_arr, n_samples, _ = _validate_pca_inputs(X, num_components)
    mu = mean_vec(X_arr)
    centered = X_arr - mu
    S = (centered.T @ centered) / n_samples
    eigvals, eigvecs = eig_sorted(S)
    total_var = float(np.sum(eigvals))
    return _finalize_pca(
        centered=centered,
        mu=mu,
        principal_values=eigvals[:num_components],
        principal_components=eigvecs[:, :num_components],
        total_variance=total_var,
    )


def pca_high_dim(X: ArrayLike, num_components: int) -> PCAResult:
    """Dual Gram-matrix PCA solving ``M = (1/N) X_bar X_bar^T`` in ``O(N^3)`` for ``D >> N``.

    Properly maps each Gram eigenvector ``c_i`` (shape ``N``) back to unit-norm feature
    space via ``u_i = (X_bar^T c_i) / ||X_bar^T c_i||_2`` (shape ``D``).
    """
    X_arr, n_samples, n_features = _validate_pca_inputs(X, num_components)
    if num_components > n_samples:
        raise ValueError(
            f"Dual PCA supports at most N={n_samples} components, requested {num_components}"
        )

    mu = mean_vec(X_arr)
    centered = X_arr - mu
    M = (centered @ centered.T) / n_samples
    eigvals, gram_vecs = eig_sorted(M)
    total_var = float(np.sum(eigvals))

    p_vals = eigvals[:num_components]
    raw_pcs = centered.T @ gram_vecs[:, :num_components]
    norms = np.linalg.norm(raw_pcs, axis=0)

    pcs = np.zeros((n_features, num_components), dtype=np.float64)
    for k in range(num_components):
        if norms[k] > 1e-12:
            pcs[:, k] = raw_pcs[:, k] / norms[k]
    pcs = canonicalize_eigenvectors(pcs)

    return _finalize_pca(
        centered=centered,
        mu=mu,
        principal_values=p_vals,
        principal_components=pcs,
        total_variance=total_var,
    )


def pca_svd(X: ArrayLike, num_components: int) -> PCAResult:
    """Industry-standard thin SVD PCA: ``X_bar = U Sigma V^T``, ``lambda_i = sigma_i^2 / N``."""
    X_arr, n_samples, n_features = _validate_pca_inputs(X, num_components)
    mu = mean_vec(X_arr)
    centered = X_arr - mu
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    eigvals_full = (singular_values**2) / n_samples
    total_var = float(np.sum(eigvals_full))

    rank = singular_values.size
    k_eff = min(num_components, rank)
    p_vals = np.zeros(num_components, dtype=np.float64)
    pcs = np.zeros((n_features, num_components), dtype=np.float64)
    p_vals[:k_eff] = eigvals_full[:k_eff]
    pcs[:, :k_eff] = canonicalize_eigenvectors(vt[:k_eff].T)

    return _finalize_pca(
        centered=centered,
        mu=mu,
        principal_values=p_vals,
        principal_components=pcs,
        total_variance=total_var,
    )


def pca_randomized(
    X: ArrayLike,
    num_components: int,
    *,
    seed: int = 42,
) -> PCAResult:
    """Production Halko-Martinsson-Tropp Randomized SVD PCA via ``scikit-learn 1.9``."""
    X_arr, n_samples, _ = _validate_pca_inputs(X, num_components)
    model = SklearnPCA(
        n_components=num_components,
        svd_solver="randomized",
        random_state=seed,
    )
    model.fit(X_arr)
    mu = np.asarray(model.mean_, dtype=np.float64)
    centered = X_arr - mu
    pcs = canonicalize_eigenvectors(np.asarray(model.components_, dtype=np.float64).T)
    # Match biased (1/N) eigenvalue convention used across primal/dual/SVD solvers
    p_vals = np.asarray(model.singular_values_, dtype=np.float64) ** 2 / float(n_samples)
    total_var = float(np.sum(centered**2) / float(n_samples))
    return _finalize_pca(
        centered=centered,
        mu=mu,
        principal_values=p_vals,
        principal_components=pcs,
        total_variance=total_var,
    )


def ledoit_wolf_mahalanobis(
    X_train: ArrayLike,
    X_eval: ArrayLike,
) -> tuple[FloatArray, float]:
    """Compute shrinkage-regularized Mahalanobis distance via ``sklearn.covariance.LedoitWolf``.

    Returns ``(distances, shrinkage_alpha)`` — stays invertible and well-conditioned even
    when the number of sensor features ``D`` approaches or exceeds sample count ``N``.
    """
    X_tr = np.asarray(X_train, dtype=np.float64)
    X_ev = np.asarray(X_eval, dtype=np.float64)
    lw = LedoitWolf().fit(X_tr)
    dists = np.sqrt(np.maximum(np.asarray(lw.mahalanobis(X_ev), dtype=np.float64), 0.0))
    return dists, float(lw.shrinkage_)
