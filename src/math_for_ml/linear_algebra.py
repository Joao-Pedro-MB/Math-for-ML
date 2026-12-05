"""Pillar I — Linear Algebra: Gaussian elimination, Gram-Schmidt, QR, bases, and PageRank."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

type FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class EchelonResult:
    """Result of Gaussian elimination to row-echelon form."""

    echelon: FloatArray
    rank: int
    is_singular: bool
    pivot_swaps: int
    condition_number: float


@dataclass(frozen=True)
class PageRankResult:
    """Result of PageRank power iteration on a directed link graph."""

    scores: FloatArray
    iterations: int
    converged: bool
    residuals: FloatArray


def row_echelon(
    A: ArrayLike,
    *,
    partial_pivot: bool = True,
    tol: float = 1e-12,
) -> EchelonResult:
    """Reduce a matrix ``A`` to row-echelon form without mutating the caller's array.

    Args:
        A: 2D array of shape ``(M, N)``.
        partial_pivot: When True, selects the largest-magnitude pivot in each column
            for numerical stability. When False, falls back to first nonzero row below
            the pivot (useful for demonstrating why naive elimination loses precision).
        tol: Pivot magnitude threshold below which an entry is treated as zero.

    Returns:
        An ``EchelonResult`` with the reduced matrix, rank, singularity flag, swap count,
        and 2-norm condition number.
    """
    mat = np.array(A, dtype=np.float64, copy=True)
    if mat.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {mat.shape}")

    rows, cols = mat.shape
    cond = float(np.linalg.cond(mat)) if min(rows, cols) > 0 else float("inf")

    pivot_row = 0
    swaps = 0

    for col in range(cols):
        if pivot_row >= rows:
            break

        sub_col = np.abs(mat[pivot_row:, col])
        if partial_pivot:
            rel_idx = int(np.argmax(sub_col))
            if sub_col[rel_idx] <= tol:
                continue
            chosen = pivot_row + rel_idx
        else:
            nonzero = np.flatnonzero(sub_col > tol)
            if nonzero.size == 0:
                continue
            chosen = pivot_row + int(nonzero[0])

        if chosen != pivot_row:
            mat[[pivot_row, chosen]] = mat[[chosen, pivot_row]]
            swaps += 1

        mat[pivot_row] = mat[pivot_row] / mat[pivot_row, col]
        for r in range(pivot_row + 1, rows):
            factor = mat[r, col]
            if abs(factor) > 0.0:
                mat[r] = mat[r] - factor * mat[pivot_row]
        pivot_row += 1

    mat[np.abs(mat) < tol * 0.1] = 0.0
    is_sing = rows != cols or pivot_row < rows
    return EchelonResult(
        echelon=mat,
        rank=pivot_row,
        is_singular=is_sing,
        pivot_swaps=swaps,
        condition_number=cond,
    )


def is_singular(A: ArrayLike, *, tol: float = 1e-12) -> bool:
    """Return True if matrix ``A`` is square and rank-deficient (or non-square)."""
    return row_echelon(A, partial_pivot=True, tol=tol).is_singular


def singular_values(A: ArrayLike) -> FloatArray:
    """Return the descending singular-value spectrum via NumPy 2.x ``np.linalg.svdvals``."""
    return np.asarray(np.linalg.svdvals(np.asarray(A, dtype=np.float64)), dtype=np.float64)


def ridge_regression_fit(
    X: ArrayLike,
    y: ArrayLike,
    *,
    reg_lambda: float = 0.0,
) -> FloatArray:
    """Solve regularized least squares ``(X^T X + lambda I) w = X^T y``.

    When features in ``X`` are collinear, ``X^T X`` becomes nearly singular with a
    massive condition number. Adding ``reg_lambda > 0`` shifts every eigenvalue up by
    ``reg_lambda``, stabilizing weight estimation dramatically.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"Expected 2D design matrix X, got shape {X_arr.shape}")
    if reg_lambda < 0.0:
        raise ValueError("reg_lambda must be non-negative")

    n_features = X_arr.shape[1]
    gram = X_arr.T @ X_arr + reg_lambda * np.eye(n_features, dtype=np.float64)
    rhs = X_arr.T @ y_arr
    return np.linalg.solve(gram, rhs)


def gram_schmidt(
    A: ArrayLike,
    *,
    method: Literal["classical", "modified"] = "modified",
    tol: float = 1e-14,
) -> FloatArray:
    """Orthonormalize the columns of ``A`` via Classical or Modified Gram-Schmidt.

    Columns that are linearly dependent on earlier columns are replaced with zero
    vectors so the returned matrix has the same shape ``(M, N)`` as ``A``.
    """
    orig = np.asarray(A, dtype=np.float64)
    if orig.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {orig.shape}")

    Q = np.array(orig, dtype=np.float64, copy=True)
    _, n_cols = Q.shape

    for i in range(n_cols):
        if method == "classical":
            v_orig = orig[:, i]
            v = v_orig.copy()
            for j in range(i):
                v = v - float(v_orig @ Q[:, j]) * Q[:, j]
        elif method == "modified":
            v = Q[:, i].copy()
            for j in range(i):
                v = v - float(v @ Q[:, j]) * Q[:, j]
        else:
            raise ValueError(f"Unknown method {method!r}; choose 'classical' or 'modified'")

        norm_v = float(np.linalg.norm(v))
        if norm_v > tol:
            Q[:, i] = v / norm_v
        else:
            Q[:, i] = 0.0

    return Q


def subspace_dimension(A: ArrayLike, *, tol: float = 1e-14) -> int:
    """Compute the dimension of the column space spanned by ``A`` via Gram-Schmidt."""
    Q = gram_schmidt(A, method="modified", tol=tol)
    norms = np.linalg.norm(Q, axis=0)
    return int(np.sum(norms > tol))


def qr_factorize(A: ArrayLike, *, tol: float = 1e-14) -> tuple[FloatArray, FloatArray]:
    """Compute thin QR factorization ``A = Q @ R`` using Modified Gram-Schmidt.

    Args:
        A: 2D array of shape ``(M, N)`` with ``M >= N`` and linearly independent columns.
        tol: Rank deficiency tolerance.

    Returns:
        ``(Q, R)`` where ``Q`` has shape ``(M, N)`` with orthonormal columns and ``R`` is
        upper triangular of shape ``(N, N)``.
    """
    mat = np.asarray(A, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {mat.shape}")
    m, n = mat.shape
    if m < n:
        raise ValueError(f"Thin QR requires M >= N, got shape {(m, n)}")

    Q = np.zeros((m, n), dtype=np.float64)
    R = np.zeros((n, n), dtype=np.float64)

    for j in range(n):
        v = mat[:, j].copy()
        for i in range(j):
            r_ij = float(Q[:, i] @ v)
            R[i, j] = r_ij
            v = v - r_ij * Q[:, i]
        r_jj = float(np.linalg.norm(v))
        if r_jj <= tol:
            raise ValueError(f"Column {j} is linearly dependent (norm={r_jj:.2e})")
        R[j, j] = r_jj
        Q[:, j] = v / r_jj

    return Q, R


def qr_least_squares(X: ArrayLike, y: ArrayLike) -> FloatArray:
    """Solve linear least squares ``min ||X w - y||_2`` stably via QR factorization."""
    Q, R = qr_factorize(X)
    y_arr = np.asarray(y, dtype=np.float64)
    return np.linalg.solve(R, Q.T @ y_arr)


def reflection_matrix_2d(basis: ArrayLike) -> FloatArray:
    """Construct the 2D mirror-reflection matrix ``T = E @ diag(1, -1) @ E^T``.

    The first column of ``basis`` defines the mirror axis; Gram-Schmidt builds the
    orthonormal mirror frame ``E`` from ``basis`` even if the supplied basis is skewed.
    """
    basis_arr = np.asarray(basis, dtype=np.float64)
    if basis_arr.shape != (2, 2):
        raise ValueError(f"Expected a 2x2 basis matrix, got shape {basis_arr.shape}")
    E = gram_schmidt(basis_arr, method="modified")
    if subspace_dimension(E) < 2:
        raise ValueError("Basis columns must be linearly independent")
    T_mirror = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
    return E @ T_mirror @ E.T


def householder_reflection(normal: ArrayLike) -> FloatArray:
    """Construct a D-dimensional Householder reflection across the hyperplane normal to ``n``."""
    n = np.asarray(normal, dtype=np.float64).ravel()
    norm_sq = float(n @ n)
    if norm_sq <= 1e-24:
        raise ValueError("Normal vector must be non-zero")
    return np.eye(n.size, dtype=np.float64) - 2.0 * np.outer(n, n) / norm_sq


def change_of_basis_operator(local_op: ArrayLike, basis: ArrayLike) -> FloatArray:
    """Transform an operator ``T_local`` expressed in ``basis`` back to standard coordinates.

    Computes ``T = B @ T_local @ B^{-1}`` cleanly via linear solve rather than explicit inverse.
    """
    T_loc = np.asarray(local_op, dtype=np.float64)
    B = np.asarray(basis, dtype=np.float64)
    if B.ndim != 2 or B.shape[0] != B.shape[1] or T_loc.shape != B.shape:
        raise ValueError(f"Expected matching square matrices, got {T_loc.shape} and {B.shape}")
    return np.linalg.solve(B.T, (B @ T_loc).T).T


def _normalize_personalization(n: int, personalization: ArrayLike | None) -> FloatArray:
    if personalization is None:
        return np.full(n, 1.0 / n, dtype=np.float64)
    vec = np.asarray(personalization, dtype=np.float64).ravel()
    if vec.shape != (n,):
        raise ValueError(f"Personalization vector must have length {n}, got {vec.shape}")
    if np.any(vec < 0.0) or float(np.sum(vec)) <= 0.0:
        raise ValueError("Personalization vector must be non-negative with positive sum")
    return vec / float(np.sum(vec))


def pagerank(
    link_matrix: ArrayLike,
    *,
    damping: float = 0.85,
    personalization: ArrayLike | None = None,
    tol: float = 1e-9,
    max_iter: int = 5000,
    scale: float = 1.0,
) -> PageRankResult:
    """Compute (Personalized) PageRank via memory-efficient power iteration.

    Convention: ``L[i, j]`` is the probability of moving from page ``j`` to page ``i``.
    Dangling pages (columns summing to zero) automatically teleport according to
    ``personalization`` (default uniform ``1/n``), guaranteeing conservation of probability.
    """
    L = np.asarray(link_matrix, dtype=np.float64)
    if L.ndim != 2 or L.shape[0] != L.shape[1]:
        raise ValueError(f"Expected square link matrix, got shape {L.shape}")
    if not (0.0 <= damping <= 1.0):
        raise ValueError(f"damping must lie in [0, 1], got {damping}")

    n = L.shape[0]
    v = _normalize_personalization(n, personalization)
    dangling_mask = np.sum(L, axis=0) <= 1e-15

    r = np.full(n, 1.0 / n, dtype=np.float64)
    residuals: list[float] = []
    converged = False

    for step in range(1, max_iter + 1):
        dangling_mass = float(np.sum(r[dangling_mask])) if np.any(dangling_mask) else 0.0
        r_next = damping * (L @ r + dangling_mass * v) + (1.0 - damping) * v
        r_next = r_next / float(np.sum(r_next))
        diff = float(np.linalg.norm(r_next - r, ord=1))
        residuals.append(diff)
        r = r_next
        if diff <= tol:
            converged = True
            return PageRankResult(
                scores=r * scale,
                iterations=step,
                converged=converged,
                residuals=np.asarray(residuals, dtype=np.float64),
            )

    return PageRankResult(
        scores=r * scale,
        iterations=max_iter,
        converged=converged,
        residuals=np.asarray(residuals, dtype=np.float64),
    )


def pagerank_spectral(
    link_matrix: ArrayLike,
    *,
    damping: float = 0.85,
    personalization: ArrayLike | None = None,
    scale: float = 1.0,
) -> FloatArray:
    """Exact spectral PageRank via principal eigenvector of the Google matrix (for small graphs)."""
    L = np.asarray(link_matrix, dtype=np.float64)
    n = L.shape[0]
    v = _normalize_personalization(n, personalization)

    L_fixed = L.copy()
    dangling = np.sum(L_fixed, axis=0) <= 1e-15
    if np.any(dangling):
        L_fixed[:, dangling] = v[:, np.newaxis]

    M = damping * L_fixed + (1.0 - damping) * np.outer(v, np.ones(n, dtype=np.float64))
    eigvals, eigvecs = np.linalg.eig(M)
    idx = int(np.argmax(np.real(eigvals)))
    principal = np.real(eigvecs[:, idx])
    if np.sum(principal) < 0.0:
        principal = -principal
    principal = np.maximum(principal, 0.0)
    return (principal / float(np.sum(principal))) * scale


def pagerank_sparse(
    graph: Any,
    *,
    damping: float = 0.85,
    personalization: ArrayLike | None = None,
    tol: float = 1e-9,
    max_iter: int = 500,
    scale: float = 1.0,
) -> PageRankResult:
    """Web-scale ``O(nnz)`` (Personalized) PageRank on SciPy 1.18 sparse arrays.

    Handles 10,000+ pages in milliseconds using ``scipy.sparse.csc_array`` matvecs and
    zero dense ``n x n`` allocations.
    """
    if graph.ndim != 2 or graph.shape[0] != graph.shape[1]:
        raise ValueError(f"Expected square sparse graph, got shape {graph.shape}")
    if not (0.0 <= damping <= 1.0):
        raise ValueError(f"damping must lie in [0, 1], got {damping}")

    csc = graph.tocsc()
    n = int(csc.shape[0])
    v = _normalize_personalization(n, personalization)
    col_sums = np.asarray(csc.sum(axis=0), dtype=np.float64).ravel()
    dangling_mask = col_sums <= 1e-15

    r = np.full(n, 1.0 / n, dtype=np.float64)
    residuals: list[float] = []
    converged = False

    for step in range(1, max_iter + 1):
        dangling_mass = float(np.sum(r[dangling_mask])) if np.any(dangling_mask) else 0.0
        r_next = damping * (csc @ r + dangling_mass * v) + (1.0 - damping) * v
        r_next = r_next / float(np.sum(r_next))
        diff = float(np.linalg.norm(r_next - r, ord=1))
        residuals.append(diff)
        r = r_next
        if diff <= tol:
            converged = True
            return PageRankResult(
                scores=r * scale,
                iterations=step,
                converged=converged,
                residuals=np.asarray(residuals, dtype=np.float64),
            )

    return PageRankResult(
        scores=r * scale,
        iterations=max_iter,
        converged=converged,
        residuals=np.asarray(residuals, dtype=np.float64),
    )
