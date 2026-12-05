"""2026 Python Array API Standard (array-api-compat) backend-agnostic ML primitives.

Every function in this module dispatches dynamically via ``array_namespace(X)`` so the
exact same implementation runs seamlessly on NumPy 2.5 arrays, JAX 0.12 XLA arrays,
PyTorch tensors, or CuPy GPU arrays without a single backend-specific branch.
"""

from __future__ import annotations

from typing import Any

from array_api_compat import array_namespace


def cosine_similarity_xp(X: Any, Y: Any | None = None) -> Any:
    """Backend-agnostic pairwise cosine similarity for any Array API tensor ``(N, D)``."""
    xp = array_namespace(X) if Y is None else array_namespace(X, Y)
    Y_ref = X if Y is None else Y
    eps = xp.asarray(1e-12, dtype=X.dtype)
    x_norms = xp.linalg.vector_norm(X, axis=1, keepdims=True)
    y_norms = xp.linalg.vector_norm(Y_ref, axis=1, keepdims=True)
    X_unit = X / xp.maximum(x_norms, eps)
    Y_unit = Y_ref / xp.maximum(y_norms, eps)
    sims = X_unit @ xp.linalg.matrix_transpose(Y_unit)
    return xp.clip(sims, -1.0, 1.0)


def project_subspace_xp(X: Any, B: Any) -> Any:
    """Backend-agnostic orthogonal projection of row batch ``X (N, D)`` onto ``col(B (D, M))``."""
    xp = array_namespace(X, B)
    B_t = xp.linalg.matrix_transpose(B)
    gram = B_t @ B
    # Solve (B^T B) C = B^T X^T -> C has shape (M, N)
    coords = xp.linalg.solve(gram, B_t @ xp.linalg.matrix_transpose(X))
    return xp.linalg.matrix_transpose(B @ coords)


def pca_svd_xp(X: Any, num_components: int) -> tuple[Any, Any, Any, Any]:
    """Backend-agnostic thin-SVD PCA via the Python Array API standard.

    Returns ``(reconstructed, mean, principal_values, principal_components)`` as arrays
    belonging to the caller's native namespace (NumPy, JAX, PyTorch, etc.).
    """
    xp = array_namespace(X)
    n_samples = X.shape[0]
    mean = xp.mean(X, axis=0)
    centered = X - mean
    _, singular_values, vh = xp.linalg.svd(centered, full_matrices=False)
    eigvals = (singular_values**2) / float(n_samples)
    p_vals = eigvals[:num_components]
    pcs = xp.linalg.matrix_transpose(vh[:num_components, :])
    codes = centered @ pcs
    reconstructed = codes @ xp.linalg.matrix_transpose(pcs) + mean
    return reconstructed, mean, p_vals, pcs
