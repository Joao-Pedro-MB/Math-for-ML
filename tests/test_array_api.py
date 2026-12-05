"""Tests proving Python Array API backend-agnostic dispatch across NumPy 2.5 & JAX 0.12."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from math_for_ml import array_api


def test_array_api_cosine_projection_and_pca_parity_numpy_vs_jax() -> None:
    rng = np.random.default_rng(17)
    X_np = rng.normal(size=(24, 6))
    Y_np = rng.normal(size=(8, 6))
    B_np = rng.normal(size=(6, 3))

    X_jax = jnp.asarray(X_np)
    Y_jax = jnp.asarray(Y_np)
    B_jax = jnp.asarray(B_np)

    # 1. Cosine similarity
    cos_np = array_api.cosine_similarity_xp(X_np, Y_np)
    cos_jax = array_api.cosine_similarity_xp(X_jax, Y_jax)
    assert isinstance(cos_np, np.ndarray)
    assert isinstance(cos_jax, jax.Array)
    np.testing.assert_allclose(cos_np, np.asarray(cos_jax), atol=1e-12)

    # 2. Subspace projection
    proj_np = array_api.project_subspace_xp(X_np, B_np)
    proj_jax = array_api.project_subspace_xp(X_jax, B_jax)
    assert isinstance(proj_jax, jax.Array)
    np.testing.assert_allclose(proj_np, np.asarray(proj_jax), atol=1e-11)

    # 3. Thin-SVD PCA
    rec_np, mu_np, pv_np, _ = array_api.pca_svd_xp(X_np, num_components=3)
    rec_jax, mu_jax, pv_jax, _ = array_api.pca_svd_xp(X_jax, num_components=3)
    assert isinstance(rec_jax, jax.Array)
    np.testing.assert_allclose(rec_np, np.asarray(rec_jax), atol=1e-11)
    np.testing.assert_allclose(mu_np, np.asarray(mu_jax), atol=1e-12)
    np.testing.assert_allclose(pv_np, np.asarray(pv_jax), atol=1e-11)
