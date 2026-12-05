"""Glass-box + 2026 Modern Scientific ML library for learners of all ages."""

from __future__ import annotations

import os

# Configure JAX cleanly on CPU in IEEE-754 float64 before any submodule imports JAX.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

from math_for_ml import array_api, calculus, datasets, linear_algebra, pca, plotting  # noqa: E402

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "array_api",
    "calculus",
    "datasets",
    "linear_algebra",
    "pca",
    "plotting",
]
