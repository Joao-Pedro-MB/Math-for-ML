"""Verification tests ensuring all 10 notebooks exist, render cleanly, and have zero errors."""

from __future__ import annotations

from pathlib import Path

import nbformat
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_NOTEBOOKS = [
    "notebooks/01_linear_algebra/01_gaussian_elimination_and_conditioning.ipynb",
    "notebooks/01_linear_algebra/02_gram_schmidt_and_qr.ipynb",
    "notebooks/01_linear_algebra/03_change_of_basis_and_transformations.ipynb",
    "notebooks/01_linear_algebra/04_pagerank_and_markov_chains.ipynb",
    "notebooks/02_multivariate_calculus/01_gradient_descent_and_curve_fitting.ipynb",
    "notebooks/02_multivariate_calculus/02_backpropagation_from_scratch.ipynb",
    "notebooks/03_dimensionality_reduction_and_pca/01_mean_covariance_and_affine_transforms.ipynb",
    "notebooks/03_dimensionality_reduction_and_pca/02_distances_angles_and_similarity.ipynb",
    "notebooks/03_dimensionality_reduction_and_pca/03_orthogonal_projections_and_least_squares.ipynb",
    "notebooks/03_dimensionality_reduction_and_pca/04_pca_and_high_dimensional_svd.ipynb",
]


@pytest.mark.parametrize("rel_path", EXPECTED_NOTEBOOKS)
def test_notebook_is_executed_error_free_and_contains_visuals(rel_path: str) -> None:
    nb_path = REPO_ROOT / rel_path
    assert nb_path.exists(), f"Missing notebook: {rel_path}"

    nb = nbformat.read(nb_path, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    md_cells = [c for c in nb.cells if c.cell_type == "markdown"]

    assert len(code_cells) >= 3, f"Too few code cells in {rel_path}"
    assert len(md_cells) >= 4, f"Too few markdown cells in {rel_path}"

    full_md = "\n".join(c.source for c in md_cells)
    assert "Layer 1" in full_md and "Layer 2" in full_md and "Layer 3" in full_md
    assert "colab.research.google.com" in full_md

    has_image_output = False
    for cell in code_cells:
        assert cell.execution_count is not None, f"Un-executed cell in {rel_path}"
        for output in cell.get("outputs", []):
            assert output.get("output_type") != "error", f"Error output in {rel_path}: {output}"
            data = output.get("data", {})
            if "image/png" in data or "image/svg+xml" in data:
                has_image_output = True

    assert has_image_output, f"Expected at least one embedded figure in {rel_path}"
