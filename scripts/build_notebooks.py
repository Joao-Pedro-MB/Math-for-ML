"""Deterministically build and pre-execute all 10 Math-for-ML curriculum notebooks."""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Allow running from repository root via `uv run python scripts/build_notebooks.py`
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from _nb_calculus import nb_05_gradient_descent, nb_06_backpropagation  # noqa: E402
from _nb_helpers import execute_and_save_notebook  # noqa: E402
from _nb_linear_algebra import (  # noqa: E402
    nb_01_gaussian_elimination,
    nb_02_gram_schmidt_and_qr,
    nb_03_change_of_basis,
    nb_04_pagerank,
)
from _nb_pca import (  # noqa: E402
    nb_07_mean_cov_affine,
    nb_08_distances_and_angles,
    nb_09_orthogonal_projections,
    nb_10_pca_and_svd,
)

REPO_ROOT = SCRIPTS_DIR.parent

BUILDERS = [
    nb_01_gaussian_elimination,
    nb_02_gram_schmidt_and_qr,
    nb_03_change_of_basis,
    nb_04_pagerank,
    nb_05_gradient_descent,
    nb_06_backpropagation,
    nb_07_mean_cov_affine,
    nb_08_distances_and_angles,
    nb_09_orthogonal_projections,
    nb_10_pca_and_svd,
]


def main() -> int:
    t_total = time.perf_counter()
    for idx, builder in enumerate(BUILDERS, start=1):
        rel_path, nb = builder()
        out_path = REPO_ROOT / rel_path
        t0 = time.perf_counter()
        execute_and_save_notebook(nb, out_path)
        elapsed = time.perf_counter() - t0
        print(f"[{idx:02d}/{len(BUILDERS)}] Executed & saved {rel_path} ({elapsed:.2f}s)")

    print(
        f"\nAll {len(BUILDERS)} notebooks executed cleanly in {time.perf_counter() - t_total:.2f}s!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
