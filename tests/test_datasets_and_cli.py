"""Tests for deterministic offline datasets and CLI tour entry point."""

from __future__ import annotations

import numpy as np

from math_for_ml import cli, datasets


def test_offline_datasets_shapes_and_determinism() -> None:
    digits_1, labels_1 = datasets.load_handwritten_digits(n_samples=100, seed=42)
    digits_2, labels_2 = datasets.load_handwritten_digits(n_samples=100, seed=42)
    assert digits_1.shape == (100, 784)
    assert labels_1.shape == (100,)
    assert set(labels_1.tolist()) == set(range(10))
    np.testing.assert_array_equal(digits_1, digits_2)

    faces, factors = datasets.load_synthetic_faces(n_samples=30, image_size=64, seed=42)
    assert faces.shape == (30, 4096)
    assert float(faces.min()) >= 0.0
    assert float(faces.max()) <= 1.0
    assert set(factors.keys()) == {
        "light_x",
        "light_y",
        "head_width",
        "smile",
        "glasses",
        "brow_depth",
    }

    bear = datasets.load_panda_bear_polygons()
    assert "head_white" in bear and bear["head_white"].shape[0] == 2

    L_web = datasets.generate_web_graph(n=25, seed=7)
    assert L_web.shape == (25, 25)
    np.testing.assert_allclose(np.sum(L_web, axis=0), np.ones(25), atol=1e-12)


def test_cli_tour_succeeds(capsys: object) -> None:
    code = cli.main(["tour"])
    assert code == 0
