"""Tests for Pillar II (Multivariate Calculus, Optimizers & Backpropagation)."""

from __future__ import annotations

import numpy as np
import pytest

from math_for_ml import calculus, datasets


def test_gaussian_pdf_gradients_match_finite_differences() -> None:
    x = np.linspace(150.0, 195.0, 25)
    mu, sigma = 171.5, 6.8
    df_dmu, df_dsigma = calculus.gaussian_pdf_gradients(x, mu, sigma)

    eps = 1e-6
    num_dmu = (
        calculus.gaussian_pdf(x, mu + eps, sigma) - calculus.gaussian_pdf(x, mu - eps, sigma)
    ) / (2.0 * eps)
    num_dsig = (
        calculus.gaussian_pdf(x, mu, sigma + eps) - calculus.gaussian_pdf(x, mu, sigma - eps)
    ) / (2.0 * eps)

    np.testing.assert_allclose(df_dmu, num_dmu, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(df_dsigma, num_dsig, rtol=1e-6, atol=1e-8)


def test_optimizers_fit_population_heights() -> None:
    x, y = datasets.load_population_heights()

    def obj(p: np.ndarray) -> tuple[float, np.ndarray]:
        return calculus.chi_squared_objective(x, y, p)

    bounds = [(140.0, 210.0), (1.0, 25.0)]

    tr_sgd = calculus.minimize_objective(
        obj, [156.0, 5.0], optimizer="sgd", lr=800.0, steps=80, bounds=bounds
    )
    tr_mom = calculus.minimize_objective(
        obj, [156.0, 5.0], optimizer="momentum", lr=300.0, steps=80, momentum=0.8, bounds=bounds
    )
    tr_adam = calculus.minimize_objective(
        obj, [156.0, 5.0], optimizer="adam", lr=0.6, steps=80, bounds=bounds
    )

    for trace in (tr_sgd, tr_mom, tr_adam):
        assert trace.losses[-1] < trace.losses[0] * 0.25
        assert 169.0 < trace.path[-1, 0] < 176.0
        assert 5.5 < trace.path[-1, 1] < 9.0


@pytest.mark.parametrize(
    ("activation", "output_activation"),
    [
        ("sigmoid", "sigmoid"),
        ("tanh", "sigmoid"),
        ("tanh", "linear"),
        ("relu", "linear"),
    ],
)
def test_mlp_backprop_matches_numerical_gradient_check(
    activation: str,
    output_activation: str,
) -> None:
    rng = np.random.default_rng(19)
    X = rng.uniform(0.1, 0.9, size=(2, 12))
    Y = rng.uniform(0.1, 0.9, size=(2, 12))
    net = calculus.init_mlp(
        [2, 5, 4, 2],
        activation=activation,  # type: ignore[arg-type]
        output_activation=output_activation,  # type: ignore[arg-type]
        seed=11,
    )
    max_rel_err = calculus.numerical_gradient_check(net, X, Y, eps=1e-5)
    assert max_rel_err < 1e-6


def test_train_mlp_reduces_parametric_curve_loss() -> None:
    t, Y = datasets.load_parametric_curve(n_points=100, noise=0.005, seed=7)
    net = calculus.init_mlp([1, 10, 10, 2], activation="tanh", output_activation="sigmoid", seed=3)
    trained, losses = calculus.train_mlp(net, t, Y, epochs=350, lr=0.04, optimizer="adam")
    assert losses[-1] < losses[0] * 0.12
    preds = calculus.mlp_forward(trained, t).output
    assert preds.shape == Y.shape


def test_jax_autodiff_matches_analytical_calculus_to_machine_precision() -> None:
    # 1. Gaussian chi^2 gradient parity vs jax.value_and_grad
    xh, yh = datasets.load_population_heights()
    params = np.array([166.0, 6.2])
    loss_np, grad_np = calculus.chi_squared_objective(xh, yh, params)
    loss_jax, grad_jax = calculus.jax_chi_squared_loss_and_grad(xh, yh, params)
    np.testing.assert_allclose(loss_np, loss_jax, atol=1e-14)
    np.testing.assert_allclose(grad_np, grad_jax, atol=1e-14)

    # 2. MLP backprop parity vs jax.value_and_grad across activations
    t, Y = datasets.load_parametric_curve(n_points=32, noise=0.01, seed=11)
    for act in ("sigmoid", "tanh", "relu"):
        net = calculus.init_mlp(
            [1, 6, 7, 2],
            activation=act,  # type: ignore[arg-type]
            output_activation="sigmoid",
            seed=5,
        )
        l_ana, dW_ana, db_ana = calculus.mlp_mse_loss_and_grads(net, t[:, 4:], Y[:, 4:])
        l_jax, dW_jax, db_jax = calculus.jax_mlp_loss_and_grads(net, t[:, 4:], Y[:, 4:])
        np.testing.assert_allclose(l_ana, l_jax, atol=1e-14)
        for ga, gj in zip(dW_ana, dW_jax, strict=True):
            np.testing.assert_allclose(ga, gj, atol=1e-13)
        for ba, bj in zip(db_ana, db_jax, strict=True):
            np.testing.assert_allclose(ba, bj, atol=1e-13)

    # 3. @jax.jit XLA training matches NumPy Adam loss reduction
    net = calculus.init_mlp([1, 10, 10, 2], activation="tanh", output_activation="sigmoid", seed=3)
    trained_jax, losses_jax = calculus.train_mlp_jax(net, t, Y, epochs=250, lr=0.04)
    assert losses_jax[-1] < losses_jax[0] * 0.15
    assert calculus.mlp_forward(trained_jax, t).output.shape == Y.shape
