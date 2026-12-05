"""Pillar II — Multivariate Calculus: Jacobians, optimizers, and MLP backpropagation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import einops
import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray

type FloatArray = NDArray[np.float64]
type ActivationName = Literal["sigmoid", "tanh", "relu"]
type OutputActivationName = Literal["sigmoid", "linear"]


@dataclass(frozen=True)
class OptimizationTrace:
    """Trajectory recorded during iterative first-order optimization."""

    path: FloatArray
    losses: FloatArray
    grad_norms: FloatArray


@dataclass(frozen=True)
class MLPNetwork:
    """Immutable container for a fully connected neural network's parameters."""

    weights: tuple[FloatArray, ...]
    biases: tuple[FloatArray, ...]
    activation: ActivationName = "sigmoid"
    output_activation: OutputActivationName = "sigmoid"


@dataclass(frozen=True)
class ForwardCache:
    """Cached pre-activations ``z^(l)`` and activations ``a^(l)`` for backpropagation."""

    inputs: FloatArray
    pre_activations: tuple[FloatArray, ...]
    activations: tuple[FloatArray, ...]
    output: FloatArray


def gaussian_pdf(x: ArrayLike, mu: float, sigma: float) -> FloatArray:
    """Evaluate 1D Gaussian density ``f(x; mu, sigma)``."""
    if sigma <= 0.0:
        raise ValueError(f"sigma must be strictly positive, got {sigma}")
    x_arr = np.asarray(x, dtype=np.float64)
    coeff = 1.0 / (np.sqrt(2.0 * np.pi) * sigma)
    return coeff * np.exp(-0.5 * ((x_arr - mu) / sigma) ** 2)


def gaussian_pdf_gradients(x: ArrayLike, mu: float, sigma: float) -> tuple[FloatArray, FloatArray]:
    """Return analytical partial derivatives ``(df/dmu, df/dsigma)`` of the Gaussian PDF."""
    x_arr = np.asarray(x, dtype=np.float64)
    f_val = gaussian_pdf(x_arr, mu, sigma)
    df_dmu = f_val * (x_arr - mu) / (sigma**2)
    df_dsigma = f_val * (((x_arr - mu) ** 2) / (sigma**3) - 1.0 / sigma)
    return df_dmu, df_dsigma


def chi_squared_objective(
    x: ArrayLike,
    y: ArrayLike,
    params: ArrayLike,
) -> tuple[float, FloatArray]:
    """Compute ``chi^2(mu, sigma) = sum((y - f(x; mu, sigma))^2)`` and its gradient."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(params, dtype=np.float64).ravel()
    mu, sigma = float(p_arr[0]), float(p_arr[1])
    pred = gaussian_pdf(x_arr, mu, sigma)
    residual = pred - y_arr
    loss = float(residual @ residual)
    df_dmu, df_dsigma = gaussian_pdf_gradients(x_arr, mu, sigma)
    grad = np.array(
        [
            float(2.0 * (residual @ df_dmu)),
            float(2.0 * (residual @ df_dsigma)),
        ],
        dtype=np.float64,
    )
    return loss, grad


def minimize_objective(
    loss_and_grad_fn: Callable[[FloatArray], tuple[float, FloatArray]],
    theta0: ArrayLike,
    *,
    optimizer: Literal["sgd", "momentum", "adam"] = "sgd",
    lr: float = 0.01,
    steps: int = 100,
    momentum: float = 0.9,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
) -> OptimizationTrace:
    """Minimize a smooth scalar objective using Steepest Descent, Momentum, or Adam."""
    theta = np.array(theta0, dtype=np.float64, copy=True).ravel()
    dim = theta.size

    path = np.zeros((steps + 1, dim), dtype=np.float64)
    losses = np.zeros(steps + 1, dtype=np.float64)
    grad_norms = np.zeros(steps + 1, dtype=np.float64)

    velocity = np.zeros(dim, dtype=np.float64)
    m_adam = np.zeros(dim, dtype=np.float64)
    v_adam = np.zeros(dim, dtype=np.float64)

    loss, grad = loss_and_grad_fn(theta)
    path[0] = theta
    losses[0] = loss
    grad_norms[0] = float(np.linalg.norm(grad))

    for t in range(1, steps + 1):
        if optimizer == "sgd":
            step_vec = lr * grad
        elif optimizer == "momentum":
            velocity = momentum * velocity + grad
            step_vec = lr * velocity
        elif optimizer == "adam":
            m_adam = beta1 * m_adam + (1.0 - beta1) * grad
            v_adam = beta2 * v_adam + (1.0 - beta2) * (grad**2)
            m_hat = m_adam / (1.0 - beta1**t)
            v_hat = v_adam / (1.0 - beta2**t)
            step_vec = lr * m_hat / (np.sqrt(v_hat) + eps)
        else:
            raise ValueError(f"Unknown optimizer {optimizer!r}")

        theta = theta - step_vec
        if bounds is not None:
            for i, (lo, hi) in enumerate(bounds):
                if lo is not None:
                    theta[i] = max(theta[i], lo)
                if hi is not None:
                    theta[i] = min(theta[i], hi)

        loss, grad = loss_and_grad_fn(theta)
        path[t] = theta
        losses[t] = loss
        grad_norms[t] = float(np.linalg.norm(grad))

    return OptimizationTrace(path=path, losses=losses, grad_norms=grad_norms)


def _activate(z: FloatArray, name: str) -> FloatArray:
    if name == "sigmoid":
        clipped = np.clip(z, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-clipped))
    if name == "tanh":
        return np.tanh(z)
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "linear":
        return z.copy()
    raise ValueError(f"Unsupported activation {name!r}")


def _activate_deriv(z: FloatArray, a: FloatArray, name: str) -> FloatArray:
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a**2
    if name == "relu":
        return (z > 0.0).astype(np.float64)
    if name == "linear":
        return np.ones_like(z, dtype=np.float64)
    raise ValueError(f"Unsupported activation {name!r}")


def init_mlp(
    layer_sizes: Sequence[int],
    *,
    activation: ActivationName = "sigmoid",
    output_activation: OutputActivationName = "sigmoid",
    seed: int = 42,
) -> MLPNetwork:
    """Initialize a multi-layer perceptron with Xavier/He variance scaling."""
    if len(layer_sizes) < 2:
        raise ValueError("layer_sizes must contain at least input and output dimensions")

    rng = np.random.default_rng(seed)
    weights: list[FloatArray] = []
    biases: list[FloatArray] = []

    for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:], strict=True):
        if activation == "relu":
            scale = np.sqrt(2.0 / fan_in)
        else:
            scale = np.sqrt(2.0 / (fan_in + fan_out))
        weights.append(rng.normal(0.0, scale, size=(fan_out, fan_in)))
        biases.append(np.zeros((fan_out, 1), dtype=np.float64))

    return MLPNetwork(
        weights=tuple(weights),
        biases=tuple(biases),
        activation=activation,
        output_activation=output_activation,
    )


def mlp_forward(net: MLPNetwork, X: ArrayLike) -> ForwardCache:
    """Run forward propagation for column-batched input ``X`` of shape ``(D_in, N)``."""
    a = np.asarray(X, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"Expected 2D input X of shape (D_in, N), got {a.shape}")

    pre_acts: list[FloatArray] = []
    acts: list[FloatArray] = [a]
    n_layers = len(net.weights)

    for idx, (W, b) in enumerate(zip(net.weights, net.biases, strict=True)):
        z = W @ a + b
        act_name = net.output_activation if idx == n_layers - 1 else net.activation
        a = _activate(z, act_name)
        pre_acts.append(z)
        acts.append(a)

    return ForwardCache(
        inputs=acts[0],
        pre_activations=tuple(pre_acts),
        activations=tuple(acts),
        output=acts[-1],
    )


def mlp_mse_loss_and_grads(
    net: MLPNetwork,
    X: ArrayLike,
    Y: ArrayLike,
) -> tuple[float, list[FloatArray], list[FloatArray]]:
    """Compute MSE cost ``||a^(L) - Y||_F^2 / N`` and exact analytical Jacobians via backprop.

    Inputs ``X`` have shape ``(D_in, N)`` and targets ``Y`` have shape ``(D_out, N)``.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    Y_arr = np.asarray(Y, dtype=np.float64)
    cache = mlp_forward(net, X_arr)
    n_samples = X_arr.shape[1]

    diff = cache.output - Y_arr
    loss = float(np.sum(diff**2) / n_samples)

    n_layers = len(net.weights)
    dW_list: list[FloatArray] = [np.empty(0, dtype=np.float64)] * n_layers
    db_list: list[FloatArray] = [np.empty(0, dtype=np.float64)] * n_layers

    # dC/da^(L) = (2 / N) * (a^(L) - Y)
    dA = (2.0 / n_samples) * diff

    for idx in range(n_layers - 1, -1, -1):
        act_name = net.output_activation if idx == n_layers - 1 else net.activation
        z_l = cache.pre_activations[idx]
        a_l = cache.activations[idx + 1]
        a_prev = cache.activations[idx]

        delta = dA * _activate_deriv(z_l, a_l, act_name)
        dW_list[idx] = einops.einsum(delta, a_prev, "d_out batch, d_in batch -> d_out d_in")
        db_list[idx] = np.sum(delta, axis=1, keepdims=True)
        if idx > 0:
            dA = net.weights[idx].T @ delta

    return loss, dW_list, db_list


def numerical_gradient_check(
    net: MLPNetwork,
    X: ArrayLike,
    Y: ArrayLike,
    *,
    eps: float = 1e-5,
) -> float:
    """Verify backpropagation Jacobians against centered finite differences.

    Returns the maximum relative discrepancy across every scalar weight and bias.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    Y_arr = np.asarray(Y, dtype=np.float64)
    _, dW_analytic, db_analytic = mlp_mse_loss_and_grads(net, X_arr, Y_arr)
    n_samples = X_arr.shape[1]

    def eval_loss(weights: list[FloatArray], biases: list[FloatArray]) -> float:
        cand = MLPNetwork(
            weights=tuple(weights),
            biases=tuple(biases),
            activation=net.activation,
            output_activation=net.output_activation,
        )
        out = mlp_forward(cand, X_arr).output
        return float(np.sum((out - Y_arr) ** 2) / n_samples)

    max_rel_err = 0.0
    w_copies = [w.copy() for w in net.weights]
    b_copies = [b.copy() for b in net.biases]

    for layer_idx in range(len(net.weights)):
        W = w_copies[layer_idx]
        for idx in np.ndindex(W.shape):
            orig = W[idx]
            W[idx] = orig + eps
            loss_plus = eval_loss(w_copies, b_copies)
            W[idx] = orig - eps
            loss_minus = eval_loss(w_copies, b_copies)
            W[idx] = orig

            g_num = (loss_plus - loss_minus) / (2.0 * eps)
            g_ana = float(dW_analytic[layer_idx][idx])
            rel = abs(g_ana - g_num) / max(1e-8, abs(g_ana) + abs(g_num))
            max_rel_err = max(max_rel_err, rel)

        b = b_copies[layer_idx]
        for idx in np.ndindex(b.shape):
            orig = b[idx]
            b[idx] = orig + eps
            loss_plus = eval_loss(w_copies, b_copies)
            b[idx] = orig - eps
            loss_minus = eval_loss(w_copies, b_copies)
            b[idx] = orig

            g_num = (loss_plus - loss_minus) / (2.0 * eps)
            g_ana = float(db_analytic[layer_idx][idx])
            rel = abs(g_ana - g_num) / max(1e-8, abs(g_ana) + abs(g_num))
            max_rel_err = max(max_rel_err, rel)

    return max_rel_err


def train_mlp(
    net: MLPNetwork,
    X: ArrayLike,
    Y: ArrayLike,
    *,
    epochs: int = 800,
    lr: float = 0.03,
    optimizer: Literal["sgd", "adam"] = "adam",
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[MLPNetwork, FloatArray]:
    """Train an ``MLPNetwork`` on ``(X, Y)`` and return ``(trained_net, loss_history)``."""
    X_arr = np.asarray(X, dtype=np.float64)
    Y_arr = np.asarray(Y, dtype=np.float64)

    weights = [w.copy() for w in net.weights]
    biases = [b.copy() for b in net.biases]
    mW = [np.zeros_like(w) for w in weights]
    vW = [np.zeros_like(w) for w in weights]
    mb = [np.zeros_like(b) for b in biases]
    vb = [np.zeros_like(b) for b in biases]

    losses = np.zeros(epochs, dtype=np.float64)

    for epoch in range(1, epochs + 1):
        curr = MLPNetwork(
            weights=tuple(weights),
            biases=tuple(biases),
            activation=net.activation,
            output_activation=net.output_activation,
        )
        loss, dW, db = mlp_mse_loss_and_grads(curr, X_arr, Y_arr)
        losses[epoch - 1] = loss

        if optimizer == "sgd":
            for i in range(len(weights)):
                weights[i] -= lr * dW[i]
                biases[i] -= lr * db[i]
        elif optimizer == "adam":
            for i in range(len(weights)):
                mW[i] = beta1 * mW[i] + (1.0 - beta1) * dW[i]
                vW[i] = beta2 * vW[i] + (1.0 - beta2) * (dW[i] ** 2)
                mW_hat = mW[i] / (1.0 - beta1**epoch)
                vW_hat = vW[i] / (1.0 - beta2**epoch)
                weights[i] -= lr * mW_hat / (np.sqrt(vW_hat) + eps)

                mb[i] = beta1 * mb[i] + (1.0 - beta1) * db[i]
                vb[i] = beta2 * vb[i] + (1.0 - beta2) * (db[i] ** 2)
                mb_hat = mb[i] / (1.0 - beta1**epoch)
                vb_hat = vb[i] / (1.0 - beta2**epoch)
                biases[i] -= lr * mb_hat / (np.sqrt(vb_hat) + eps)
        else:
            raise ValueError(f"Unknown optimizer {optimizer!r}")

    trained = MLPNetwork(
        weights=tuple(weights),
        biases=tuple(biases),
        activation=net.activation,
        output_activation=net.output_activation,
    )
    return trained, losses


def jax_chi_squared_loss_and_grad(
    x: ArrayLike,
    y: ArrayLike,
    params: ArrayLike,
) -> tuple[float, FloatArray]:
    """Compute Gaussian ``chi^2(mu, sigma)`` and gradient via ``jax.value_and_grad``."""
    x_j = jnp.asarray(x, dtype=jnp.float64)
    y_j = jnp.asarray(y, dtype=jnp.float64)
    p_j = jnp.asarray(params, dtype=jnp.float64)

    def _loss(p: jax.Array) -> jax.Array:
        mu, sigma = p[0], p[1]
        pdf = jnp.exp(-0.5 * ((x_j - mu) / sigma) ** 2) / (jnp.sqrt(2.0 * jnp.pi) * sigma)
        residual = pdf - y_j
        return jnp.sum(residual**2)

    val, grad = jax.value_and_grad(_loss)(p_j)
    return float(val), np.asarray(grad, dtype=np.float64)


def _jax_activate(z: jax.Array, name: str) -> jax.Array:
    if name == "sigmoid":
        return jax.nn.sigmoid(z)
    if name == "tanh":
        return jnp.tanh(z)
    if name == "relu":
        return jax.nn.relu(z)
    if name == "linear":
        return z
    raise ValueError(f"Unsupported activation {name!r}")


def _jax_mlp_loss(
    params: tuple[list[jax.Array], list[jax.Array]],
    X: jax.Array,
    Y: jax.Array,
    activation: str,
    output_activation: str,
) -> jax.Array:
    weights, biases = params
    a = X
    n_layers = len(weights)
    for idx, (W, b) in enumerate(zip(weights, biases, strict=True)):
        z = W @ a + b
        act_name = output_activation if idx == n_layers - 1 else activation
        a = _jax_activate(z, act_name)
    return jnp.sum((a - Y) ** 2) / X.shape[1]


def jax_mlp_loss_and_grads(
    net: MLPNetwork,
    X: ArrayLike,
    Y: ArrayLike,
) -> tuple[float, list[FloatArray], list[FloatArray]]:
    """Compute exact reverse-mode autodiff MLP gradients via ``jax.value_and_grad`` (float64)."""
    params = (
        [jnp.asarray(w, dtype=jnp.float64) for w in net.weights],
        [jnp.asarray(b, dtype=jnp.float64) for b in net.biases],
    )
    X_j = jnp.asarray(X, dtype=jnp.float64)
    Y_j = jnp.asarray(Y, dtype=jnp.float64)

    loss_val, (dW_j, db_j) = jax.value_and_grad(_jax_mlp_loss)(
        params, X_j, Y_j, net.activation, net.output_activation
    )
    return (
        float(loss_val),
        [np.asarray(g, dtype=np.float64) for g in dW_j],
        [np.asarray(g, dtype=np.float64) for g in db_j],
    )


def train_mlp_jax(
    net: MLPNetwork,
    X: ArrayLike,
    Y: ArrayLike,
    *,
    epochs: int = 500,
    lr: float = 0.03,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[MLPNetwork, FloatArray]:
    """Train ``MLPNetwork`` using ``@jax.jit`` + ``jax.lax.scan`` XLA-compiled Adam."""
    weights = [jnp.asarray(w, dtype=jnp.float64) for w in net.weights]
    biases = [jnp.asarray(b, dtype=jnp.float64) for b in net.biases]
    X_j = jnp.asarray(X, dtype=jnp.float64)
    Y_j = jnp.asarray(Y, dtype=jnp.float64)
    act = net.activation
    out_act = net.output_activation

    val_and_grad = jax.value_and_grad(
        lambda p: _jax_mlp_loss(p, X_j, Y_j, act, out_act),
    )

    @jax.jit
    def _run_training(
        init_w: list[jax.Array],
        init_b: list[jax.Array],
    ) -> tuple[tuple[list[jax.Array], list[jax.Array]], jax.Array]:
        init_mw = [jnp.zeros_like(w) for w in init_w]
        init_vw = [jnp.zeros_like(w) for w in init_w]
        init_mb = [jnp.zeros_like(b) for b in init_b]
        init_vb = [jnp.zeros_like(b) for b in init_b]

        def step_fn(carry: tuple, step_idx: jax.Array) -> tuple[tuple, jax.Array]:
            w_cur, b_cur, mw, vw, mb, vb = carry
            loss, (gw, gb) = val_and_grad((w_cur, b_cur))
            t = step_idx + 1.0
            new_mw = [beta1 * m + (1.0 - beta1) * g for m, g in zip(mw, gw, strict=True)]
            new_vw = [beta2 * v + (1.0 - beta2) * (g**2) for v, g in zip(vw, gw, strict=True)]
            new_w = [
                w - lr * (m / (1.0 - beta1**t)) / (jnp.sqrt(v / (1.0 - beta2**t)) + eps)
                for w, m, v in zip(w_cur, new_mw, new_vw, strict=True)
            ]

            new_mb = [beta1 * m + (1.0 - beta1) * g for m, g in zip(mb, gb, strict=True)]
            new_vb = [beta2 * v + (1.0 - beta2) * (g**2) for v, g in zip(vb, gb, strict=True)]
            new_b = [
                b - lr * (m / (1.0 - beta1**t)) / (jnp.sqrt(v / (1.0 - beta2**t)) + eps)
                for b, m, v in zip(b_cur, new_mb, new_vb, strict=True)
            ]
            return (new_w, new_b, new_mw, new_vw, new_mb, new_vb), loss

        init_carry = (init_w, init_b, init_mw, init_vw, init_mb, init_vb)
        final_carry, loss_hist = jax.lax.scan(
            step_fn,
            init_carry,
            jnp.arange(epochs, dtype=jnp.float64),
        )
        return (final_carry[0], final_carry[1]), loss_hist

    (final_w, final_b), losses_j = _run_training(weights, biases)
    trained = MLPNetwork(
        weights=tuple(np.asarray(w, dtype=np.float64) for w in final_w),
        biases=tuple(np.asarray(b, dtype=np.float64) for b in final_b),
        activation=net.activation,
        output_activation=net.output_activation,
    )
    return trained, np.asarray(losses_j, dtype=np.float64)
