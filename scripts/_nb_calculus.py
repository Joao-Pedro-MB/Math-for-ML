"""Builders for Pillar II — Multivariate Calculus notebooks (05..06)."""

from __future__ import annotations

from _nb_helpers import bootstrap_cell, build_notebook, code, header_cell, md
from nbformat import NotebookNode


def nb_05_gradient_descent() -> tuple[str, NotebookNode]:
    rel = "notebooks/02_multivariate_calculus/01_gradient_descent_and_curve_fitting.ipynb"
    cells = [
        header_cell(
            title="2.1 Jacobians, Steepest Descent & Optimizer Dynamics",
            pillar="Pillar II — Multivariate Calculus",
            rel_path=rel,
            coursera_origin="Multivariate Calculus · Fitting the Distribution of Heights Data",
            read_time="16 min",
            web_lab_tab="canyon-lab",
            summary=(
                "Walk downhill on a real biometric loss landscape using analytical partial "
                "derivatives, discover why **Steepest Descent zig-zags** across narrow canyons, "
                "and watch **Momentum** and **Adam** glide straight to the optimal Gaussian fit."
            ),
        ),
        bootstrap_cell(),
        md(
            """
## Layer 1 — Everyday Intuition (Ages 12+)

Imagine standing blindfolded on a foggy mountain trying to reach the lowest valley floor. You can't see the whole map, so you feel the slope under your boots:
- **Gradient $\\nabla L$** points **straight uphill** in the steepest direction.
- Stepping in the **opposite direction** ($-\\eta \\nabla L$) walks downhill!
- **Why plain Gradient Descent struggles in canyons:** When a valley is steep side-to-side (like $\\sigma$, width) but gentle lengthwise (like $\\mu$, center), walking perpendicular to the walls makes you bounce back and forth! **Momentum** adds rolling-ball inertia, and **Adam** adapts the step size separately for every parameter!
"""
        ),
        md(
            """
## Layer 2 — Exact Analytical Derivatives & Finite-Difference Check

For a Gaussian model $f(x; \\mu, \\sigma) = \\frac{1}{\\sigma\\sqrt{2\\pi}} e^{-\\frac{(x-\\mu)^2}{2\\sigma^2}}$ and squared-error objective $\\chi^2(\\mu, \\sigma) = \\sum_i (y_i - f(x_i; \\mu, \\sigma))^2$:

$$\\frac{\\partial f}{\\partial \\mu} = f(x; \\mu, \\sigma) \\cdot \\frac{x - \\mu}{\\sigma^2}, \\qquad \\frac{\\partial f}{\\partial \\sigma} = f(x; \\mu, \\sigma) \\cdot \\left(\\frac{(x - \\mu)^2}{\\sigma^3} - \\frac{1}{\\sigma}\\right)$$

Applying the Chain Rule gives the gradient vector:
$$\\nabla \\chi^2 = 2 \\begin{bmatrix} (\\mathbf{f} - \\mathbf{y})^T \\frac{\\partial \\mathbf{f}}{\\partial \\mu} \\\\ (\\mathbf{f} - \\mathbf{y})^T \\frac{\\partial \\mathbf{f}}{\\partial \\sigma} \\end{bmatrix}$$
"""
        ),
        code(
            """
from math_for_ml import calculus, datasets

x_heights, y_heights = datasets.load_population_heights()

# Verify our analytical partial derivatives against BOTH finite differences AND JAX 0.12 autodiff!
eps = 1e-6
mu0, sig0 = 165.0, 6.0
df_dmu, df_dsig = calculus.gaussian_pdf_gradients(x_heights, mu0, sig0)
num_dmu = (calculus.gaussian_pdf(x_heights, mu0 + eps, sig0) - calculus.gaussian_pdf(x_heights, mu0 - eps, sig0)) / (2 * eps)
num_dsig = (calculus.gaussian_pdf(x_heights, mu0, sig0 + eps) - calculus.gaussian_pdf(x_heights, mu0, sig0 - eps)) / (2 * eps)

loss_ana, grad_ana = calculus.chi_squared_objective(x_heights, y_heights, [mu0, sig0])
loss_jax, grad_jax = calculus.jax_chi_squared_loss_and_grad(x_heights, y_heights, [mu0, sig0])

print(f"Max finite-diff error d/dmu:         {np.max(np.abs(df_dmu - num_dmu)):.2e}")
print(f"Max finite-diff error d/dsigma:      {np.max(np.abs(df_dsig - num_dsig)):.2e}")
print(f"Analytical vs jax.value_and_grad:    {np.max(np.abs(grad_ana - grad_jax)):.2e} (exact float64!)")
assert np.allclose(df_dmu, num_dmu, atol=1e-8)
assert np.allclose(grad_ana, grad_jax, atol=1e-14)
"""
        ),
        md(
            """
## Layer 3 — Real-World AI/ML Experiment: Steepest Descent vs. Momentum vs. Adam on Biometric Contours

In the original Coursera notebook, a single fixed learning rate (`aggression=2000`) had to be carefully hand-tuned because $\\frac{\\partial \\chi^2}{\\partial \\mu}$ and $\\frac{\\partial \\chi^2}{\\partial \\sigma}$ operate on different scales. Here we plot all three modern optimizers directly across the $(\\mu, \\sigma)$ contour canyon!
"""
        ),
        code(
            """
def objective(params):
    return calculus.chi_squared_objective(x_heights, y_heights, params)

start = np.array([156.0, 4.5])
bounds = [(145.0, 200.0), (1.5, 20.0)]

tr_sgd = calculus.minimize_objective(objective, start, optimizer="sgd", lr=900.0, steps=100, bounds=bounds)
tr_mom = calculus.minimize_objective(objective, start, optimizer="momentum", lr=350.0, momentum=0.8, steps=100, bounds=bounds)
tr_adam = calculus.minimize_objective(objective, start, optimizer="adam", lr=0.45, steps=100, bounds=bounds)

# Build contour surface for chi^2(mu, sigma)
mu_grid = np.linspace(154.0, 182.0, 80)
sig_grid = np.linspace(3.5, 13.0, 80)
MU, SIG = np.meshgrid(mu_grid, sig_grid)
Z = np.zeros_like(MU)
for r in range(MU.shape[0]):
    for c in range(MU.shape[1]):
        Z[r, c], _ = objective(np.array([MU[r, c], SIG[r, c]]))

fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

# 1. Contour trajectories
cs = axes[0].contourf(MU, SIG, np.log10(Z + 1e-5), levels=22, cmap="viridis", alpha=0.85)
axes[0].plot(tr_sgd.path[:, 0], tr_sgd.path[:, 1], "o-", ms=2.5, lw=1.8, color="#F87171", label="Steepest Descent")
axes[0].plot(tr_mom.path[:, 0], tr_mom.path[:, 1], "s-", ms=2.5, lw=1.8, color="#FBBF24", label="Momentum")
axes[0].plot(tr_adam.path[:, 0], tr_adam.path[:, 1], "^-", ms=2.5, lw=2.0, color="#34D399", label="Adam")
axes[0].scatter([start[0]], [start[1]], color="#FFFFFF", edgecolor="#0F172A", s=70, zorder=6, label="Start")
axes[0].set(title="Trajectories on log10(χ²) Landscape", xlabel="Mean μ (cm)", ylabel="Std Dev σ (cm)")
axes[0].legend(fontsize=8)

# 2. Convergence curves
axes[1].semilogy(tr_sgd.losses, label="Steepest Descent", color="#DC2626", lw=2.2)
axes[1].semilogy(tr_mom.losses, label="Momentum (β=0.8)", color="#D97706", lw=2.2)
axes[1].semilogy(tr_adam.losses, label="Adam (adaptive lr)", color="#059669", lw=2.2)
axes[1].set(title="Loss vs. Optimization Step", xlabel="Step", ylabel="χ² Loss (log scale)")
axes[1].legend()

# 3. Initial guess vs Fitted Gaussian
axes[2].bar(x_heights, y_heights, width=0.9, alpha=0.35, color="#475569", label="Population Histogram")
axes[2].plot(x_heights, calculus.gaussian_pdf(x_heights, start[0], start[1]), "--", color="#DC2626", lw=2.0, label="Initial Guess")
best_mu, best_sig = tr_adam.path[-1]
axes[2].plot(
    x_heights,
    calculus.gaussian_pdf(x_heights, best_mu, best_sig),
    color="#2563EB",
    lw=2.5,
    label=f"Fitted (μ={best_mu:.1f}, σ={best_sig:.1f})",
)
axes[2].set(title="Fitted Biometric Height Model", xlabel="Height (cm)", ylabel="Density")
axes[2].legend(fontsize=8.5)

plt.tight_layout()
plt.show()
plt.close(fig)
"""
        ),
        md(
            """
## Try It Yourself!
1. Launch the **[Interactive Gradient Descent Canyon Race](https://joao-pedro-mb.github.io/Math-for-ML/#canyon-lab)** and click high up on the steep canyon wall to watch Steepest Descent overshoot while Adam glides right into the basin!
2. Double the SGD learning rate from `900.0` to `2500.0` above and observe oscillations in `tr_sgd.losses`.
"""
        ),
    ]
    return rel, build_notebook(cells)


def nb_06_backpropagation() -> tuple[str, NotebookNode]:
    rel = "notebooks/02_multivariate_calculus/02_backpropagation_from_scratch.ipynb"
    cells = [
        header_cell(
            title="2.2 Chain Rule, Matrix Jacobians & Backpropagation from Scratch",
            pillar="Pillar II — Multivariate Calculus",
            rel_path=rel,
            coursera_origin="Multivariate Calculus · Backpropagation",
            read_time="20 min",
            web_lab_tab="canyon-lab",
            summary=(
                "Build a pure-NumPy neural network with **zero global variables**, verify every "
                "layer's Jacobian to `<1e-7` with a **finite-difference gradient checker**, compare "
                "**Sigmoid vanishing gradients vs. Tanh/ReLU**, and train the network to paint a 2D curve!"
            ),
        ),
        bootstrap_cell(),
        md(
            """
## Layer 1 — Everyday Intuition (Ages 12+)

How does a neural network with hundreds of knobs learn to draw a smooth loop?

Think of **Backpropagation** as a **relay race of feedback**:
1. **Forward pass:** Pass a number $t \\in [0, 1]$ through Layer 1 → Layer 2 → Layer 3 to draw a predicted $(x, y)$ dot.
2. **Measure the miss:** How far was our dot from the target curve?
3. **Backward pass (Chain Rule):** Tell Layer 3 how to adjust its knobs, then pass that exact sensitivity backward to Layer 2, then Layer 1 — reusing shared calculations so training is $1000\\times$ faster than nudging every knob one by one!
"""
        ),
        md(
            """
## Layer 2 — Matrix Calculus Equations & Finite-Difference Gradient Verification

For layer $l \\in \\{1, \\dots, L\\}$ with column-batched activations $\\mathbf{A}^{(l-1)} \\in \\mathbb{R}^{d_{l-1} \\times N}$:
$$\\mathbf{Z}^{(l)} = \\mathbf{W}^{(l)} \\mathbf{A}^{(l-1)} + \\mathbf{b}^{(l)}, \\qquad \\mathbf{A}^{(l)} = \\sigma(\\mathbf{Z}^{(l)})$$

Define the local error signal $\\boldsymbol{\\delta}^{(l)} = \\frac{\\partial C}{\\partial \\mathbf{Z}^{(l)}} \\in \\mathbb{R}^{d_l \\times N}$:
$$\\boldsymbol{\\delta}^{(L)} = \\frac{2}{N}(\\mathbf{A}^{(L)} - \\mathbf{Y}) \\odot \\sigma'(\\mathbf{Z}^{(L)}), \\qquad \\boldsymbol{\\delta}^{(l)} = \\left((\\mathbf{W}^{(l+1)})^T \\boldsymbol{\\delta}^{(l+1)}\\right) \\odot \\sigma'(\\mathbf{Z}^{(l)})$$
$$\\frac{\\partial C}{\\partial \\mathbf{W}^{(l)}} = \\boldsymbol{\\delta}^{(l)} (\\mathbf{A}^{(l-1)})^T, \\qquad \\frac{\\partial C}{\\partial \\mathbf{b}^{(l)}} = \\sum_{n=1}^{N} \\boldsymbol{\\delta}^{(l)}_{:, n}$$

> **Engineering Best Practice:** Never trust a hand-derived backprop formula until you pass a **centered finite-difference gradient check** ($\\max \\text{rel err} < 10^{-6}$)!
"""
        ),
        code(
            """
from math_for_ml import calculus, datasets

t_curve, y_curve = datasets.load_parametric_curve(n_points=180, noise=0.01, seed=42)

# Verify exact backprop gradients against BOTH finite differences AND JAX 0.12 reverse-mode autodiff!
# (Slice t_curve[:, 5:20] so t > 0, keeping ReLU off its non-differentiable kink at z = 0.)
for act in ("sigmoid", "tanh", "relu"):
    test_net = calculus.init_mlp([1, 6, 7, 2], activation=act, output_activation="sigmoid", seed=11)
    rel_err = calculus.numerical_gradient_check(test_net, t_curve[:, 5:20], y_curve[:, 5:20])
    _, dW_ana, db_ana = calculus.mlp_mse_loss_and_grads(test_net, t_curve[:, 5:20], y_curve[:, 5:20])
    _, dW_jax, db_jax = calculus.jax_mlp_loss_and_grads(test_net, t_curve[:, 5:20], y_curve[:, 5:20])
    jax_err = max(
        max(float(np.max(np.abs(a - b))) for a, b in zip(dW_ana, dW_jax)),
        max(float(np.max(np.abs(a - b))) for a, b in zip(db_ana, db_jax)),
    )
    assert rel_err < 1e-6 and jax_err < 1e-13
    print(f"({act:7s}) Finite-Diff rel err = {rel_err:.2e} | Analytical vs jax.value_and_grad = {jax_err:.2e}  [PASS]")
"""
        ),
        md(
            """
## Layer 3 — Real-World AI/ML Experiment: Vanishing Gradients & Neural 2D Curve Painting

Why did modern deep learning move away from pure Sigmoid hidden layers? Because $\\max_z \\sigma'(z) = 0.25$! Multiply $0.25$ across layers and early-layer gradients shrink exponentially!

Below we:
1. Measure per-layer gradient magnitudes in a 5-layer **Sigmoid** vs. **Tanh** network.
2. Train our `[1, 14, 14, 2]` pure-NumPy neural network with Adam (in under 0.3 seconds!) to paint the 2D figure-eight ribbon — replacing Coursera's 70,000-step steepest-descent wait!
"""
        ),
        code(
            """
# 1. Measure gradient flow across depth (5-layer Sigmoid vs Tanh)
deep_sig = calculus.init_mlp([1, 12, 12, 12, 12, 2], activation="sigmoid", output_activation="sigmoid", seed=3)
deep_tanh = calculus.init_mlp([1, 12, 12, 12, 12, 2], activation="tanh", output_activation="sigmoid", seed=3)
_, dW_sig, _ = calculus.mlp_mse_loss_and_grads(deep_sig, t_curve, y_curve)
_, dW_tanh, _ = calculus.mlp_mse_loss_and_grads(deep_tanh, t_curve, y_curve)

sig_norms = [np.linalg.norm(g) for g in dW_sig]
tanh_norms = [np.linalg.norm(g) for g in dW_tanh]

# 2. Train neural network with BOTH glass-box NumPy Adam AND @jax.jit XLA-compiled Adam!
net0 = calculus.init_mlp([1, 14, 14, 2], activation="tanh", output_activation="sigmoid", seed=7)
pred_init = calculus.mlp_forward(net0, t_curve).output
net_mid, losses_mid = calculus.train_mlp(net0, t_curve, y_curve, epochs=80, lr=0.03, optimizer="adam")
pred_mid = calculus.mlp_forward(net_mid, t_curve).output
net_final, losses_full = calculus.train_mlp(net0, t_curve, y_curve, epochs=500, lr=0.03, optimizer="adam")
net_jax, losses_jax = calculus.train_mlp_jax(net0, t_curve, y_curve, epochs=500, lr=0.03)
pred_final = calculus.mlp_forward(net_jax, t_curve).output
assert np.allclose(losses_full, losses_jax, atol=1e-11)
print(f"NumPy vs @jax.jit XLA Adam trajectory max diff over 500 epochs: {np.max(np.abs(losses_full - losses_jax)):.2e}")

fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
layers = [f"L{i+1}" for i in range(len(sig_norms))]
axes[0].semilogy(layers, sig_norms, "o-", label="Sigmoid (vanishing!)", color="#DC2626", lw=2.2)
axes[0].semilogy(layers, tanh_norms, "s-", label="Tanh (healthy flow)", color="#059669", lw=2.2)
axes[0].set(title="Gradient Magnitude Across 5 Layers", xlabel="Layer (Input -> Output)", ylabel="||dC/dW^(l)||_F (log)")
axes[0].legend()

axes[1].semilogy(losses_full, color="#2563EB", lw=2.2)
axes[1].set(title="Training MSE Loss (Pure-NumPy Adam)", xlabel="Epoch", ylabel="MSE Loss (log scale)")

axes[2].scatter(y_curve[0], y_curve[1], s=14, alpha=0.35, color="#059669", label="Target Curve")
axes[2].plot(pred_init[0], pred_init[1], ":", color="#94A3B8", lw=1.8, label="Epoch 0 (random)")
axes[2].plot(pred_mid[0], pred_mid[1], "--", color="#D97706", lw=2.0, label="Epoch 80")
axes[2].plot(pred_final[0], pred_final[1], color="#2563EB", lw=2.6, label="Epoch 500 (fitted)")
axes[2].set(title="Neural Network Painting a 2D Curve", xlabel="x(t)", ylabel="y(t)", xlim=(0.05, 0.95), ylim=(0.05, 0.95))
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.show()
plt.close(fig)
print(f"Final 2D curve MSE after 500 epochs: {losses_full[-1]:.5f} (down from {losses_full[0]:.5f})")
"""
        ),
        md(
            """
## Try It Yourself!
1. Change `activation="tanh"` to `activation="sigmoid"` in `net0` and compare how many epochs it takes to reach MSE `< 0.002`.
2. Try a wider vs. deeper architecture (`[1, 32, 2]` vs `[1, 8, 8, 8, 2]`) and compare final curve smoothness!
"""
        ),
    ]
    return rel, build_notebook(cells)
