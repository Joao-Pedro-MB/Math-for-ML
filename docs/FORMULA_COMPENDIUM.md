# Formula & Numerical Invariants Compendium

A concise 1-page reference connecting **everyday intuition**, **exact linear algebra / calculus**, **tensor shapes**, **2026 stack primitives**, and **numerical pitfalls to avoid**.

---

## Pillar I — Linear Algebra

| Concept | Equation & Shapes | Key Invariant | 2026 Stack & Pitfall to Avoid |
| :--- | :--- | :--- | :--- |
| **Conditioning & Ridge** | $(\mathbf{X}^T\mathbf{X} + \lambda \mathbf{I})\mathbf{w} = \mathbf{X}^T\mathbf{y}$ | $\kappa(\mathbf{X}^T\mathbf{X}) = (\sigma_{\max}/\sigma_{\min})^2$ | Inspect `np.linalg.svdvals(X)`; never invert $\mathbf{X}^T\mathbf{X}$ when features are collinear (`sklearn.linear_model.Ridge`). |
| **Modified Gram-Schmidt / QR** | $\mathbf{A} = \mathbf{Q}\mathbf{R}$, $\mathbf{Q} \in \mathbb{R}^{m\times n}$ | $\mathbf{Q}^T\mathbf{Q} = \mathbf{I}_n$ | Classical GS loses orthogonality on ill-conditioned matrices; use MGS or `scipy.linalg.qr` Householder reflections. |
| **Change of Basis Reflection** | $\mathbf{T} = \mathbf{E}\,\operatorname{diag}(1, -1)\,\mathbf{E}^T$ | $\mathbf{T}^2 = \mathbf{I}$, $\det(\mathbf{T}) = -1$ | Generalizes to $D$-dim Householder $\mathbf{H} = \mathbf{I} - 2\frac{\mathbf{n}\mathbf{n}^T}{\|\mathbf{n}\|^2}$; use `einops.einsum` for named axes. |
| **Personalized PageRank** | $\mathbf{r}^{(t+1)} = d(\mathbf{L}\mathbf{r}^{(t)} + \mathbf{v}\sum_{j\in\mathcal{D}} r_j^{(t)}) + (1-d)\mathbf{v}$ | $\sum_i r_i = 1$, $\lambda_1 = 1$ | Never materialize dense $n\times n$ Google matrix; use `scipy.sparse.csc_array` ($O(\text{nnz})$ memory & time). |

---

## Pillar II — Multivariate Calculus & Autodiff

| Concept | Equation & Shapes | Key Invariant | 2026 Stack & Pitfall to Avoid |
| :--- | :--- | :--- | :--- |
| **Gaussian PDF Gradients** | $\frac{\partial f}{\partial \mu} = f\frac{x-\mu}{\sigma^2}$, $\frac{\partial f}{\partial \sigma} = f\left(\frac{(x-\mu)^2}{\sigma^3} - \frac{1}{\sigma}\right)$ | $\nabla_{\text{ana}} \equiv \nabla_{\text{JAX}}$ | Steepest descent oscillates when $\eta > 2/\kappa$; use Momentum or Adam (`jax.value_and_grad`). |
| **Matrix Backpropagation** | $\boldsymbol{\delta}^{(l)} = ((\mathbf{W}^{(l+1)})^T\boldsymbol{\delta}^{(l+1)}) \odot \sigma'(\mathbf{Z}^{(l)})$ | $\frac{\partial C}{\partial \mathbf{W}^{(l)}} = \boldsymbol{\delta}^{(l)}(\mathbf{A}^{(l-1)})^T$ | Always verify with centered finite differences (`eps=1e-5`, avoiding ReLU's `z=0` kink) or `jax.value_and_grad` (`float64`). |

---

## Pillar III — Geometry, Embeddings & PCA

| Concept | Equation & Shapes | Key Invariant | 2026 Stack & Pitfall to Avoid |
| :--- | :--- | :--- | :--- |
| **Affine Statistics** | $\boldsymbol{\mu}' = \mathbf{A}\boldsymbol{\mu} + \mathbf{b}$, $\mathbf{S}' = \mathbf{A}\mathbf{S}\mathbf{A}^T$ | Shift $\mathbf{b}$ leaves $\mathbf{S}$ unchanged | When $D \ge N$, sample $\mathbf{S}$ is singular — use `sklearn.covariance.LedoitWolf` shrinkage! |
| **Cosine Angle (RAG)** | $\theta = \arccos\!\left(\operatorname{clip}\!\left(\frac{\mathbf{u}^T\mathbf{v}}{\|\mathbf{u}\|\|\mathbf{v}\|}, -1, 1\right)\right)$ | $\theta(\mathbf{v}, \mathbf{v}) = 0$ | Unclipped `np.arccos(1.0000000000000002)` produces `NaN`! Use `array-api-compat` for NumPy/JAX portability. |
| **Orthogonal Projection** | $\mathbf{P} = \mathbf{B}(\mathbf{B}^T\mathbf{B})^{-1}\mathbf{B}^T$ | $\mathbf{P}^2 = \mathbf{P} = \mathbf{P}^T$, $\mathbf{p}^T(\mathbf{x}-\mathbf{p})=0$ | Use `np.linalg.solve(B.T @ B, B.T)` instead of explicit matrix inversion. |
| **High-$D$ Dual PCA ($D \gg N$)** | $\mathbf{M} = \frac{1}{N}\bar{\mathbf{X}}\bar{\mathbf{X}}^T \in \mathbb{R}^{N\times N}$, $\mathbf{u}_i = \frac{\bar{\mathbf{X}}^T\mathbf{c}_i}{\|\bar{\mathbf{X}}^T\mathbf{c}_i\|_2}$ | $\text{Primal} \equiv \text{Dual} \equiv \text{SVD}$ | Always use `eigh` (not `eig`), divide covariance by $N$ *once* (not $N^2$), and map Gram eigenvectors $\mathbf{c}_i \in \mathbb{R}^N$ back to $\mathbb{R}^D$! |
