# Ground-state series: a common mean plus a low-rank orthogonal perturbation series

This note states the model, the fitting procedure, the map coefficients and the two validation tests as they are implemented. Approximations are listed in Section 9.

## 1. Data and normalisation (stage 1)

There are $N$ crystals of one ground state and one fixed model with a fixed bulk-solvent mask. Crystal $n$ has measured intensities $I_{nh}$ with standard errors $\sigma_{I,nh}$.

Each crystal gets its own scale $G_n(\mathbf h)$, an overall factor with a Laue-symmetric anisotropic $B$ tensor:

$$G_n(\mathbf h) = k_n \exp\left(-\tfrac14\, \mathbf s_h^{\mathsf T} \mathbf B_n \mathbf s_h\right)$$

It also gets a flat bulk-solvent model, and $\sigma_A$ per shell. All of these are fitted against

$$F^{\text{model}}_{nh} = F^{c}_{h} + k^{\text{sol}}_n \exp\left(-B^{\text{sol}}_n s_h^2/4\right) F^{\text{mask}}_h$$

by the single-crystal Rice likelihood.

Intensities are then put on the model's absolute scale. A common Wilson normalisation $\Sigma_s$ is computed per resolution shell $s$ from the pooled data:

$$\Sigma_s = \operatorname{mean}_{h \in s,\, n} \frac{I_{nh}}{G_n(\mathbf h)^2\, \epsilon_h}$$

The normalised intensity and its error are

$$Z_{nh} = \frac{I_{nh}}{G_n(\mathbf h)^2\, \epsilon_h \Sigma_{s(h)}}$$

$$\sigma_{Z,nh} = \frac{\sigma_{I,nh}}{G_n(\mathbf h)^2\, \epsilon_h \Sigma_{s(h)}}$$

The model amplitude and phase come from the crystal-averaged model structure factor $\bar F_h = N^{-1} \sum_n F^{\text{model}}_{nh}$:

$$e_{c,h} = \frac{|\bar F_h|}{\sqrt{\epsilon_h \Sigma_{s(h)}}}$$

$$\varphi_{c,h} = \arg \bar F_h$$

Reflections observed in fewer than 80% of the crystals are dropped. The stage-1 parameters stay fixed from here on.

## 2. Latent structure

All amplitudes are taken along the model phase $\varphi_{c,h}$. Crystal $n$ sees the real amplitude

$$x_{nh} = z_h + \mathbf a_n^{\mathsf T} \mathbf t_h$$

The pieces are:

- $z_h$ is the common mean, shared by all crystals.
- $\mathbf t_h \in \mathbb R^K$ holds the coordinates of reflection $h$ on $K$ shared perturbation directions (the series).
- $\mathbf a_n \in \mathbb R^K$ holds the coefficients of crystal $n$ on those directions.

Stack the coefficients as $\mathbf A = (\mathbf a_1, \dots, \mathbf a_N)^{\mathsf T} \in \mathbb R^{N \times K}$ and the coordinates as $\mathbf T = (\mathbf t_h^{\mathsf T})_h$. The constraints are:

$$\mathbf A^{\mathsf T} \mathbf 1_N = \mathbf 0$$

$$\mathbf A^{\mathsf T} \mathbf A = \mathbf I_K$$

The first constraint makes the perturbations average to zero over the crystals, so $z_h$ is their common mean. The second fixes the scale and the rotation of $\mathbf A$. The remaining rotation inside the $K$-space is fixed after the fit by the singular value decomposition $\mathbf T = \mathbf U \mathbf S \mathbf V^{\mathsf T}$, setting

$$\mathbf T \leftarrow \mathbf T \mathbf V$$

$$\mathbf A \leftarrow \mathbf A \mathbf V$$

After this rotation the columns of $\mathbf T$ are mutually orthogonal and ordered by variance. By Parseval's theorem the $K$ perturbation maps are then orthogonal in real space, and $\mathbf A$ stays orthonormal and centred.

## 3. Observation model

Given $x_{nh}$, the normalised structure factor of crystal $n$ is complex normal with an untied mean scale and variance per crystal and shell:

$$E_{nh} \mid x_{nh} \sim \mathcal{CN}\left(D_{n,s}\, x_{nh}\, e^{i\varphi_{c,h}},\ \beta_{n,s}\right)$$

The variance is halved per component for acentric reflections, and the variable is real normal for centric ones. The observation is the intensity with Gaussian error:

$$Z_{nh} \mid E_{nh} \sim \mathcal N\left(|E_{nh}|^2,\ \sigma_{Z,nh}^2\right)$$

Cells are independent given $(z_h, \mathbf t_h)$. Each one contributes the marginal log-likelihood

$$\ell_{nh}(x) = \log \int \mathcal N\left(Z_{nh};\, |E|^2,\, \sigma_{Z,nh}^2\right)\, \mathcal{CN}\left(E;\, D_{n,s} x e^{i\varphi_{c,h}},\, \beta_{n,s}\right)\, \mathrm dE$$

This depends on $x$ only through $|x|$. It is evaluated with the tied Rice-plus-Gaussian-error primitive (mean $\sigma_A x$, variance $1-\sigma_A^2$) after rescaling by $\varsigma^2_{n,s} = D_{n,s}^2 + \beta_{n,s}$:

$$\ell_{nh}(x) = L\left(|x|;\ \sigma_A = D_{n,s}/\varsigma_{n,s},\ Z_{nh}/\varsigma_{n,s}^2,\ \sigma_{Z,nh}/\varsigma_{n,s}^2\right) - \log \varsigma_{n,s}^2$$

The tied case is $D = \rho$, $\beta = 1-\rho^2$, which gives $\varsigma = 1$. In the code $|x|$ is computed as $\sqrt{x^2 + 10^{-10}}$.

### 3b. Explicit nuisance terms (option `explicit`)

Each crystal's mean becomes an explicit sum: the common protein-plus-mean-solvent amplitude along $\varphi_{c,h}$, the series, a two-sided multiple of the model, and the crystal's own solvent deviation. All of it is multiplied by a crystal scale with a residual anisotropy:

$$E_{nh} \mid x_{nh} \sim \mathcal{CN}\left(D_{nh}\left(x_{nh} + u_{nh}\right) e^{i\varphi_{c,h}},\ \beta_{n,s}\right)$$

The scale is

$$D_{nh} = D_{n,s} \exp\left(-\tfrac14\, b_n\, q_h\right)$$

$$q_h = s_x^2 + s_y^2 - 2 s_z^2$$

$q_h$ is the one traceless direction allowed by the tetragonal Laue group. The offset is

$$u_{nh} = \alpha_n\, e_{c,h} + \gamma_n\, g_h + \left(\kappa_n(s_h) - \bar\kappa(s_h)\right) m_h$$

$$\kappa_n(s) = k^{\text{sol}}_n \exp\left(-B^{\text{sol}}_n s^2/4\right)$$

$$\bar\kappa(s) = N^{-1} \sum_n \kappa_n(s)$$

$$m_h = \frac{F^{\text{mask}}_h\, e^{-i\varphi_{c,h}}}{\sqrt{\epsilon_h \Sigma_{s(h)}}}$$

$m_h$ is complex, so the solvent deviation has both in-phase and out-of-phase parts.

The B-weighted model term is the first-order change of $F^c$ when every atomic $B$ is scaled by $(1+\gamma)$, in the same frame and units:

$$g_h = \frac{e^{-i\varphi_{c,h}}}{\sqrt{\epsilon_h \Sigma_{s(h)}}}\ \frac{\partial F^c_h}{\partial \gamma}$$

$$\frac{\partial F^c_h}{\partial \gamma} = -\frac{s_h^2}{4} \sum_j B_j f_j(s_h) \exp\left(-B_j s_h^2/4\right) e^{2\pi i \mathbf h \cdot \mathbf x_j}$$

It is computed as a structure-factor sum with occupancies multiplied by $B_j$; the model is isotropic. The part of $g_h$ proportional to $e_{c,h}$ within a shell is shared with $\alpha_n$ and $D_{n,s}$, so $\gamma_n$ is identified through the variation of $B$ between atoms. $\alpha_n$ is only weakly identified next to a free $D_{n,s}$: it differs from a rescaling of $x$ only through the model-error part. The likelihood depends on the modulus:

$$|x_{nh} + u_{nh}| = \left((x_{nh} + \operatorname{Re} u_{nh})^2 + (\operatorname{Im} u_{nh})^2\right)^{1/2}$$

The constraints are:

$$\sum_n \alpha_n = 0$$

$$\sum_n \gamma_n = 0$$

$$\sum_n \log D_{n,s} = 0$$

The common solvent $\bar\kappa\, m$ is carried by $z$ through the frame $\varphi_c = \arg \bar F$. With $\alpha_n = 0$, $b_n = 0$ and equal solvent parameters, the model reduces to Section 3, so the explicit model contains the plain one.

The per-crystal nuisance parameters

$$\boldsymbol\psi_n = \left(D_{n,\cdot},\ \beta_{n,\cdot},\ \alpha_n,\ \gamma_n,\ k^{\text{sol}}_n,\ B^{\text{sol}}_n,\ b_n\right)$$

are fitted jointly by L-BFGS with $\boldsymbol\Theta$ and $\mathbf A$ held fixed. This replaces the $(D, \beta)$ Newton update. Parametrising the solvent absolutely, as $\kappa_n m_h$ in the protein-only phase frame, couples $z_h$ and $k^{\text{sol}}_n$ so strongly at low resolution that alternating updates stall; that is why the solvent enters as a centred deviation.

## 4. Priors

Per reflection, with $s = s(h)$:

$$z_h \sim \mathcal N\left(\sigma_{g,s}\, e_{c,h},\ v_{z,h}\right)$$

$$\mathbf t_h \sim \mathcal N\left(\mathbf 0,\ \lambda_s \mathbf I_K\right)$$

Here $v_{z,h} = (1-\sigma_{g,s}^2)/2$ for acentric and $1-\sigma_{g,s}^2$ for centric reflections; this is the in-phase part of the complex prior of the joint ground-state model. $\sigma_{g,s}$ comes from the joint ground-state fit (`ground_state.fit_joint`).

Write $\boldsymbol\theta_h = (z_h, \mathbf t_h) \in \mathbb R^{1+K}$, with prior mean

$$\boldsymbol\theta_{0,h} = (\sigma_{g,s} e_{c,h}, \mathbf 0)$$

and diagonal prior precision

$$\mathbf P_h = \operatorname{diag}\left(v_{z,h}^{-1},\ \lambda_s^{-1} \mathbf I_K\right)$$

With the design vector $\mathbf c_n = (1, \mathbf a_n)$, the model amplitude is

$$x_{nh} = \mathbf c_n^{\mathsf T} \boldsymbol\theta_h$$

## 5. Objective and fitting

The fitted objective is the penalised log-likelihood. $\mathbf A$, $\lambda$, $D$ and $\beta$ are parameters; $\boldsymbol\theta_h$ is latent:

$$\mathcal L(\boldsymbol\Theta, \mathbf A) = \sum_{h} \sum_{n \in \mathcal O_h} \ell_{nh}\left(\mathbf c_n^{\mathsf T} \boldsymbol\theta_h\right) - \tfrac12 \sum_h (\boldsymbol\theta_h - \boldsymbol\theta_{0,h})^{\mathsf T} \mathbf P_h (\boldsymbol\theta_h - \boldsymbol\theta_{0,h})$$

$\mathcal O_h$ is the set of crystals in which $h$ is observed (the training cells).

**Step for each reflection.** Newton with a positive curvature weight $w_{nh} = \max(-\ell''_{nh}, 10^{-3})$. The gradient and curvature are

$$\mathbf g_h = \sum_{n \in \mathcal O_h} \ell'_{nh}\, \mathbf c_n - \mathbf P_h (\boldsymbol\theta_h - \boldsymbol\theta_{0,h})$$

$$\mathbf H_h = \sum_{n \in \mathcal O_h} w_{nh}\, \mathbf c_n \mathbf c_n^{\mathsf T} + \mathbf P_h$$

and the step is

$$\boldsymbol\theta_h \leftarrow \boldsymbol\theta_h + \alpha_h \mathbf H_h^{-1} \mathbf g_h$$

The step length $\alpha_h \in \{1, 0.5, 0.2, 0\}$ is chosen per reflection by the objective.

**Step for each crystal.** Newton on $\mathbf a_n$ with $\boldsymbol\Theta$ fixed:

$$\mathbf a_n \leftarrow \mathbf a_n + \alpha_n \left(\sum_h w_{nh} \mathbf t_h \mathbf t_h^{\mathsf T}\right)^{-1} \sum_h \ell'_{nh}\, \mathbf t_h$$

**Projection back onto the constraints.** This reparametrisation leaves every $x_{nh}$ unchanged. With $\bar{\mathbf a} = N^{-1} \mathbf A^{\mathsf T} \mathbf 1$:

$$z_h \leftarrow z_h + \mathbf t_h^{\mathsf T} \bar{\mathbf a}$$

$$\mathbf A \leftarrow \mathbf A - \mathbf 1 \bar{\mathbf a}^{\mathsf T}$$

Then, with the QR decomposition $\mathbf A = \mathbf Q \mathbf R$:

$$\mathbf A \leftarrow \mathbf Q$$

$$\mathbf t_h \leftarrow \mathbf R\, \mathbf t_h$$

**Laplace posterior.** At the fitted point:

$$\boldsymbol\theta_h \mid \text{data} \approx \mathcal N\left(\hat{\boldsymbol\theta}_h,\ \boldsymbol\Sigma_h\right)$$

$$\boldsymbol\Sigma_h = \mathbf H_h^{-1}$$

**Empirical-Bayes updates.** Each round refits the prior variance of the series and the per-crystal scales:

$$\lambda_s = \frac{1}{K |s|} \sum_{h \in s} \left(\|\hat{\mathbf t}_h\|^2 + \operatorname{tr} \boldsymbol\Sigma_{h,tt}\right)$$

$$(D_{n,s}, \beta_{n,s}) = \arg\max \sum_{h \in s} \ell_{nh}\left(\hat x_{nh}\right)$$

The second update uses Newton in $(\log D, \log \beta)$ and is followed by

$$D_{n,s} \leftarrow D_{n,s} / \gamma_s$$

$$\gamma_s = \exp\left(N^{-1} \sum_n \log D_{n,s}\right)$$

The factor $\gamma_s$ is moved into $z_h$, $\mathbf t_h$ and $\lambda_s$, so the common scale lives in $z$.

**Order of operations.**

1. Fit $D$ and $\beta$ with the mean alone ($K = 0$, three rounds).
2. Initialise $\mathbf A$ by a truncated SVD of the row-centred single-crystal Fisher-scoring residuals $\ell'_{nh}/w_{nh}$ at $x = z_h$.
3. Run 3–4 rounds of {3 sweeps of (reflection step, crystal step, projection), Laplace, $\lambda$ update, $(D, \beta)$ update}.
4. Take a final reflection step, the Laplace covariance, and the SVD rotation of Section 2.

Fitting the scales first is needed. Without it, a series term along $z$ absorbs a crystal's overall scale before $D$ can (shown on simulated data).

## 6. Map coefficients

All maps use the model phase. Converted to structure-factor units, a coefficient $u_h$ becomes

$$F_h = u_h \sqrt{\epsilon_h \Sigma_{s(h)}}\ e^{i\varphi_{c,h}}$$

**Tweedie (posterior mean).** The exact posterior mean is the Tweedie expression

$$\mathrm E[\boldsymbol\theta_h \mid \text{data}] = \boldsymbol\theta_{0,h} + \mathbf P_h^{-1} \nabla_{\boldsymbol\theta_0} \log p(\text{data}_h \mid \boldsymbol\theta_{0,h})$$

It is approximated by the Laplace mode:

$$\boldsymbol\Delta^{T}_h = \hat{\boldsymbol\theta}_h - \boldsymbol\theta_{0,h}$$

**Stein (shrinkage removed).** At the mode the likelihood gradient balances the prior:

$$\sum_n \ell'_{nh}(\hat x_{nh})\, \mathbf c_n = \mathbf P_h \boldsymbol\Delta^{T}_h$$

One Fisher-scoring step on the likelihood alone from $\hat{\boldsymbol\theta}_h$, using the shell-mean Fisher matrix, therefore gives

$$\boldsymbol\Delta^{S}_h = \boldsymbol\Delta^{T}_h + \bar{\mathbf F}_s^{-1} \mathbf P_h \boldsymbol\Delta^{T}_h$$

$$\bar{\mathbf F}_s = \operatorname{mean}_{h \in s} \sum_n w_{nh}\, \mathbf c_n \mathbf c_n^{\mathsf T}$$

For one crystal and $K = 0$ this reduces to the scalar relation of the single-crystal theory:

$$\Delta^{S} = \Delta^{T} / R$$

$$R = \bar F / (\bar F + P)$$

**Maps produced.**

- Common mean minus model: from $\Delta_{h,0}$. The full common-mean map uses $\Delta_{h,0} + \sigma_{g,s} e_{c,h}$.
- Series term $k$: from $\Delta_{h,k}$, giving the real-space map $t_k(\mathbf r)$.
- Crystal $n$: its perturbation density is $\sum_k a_{nk} t_k(\mathbf r)$.
- Variability: because $\mathbf A^{\mathsf T}\mathbf A = \mathbf I$, the rms over crystals of the perturbation density is

$$V(\mathbf r) = \left(N^{-1} \sum_{k=1}^{K} t_k(\mathbf r)^2\right)^{1/2}$$

## 7. Rank selection: held-out cells

A random 10% of the observed cells, $\mathcal C$, is removed and the model is fitted on the rest. For a held-out cell, the shared quantities are integrated over their Laplace posterior. Since $x_{nh} = \mathbf c_n^{\mathsf T} \boldsymbol\theta_h$ is scalar, this is a one-dimensional integral:

$$\log p(Z_{nh} \mid \text{rest}) = \log \int \exp \ell_{nh}(x)\ \mathcal N\left(x;\ \mathbf c_n^{\mathsf T} \hat{\boldsymbol\theta}_h,\ \mathbf c_n^{\mathsf T} \boldsymbol\Sigma_h \mathbf c_n\right) \mathrm dx$$

It is evaluated by 9-point Gauss–Hermite quadrature. $K$ is chosen by the mean over $\mathcal C$.

## 8. Free-crystal test

The crystals are partitioned into folds. For each fold $\mathcal F$, the model is fitted on the crystals outside $\mathcal F$, which gives $\hat{\boldsymbol\theta}_h$ and $\boldsymbol\Sigma_h$.

For a crystal $n \in \mathcal F$, its reflections are split at random into halves $\mathcal H_1$ and $\mathcal H_2$. The predictive density of one cell given the crystal's own parameters $\boldsymbol\psi_n = (D_{n,\cdot}, \beta_{n,\cdot}, \mathbf a_n)$ is

$$\tilde p(Z_{nh} \mid \boldsymbol\psi_n) = \int \exp \ell_{nh}(x; D_{n,s}, \beta_{n,s})\ \mathcal N\left(x;\ \mathbf c_n^{\mathsf T} \hat{\boldsymbol\theta}_h,\ \mathbf c_n^{\mathsf T} \boldsymbol\Sigma_h \mathbf c_n\right) \mathrm dx$$

The parameters are fitted on one half:

$$\hat{\boldsymbol\psi}_n = \arg\max_{\boldsymbol\psi} \sum_{h \in \mathcal H_1} \log \tilde p(Z_{nh} \mid \boldsymbol\psi)$$

and scored on the other:

$$S_n = |\mathcal H_2|^{-1} \sum_{h \in \mathcal H_2} \log \tilde p(Z_{nh} \mid \hat{\boldsymbol\psi}_n)$$

The halves are then swapped and the two scores averaged.

Three arms are compared on the same cells:

- $K = 0$ with $\boldsymbol\psi = (D, \beta)$;
- the $K$-term fit with $\mathbf a_n = \mathbf 0$ (common mean only);
- the $K$-term fit with $\mathbf a_n$ free.

The gain of the third arm over the first, $S_n^{(K)} - S_n^{(0)}$, measures how much the series fitted on other crystals explains crystal $n$, at a cost of $K$ extra parameters fitted on data disjoint from the scored half.

## 9. Assumptions and approximations

1. **Phase.** The common mean and the perturbations lie along the model phase $\varphi_{c,h}$. Shared out-of-phase deviations from the model are not represented; they enter each crystal's $\beta_{n,s}$ as if independent.
2. **Real perturbations.** The perturbations are real (in phase). To first order around a real mean the intensities inform only the in-phase part, so this is the identified part.
3. **Laplace and plug-in.** $\boldsymbol\theta_h$ is summarised by its Laplace approximation. $\mathbf A$ is a profiled parameter, not integrated. The $(D, \beta)$ update uses the plug-in $\hat x_{nh}$ and ignores its posterior variance, which biases $\beta$ slightly low.
4. **Curvature floor.** The curvature weight $w = \max(-\ell'', 10^{-3})$ makes the Newton steps well defined where $\ell$ is not concave in $x$ (near $x = 0$, where $\ell$ is symmetric in $\pm x$).
5. **Fixed stage 1.** The stage-1 scales, anisotropy and bulk-solvent parameters are fixed and not re-estimated jointly with the series.
6. **One-sided β.** $\beta_{n,s} \ge 0$ can only make a crystal less sharp than the common mean. Crystals sharper than the mean, and crystal-dependent bulk solvent, are not in $(D, \beta)$, so they can appear as series terms. Adding a two-sided contrast term and the bulk-solvent directions as per-crystal regressors is the next model.

## 10. Implementation

| Item | Where |
|---|---|
| Likelihood, fit, maps, held-out and free-crystal scores | `src/phridge/contrib/intensity_ll/low_rank_series.py` |
| Tests: planted subspace and rank, scale absorption, free-crystal gain | `tests/test_low_rank_series.py` |
| Mac1 driver (`--stage crossfit \| final \| freecrystal`) | `examples/datasets/mac1_series_likelihood.py` |
| Map views, per residue, crystal coefficients | `examples/datasets/mac1_series_views.py` |
| Close-ups over chosen stretches | `examples/datasets/mac1_series_closeups.py` |

## 11. Current Mac1 numbers (34 DMSO ground-state crystals, $K = 3$, free $D$, $\beta$)

**Held-out cells, gain over $K = 0$ in log-likelihood per cell:**

| K | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| gain | +0.104 | +0.152 | **+0.174** | +0.171 | +0.164 | +0.154 |

**Free crystals.** For $K = 3$ minus $K = 0$, the median $S_n$ gain is $+0.20$ per observation; 33 of 34 crystals improve. The common mean alone gives a median of $-0.01$. Each crystal's coefficients $\hat{\mathbf a}_n$ from its two halves agree to about $\pm 0.02$.

**Series terms.** The shares of the series variance are 52%, 31% and 16%. The crystal coefficients correlate with stage-1 parameters: term 1 with $\sigma_A$ in the last shell ($r = +0.77$), term 2 with $k^{\text{sol}}$ ($r = +0.77$), term 3 with $k$ ($r = -0.57$).

**With explicit terms (Section 3b), $K = 3$.**

- The likelihood rises by 24.1k nats, from 681.9k to 706.0k. The fitted $k^{\text{sol}}_n$ and $B^{\text{sol}}_n$ follow stage 1 ($r = 0.89$ and $0.84$). The fitted $\alpha_n$ range from $-0.08$ to $+0.05$; the fitted $b_n$ are within $\pm 0.11$ Å$^2$.
- The series is nearly unchanged. Principal cosines with the plain fit are 0.996, 0.977 and 0.892.
- Term 2 still correlates with $k^{\text{sol}}_n$ ($r = 0.71$) while the flat-mask deviation is in the model. So what varies with the solvent level has a different shape from the flat mask, and it sits on B98–106, B130–133 and A3–4.
- Term 1 keeps its $|E_c|$ trend and correlates with $B^{\text{sol}}_n$ ($r = -0.77$) and $\alpha_n$ ($r = 0.60$).

**With explicit terms and the B-weighted model term, $K = 3$.**

- The fitted $\gamma_n$ range from $-0.10$ to $+0.07$.
- The series subspace is essentially unchanged: principal cosines with the plain fit are 0.998, 0.942 and 0.938.
- Within that subspace, term 1 is now a crystal-quality axis: $\sigma_A$ in the last shell $r = -0.92$, $D_{n,s}$ $r = +0.91$, $\alpha_n$ $r = -0.84$. Term 2 correlates with $\gamma_n$ ($r = -0.77$) and $k^{\text{sol}}_n$ ($r = +0.75$).

**Free crystals, both arms with explicit terms and B (Section 8).** The fitted per-crystal parameters are $(D, \beta, \alpha, \gamma, k^{\text{sol}}, B^{\text{sol}}, b)$, plus $\mathbf a_n$ in the series arm.

- $K = 3$ minus $K = 0$: median $+0.204$ per observation, 31 of 34 crystals improve, 85k nats in total. The per-crystal gains correlate with those of the plain model ($r = 0.93$).
- Each crystal's coefficients from its two halves agree to an rms of 0.022, against a coefficient rms of 0.20.
- On free crystals the explicit model scores below the plain model: median $-0.047$ per observation at $K = 0$ and $-0.061$ at $K = 3$.

**Why the explicit model predicts free crystals worse.** The diagnosis comes from fold 0, $K = 0$ and $K = 3$, with $\alpha_n$ fixed at 0.

- Fitting the free crystal in stages (first $D$, $\beta$ and $\mathbf a_n$, then the explicit terms from there) shows that its own explicit terms gain only about $+0.01$ per observation. The shortfall is already present before they are switched on.
- Fixing $\alpha_n = 0$ brings the scales back to $0.97 \le D_{n,s} \le 1.03$, but the shortfall remains ($-0.12$ at $K = 0$).
- The common mean from the explicit training fit differs from the plain one by an rms of about $0.02$ per shell. For comparison, $\beta^{1/2} \approx 0.03$. The shell means differ by less than $0.008$, so the shift is reflection-specific.
- Scoring free crystals with the mean and covariance taken from either fit, in all four combinations, at $K = 0$:

| Crystal | $z$ plain, $\boldsymbol\Sigma$ plain | $z$ explicit, $\boldsymbol\Sigma$ explicit | $z$ explicit, $\boldsymbol\Sigma$ plain | $z$ plain, $\boldsymbol\Sigma$ explicit |
|---|---|---|---|---|
| P0111 | 1.626 | 1.628 | 1.496 | 1.602 |
| P0078 | 2.224 | 2.055 | 1.785 | 2.168 |
| P0087 | 1.879 | 1.745 | 1.558 | 1.847 |
| P0072 | 1.889 | 1.757 | 1.550 | 1.852 |
| P0080 | 1.755 | 1.651 | 1.455 | 1.725 |

The explicit fit's common mean is the worse centre for an unseen crystal. Its wider posterior covariance only partly compensates.

One mechanism is consistent with this. The likelihood depends on $|x_{nh} + u_{nh}|$. Offsets that average to zero over crystals still raise the average amplitude, for example $|z + iv| \approx z + v^2/(2z)$ for an out-of-phase deviation $v$. So $z$ adjusts reflection by reflection to the training crystals' particular offsets, and that adjustment does not carry over to a new crystal. In-sample, the explicit terms (without $\alpha_n$) add only 3.7k nats.

**Decision.** The common mean, the series and the maps are taken from the plain model with free $D_{n,s}$ and $\beta_{n,s}$. The fitted nuisance parameters serve as covariates for reading the series terms. The series result holds under both models: on free crystals, $K = 3$ beats $K = 0$ by a median of $+0.20$ per observation either way.

## 12. Partial-occupancy site detection

A crystal with a ligand bound at occupancy $q$ differs from its ground state only inside a local site region $\Omega$. There, a fraction $q$ of the local ground-state content (ordered waters, apo side-chain positions, local bulk solvent) is replaced by the bound state. Only that local, occupied fraction is subtracted.

**Decomposition.** Let $\Psi_n(\mathbf r)$ be crystal $n$'s predicted ground-state density: the synthesis of $\hat x_{nh} = \hat z_h + \mathbf a_n^{\mathsf T} \hat{\mathbf t}_h$ with model phases. Let $\chi_\Omega$ be a soft site mask that excludes the protein atoms which stay in place. Then

$$\rho_n(\mathbf r) = \Psi_n(\mathbf r) + q\, \chi_\Omega(\mathbf r) \left[\rho_L(\mathbf r) - \Psi_n(\mathbf r)\right]$$

In reciprocal space, in the frame and units of Section 3:

$$\delta_{nh} = \frac{e^{-i\varphi_{c,h}}}{\sqrt{\epsilon_h \Sigma_{s(h)}}} \left(\Lambda_h - \Phi_{nh}\right)$$

$$\Phi_{nh} = \mathcal F\left[\chi_\Omega \Psi_n\right]_h$$

$$\Lambda_h = \mathcal F\left[\chi_\Omega \rho_L\right]_h$$

The crystal's expected structure factor gains a complex offset $q\,\delta_{nh}$:

$$E_{nh} \sim \mathcal{CN}\left(D_{n,s}\left(x_{nh} + q\, \delta_{nh}\right) e^{i\varphi_{c,h}},\ \beta_{n,s}\right)$$

The likelihood depends on $|x_{nh} + q\,\delta_{nh}|$.

**Identifiability.** $q$ and $\rho_L$ enter as a product, except through the known term $-q\,\Phi_{nh}$, the ground-state content that the bound state displaces. So $q$ is informed by the disappearance of known ground-state features, even with no ligand hypothesis.

**Profile likelihood.** For a crystal that is not part of the series fit, its own parameters $\boldsymbol\psi_n = (D_{n,\cdot}, \beta_{n,\cdot}, \mathbf a_n)$ are fitted at $q = 0$ (Section 8). The shared quantities are integrated over their posterior:

$$\mathcal L_n(q) = \sum_h \log \int \exp \ell_{nh}\left(x + q\, \delta_{nh}\right)\ \mathcal N\left(x;\ \mathbf c_n^{\mathsf T} \hat{\boldsymbol\theta}_h,\ \mathbf c_n^{\mathsf T} \boldsymbol\Sigma_h \mathbf c_n\right) \mathrm dx$$

The test statistic and the occupancy estimate are

$$\Lambda^{\mathrm{LR}}_n = 2 \left(\max_{0 \le q \le 1} \mathcal L_n(q) - \mathcal L_n(0)\right)$$

$$\hat q_n = \arg\max_{0 \le q \le 1} \mathcal L_n(q)$$

Two versions are used:

- **Pose known:** $\Lambda_h$ is computed from a posed ligand.
- **Displacement only:** $\Lambda_h = 0$, so $\delta_{nh} \propto -\Phi_{nh}$. This tests only for loss of the local ground state.

**Null distribution.** The same statistic, computed for every ground-state crystal while it is held out of the series fit, gives an empirical null at the site. No random-field or Gaussian assumption is made about the map.

**Calibration by planting.** A bound state is planted into a held-out ground-state crystal by shifting each observed intensity by the change in its expected value:

$$Z'_{nh} = Z_{nh} + D_{n,s}^2 \left(|\hat x_{nh} + q\, \delta_{nh}|^2 - |\hat x_{nh}|^2\right)$$

The crystal's real measurement noise and its own departure from the series are kept. The displaced part $\Phi_{nh}$ is computed from the same $\Psi_n$ that the test uses, so planting matches the test's own background model (planting on-model).
