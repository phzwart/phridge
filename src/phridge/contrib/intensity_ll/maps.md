# Map coefficients from the intensity likelihood

`maps.py` turns the `ml_i` posterior into map coefficients and per-reflection
weights, and exposes them to Phenix through the `ml_i_maps` op and
`RemoteIntensityMaps`. This note records the math and the conventions.

## 1. Why there is no $F_o$

An intensity target never forms $|F_o|$. For each reflection the observation
enters only through the posterior of the true normalized amplitude $E$,

$$
p(E \mid Z_o, E_C) \propto p(E \mid E_C, \sigma_A)\, p(Z_o \mid E^2, \sigma_Z[, \nu]),
$$

where $p(E \mid E_C, \sigma_A)$ is Rice (acentric) or Woolfson (centric) and
the noise term is normal or Student-$t$ in intensity. Everything in a map is a
posterior average $\langle\cdot\rangle$ under this density, evaluated on the
same quadrature nodes `mli` uses for $\log L$, so the maps are exactly
consistent with the gradient the refinement sees. French–Wilson is the
special case $E_C = 0$, $\nu = \infty$; $m|F_o|$ is that limit with
$\sigma_Z \to 0$ as well.

## 2. Score by Fisher's identity

The gradient of a log-marginal is the posterior mean of the gradient of the
log-prior. With $a = 1 - \sigma_A^2$ this gives, for acentric reflections,

$$
\frac{\partial \log L}{\partial E_C} = \frac{2\sigma_A}{a}\Bigl(\langle E\, m(E)\rangle - \sigma_A E_C\Bigr)
$$

with the conditional figure of merit

$$
m(E) = \frac{I_1}{I_0}\!\left(\frac{2\sigma_A E_C E}{a}\right),
$$

and for centric reflections

$$
\frac{\partial \log L}{\partial E_C} = \frac{\sigma_A}{a}\Bigl(\langle E\, m(E)\rangle - \sigma_A E_C\Bigr)
$$

with

$$
m(E) = \tanh\!\left(\frac{\sigma_A E_C E}{a}\right).
$$

`posterior_moments` returns this closed form; the test suite checks it against
autograd of the quadrature $\log L$ to $10^{-10}$ (it is an identity on
frozen nodes). The same nodes give $\langle E\rangle$, $\langle E^2\rangle$,
the figure of merit $\langle E m\rangle / \langle E\rangle$ and, for
Student-$t$ noise, the scale-mixture posterior $\langle\lambda\rangle$ and
$\langle\log\lambda\rangle$.

## 3. The four maps (F units)

With $F = \sqrt{\varepsilon\Sigma}\,E$ and $D|F_c| = \sqrt{\varepsilon\Sigma}\,\sigma_A E_C$:

| name | coefficient | reads as |
|---|---|---|
| `difference` | $\sqrt{\varepsilon\Sigma}\,(\langle E m\rangle - \sigma_A E_C)\,e^{i\varphi_c}$ | $mF_o - DF_c$ with the posterior in place of $F_o$ |
| `model` | $\sqrt{\varepsilon\Sigma}\,(2\langle E m\rangle - \sigma_A E_C)\,e^{i\varphi_c}$; centric $\sqrt{\varepsilon\Sigma}\,\langle E m\rangle\,e^{i\varphi_c}$ | $2mF_o - DF_c$ |
| `gradient` | $\partial \log L / \partial F_c^{*}$ = score $/\sqrt{\varepsilon\Sigma}\; e^{i\varphi_c}$ | the Agarwal gradient map |
| `newton` | `gradient` $/\,(\max(\kappa,0) + \mu)$, $\kappa = -\partial^2 \log L/\partial|F_c|^2$ | diagonal (damped) Newton step |

`gradient` equals $-N_\text{work}\,$`d_target_d_f_calc` of the `ml_i` target
(the target is the mean NLL), and $\kappa$ equals $N_\text{work}\,$`curv_radial`;
both are asserted in tests. The gradient map is therefore the
information-weighted difference map,

$$
G_h = \frac{2\sigma_A}{a\sqrt{\varepsilon\Sigma}}\Bigl(\langle E m\rangle - \sigma_A E_C\Bigr)e^{i\varphi_c},
$$

and dividing by the curvature undoes that weighting. The damping
$\mu = $ `newton_damping` $\times$ median positive curvature (default 0.1) is a
Levenberg-style guard: reflections with vanishing or negative curvature would
otherwise be inflated without bound.

## 4. What the intensity posterior changes relative to $mF_o - DF_c$

For a well-measured reflection the posterior is a spike at $\sqrt{Z_o}$ and
`difference` reproduces $(m|F_o| - D|F_c|)e^{i\varphi_c}$ (median relative
deviation $6\times10^{-4}$ at $I/\sigma > 30$ in the tests). When $\sigma_I$ is
large compared to the prior width the posterior collapses onto the prior, the
prior score integrates to zero and the coefficient vanishes; in the Gaussian
limit this is the $2D/(v + \sigma_F^2)$ variance-inflated form. So the map does
not gain high-resolution signal, it loses high-resolution noise, which is why
it looks cleaner and slightly sharper than a conventional $mF_o - DF_c$ built
with $m$ from $\sigma_A$ alone.

For Student-$t$ noise the posterior additionally carries the robust weight

$$
w_h = \langle\lambda \mid Z_o\rangle \approx \frac{\nu + 1}{\nu + r_h^2},
$$

which multiplies the difference coefficient of a discordant reflection toward
zero. This is redescending: a wrongly measured reflection and a genuinely
missing feature both live in the tail. `robust_weight` is returned so the two
can be told apart, and the recommended comparison is the same map at
$\nu \to \infty$ (evaluate with `nu` omitted from the target spec).

## 5. Refining $\nu$

$\nu$ does not touch $F_c$, so it has no map component, but its derivative
follows from the Gamma mixture on the same nodes:

$$
\frac{\partial \log L}{\partial \nu} = \tfrac12\Bigl[\log\tfrac{\nu}{2} + 1 - \psi\!\left(\tfrac{\nu}{2}\right)\Bigr] + \tfrac12\Bigl\langle \log\lambda - \lambda\Bigr\rangle .
$$

`d_loglik_d_nu` (per reflection) and `d_loglik_d_nu_total` are returned; the
total agrees with central finite differences of `log_likelihood_t` to
$10^{-3}$ relative (per-reflection finite differences are noisy across
quadrature-branch switches, the analytic form is not). Refining $\nu$ jointly
with $\sigma_A$ and the model on the working set has a soft degeneracy toward
small $\nu$ and high $\sigma_A$ (heavier tails absorb model error as noise),
which makes maps quieter for the wrong reason; keep $\nu$ global, bounded away
from the Cauchy end, and preferably estimated with $\sigma_A$ on the free set.

## 6. Use from Phenix

```python
from phridge.client import Bridge
from phridge.contrib.intensity_ll.client import RemoteIntensityMaps

maps = RemoteIntensityMaps(
    Bridge("redis://gpu:6379/0"), i_obs, {"name": "ml_i", "nu": 6.0},
    alpha=sigma_a, beta=sigma_wilson, r_free_flags=flags.data(),
    maps={"newton_damping": 0.1, "include_free": True},
)
res = maps(f_calc)
res.difference, res.model, res.gradient, res.newton   # cctbx complex miller arrays
res.fom, res.robust_weight, res.curvature, res.f_post  # flex.double
res.d_loglik_d_nu_total                                 # float or None
```

`f_post` is $\langle F\rangle$, the model-conditioned robust French–Wilson
amplitude, for anyone who needs a column of numbers; it is not used in the
maps. Free reflections are included by default (maps are not a refinement
target); `include_free=False` zeroes them.

## 7. Files and tests

`maps.py` (posterior moments, coefficients), `ops.py` (`ml_i_maps` op, worker
impl), `client.py` (torch-free cctbx wrapper). `mli.py` gained
`quadrature_terms_normal`, which returns the nodes and log-terms behind
`log_likelihood_normal` (bit-identical results), and a window fix for
flat-topped centric integrands (mode at the origin with Laplace width larger
than the physical support; previously up to $10^{-2}$ in $\log L$, now
$2\times10^{-5}$). Tests: `tests/test_intensity_maps.py`.
## 8. Windowed omit coefficients (`ml_i_omit_windows`)

Optional post-scale feature (`PHRIDGE_OMIT_WINDOWS=1` / `--omit-windows`): for each
real-space window covering the ASU, compute reciprocal-space map coefficients
as if that window's atoms were absent, then **stitch** those maps in real space
(keep each window's density only inside its box / Voronoi cell) and FFT back to
one set of composite Fourier coefficients.

### Structure factors

$$
\Delta F_{h,w} = F_c^{\mathrm{atoms}\in w}
$$

via an occupancy-masked FFT (same engine as refinement). Then

$$
F^{\mathrm{omit,model}}_{h,w} = F_{\mathrm{model},h} - k_h\,\Delta F_{h,w}
$$

with solvent and scales of the **full** refined model held fixed (no per-window
mask recompute).

### Anisotropic Wilson normalization: exactly one anisotropy carrier is free

$\Sigma_W$ is fitted as a tensor, $\Sigma_0\exp(-\tfrac12\,\mathbf{s}^{\mathsf T} B\,\mathbf{s})$
with $\mathbf{s}=O^{-\mathsf T}\mathbf{h}$ the Cartesian reciprocal vector — **this is the
default** (`PHRIDGE_WILSON_MODEL=anisotropic`), because real data are anisotropic and a
scalar normalization is a modelling error rather than a conservative choice. The isotropic
form $\Sigma_0\exp(-\tfrac12 B_W s^2)$ remains available on request. See
[`wilson.py`](wilson.py) for the parameterization.

The one automatic exception is identifiability: six components need reflection directions
that span the sphere, so a set confined to a line, a plane or a narrow cone falls back to
the scalar and records why in `sigma_wilson_params["wilson_fallback"]`, rather than
reporting a tensor whose unconstrained directions are arbitrary.

**Design decision.** An anisotropic $\Sigma_W$ and `f_model`'s `k_anisotropic` are
*degenerate*: both absorb the same directional falloff, so fitting both yields a good
fit and two individually meaningless tensors. Exactly one may be free, and it must be
the normalization, because $\Sigma_W$ is the **prior** and three downstream quantities
are only interpretable if the prior describes the observations' directional falloff:

1. $\sigma_Z=\sigma_I/(\varepsilon\Sigma_W)$ and hence the reported `data%`, otherwise
   too high in weak directions and too low in strong ones;
2. the prior variance $\beta=\Sigma_W(1-\sigma_A^2)$, mis-priced the same way, which
   biases the per-reflection posterior weights and so the map coefficients
   *directionally*;
3. the per-shell $\sigma_A(s)$, a scalar, which otherwise absorbs the residual as
   "model error".

With the prior carrying it, `k_anisotropic` has nothing legitimate left to carry, so it
is constrained to isotropic and the constraint is logged. Concretely, both
`bulk_solvent_and_scale.anisotropic_scaling` and
`bulk_solvent_and_scale.minimization_b_cart` are set to `False` — clearing only the first
leaves the `b_cart` minimizer free to fit the tensor anyway. Because the default is now
anisotropic, this happens on every run. The guard measures the anisotropy *actually
applied* to $F_{\mathrm{calc}}$ after scaling and raises if both carriers are live — a
flag records the intent, not the outcome, and across mmtbx versions setting one is
best-effort.

**Centric normalization is already correct and needs no factor.** The Wilson mean is
$\varepsilon\Sigma$ for both parities; only the variance differs (1 acentric, 2
centric). The centric factor therefore belongs in the likelihood's centric branch and
*not* in $Z=I/(\varepsilon\Sigma)$. Verified numerically: the stage-1 NLL minimizes at
the true $\Sigma$ for pure-acentric and pure-centric sets alike, and the fitted tensor
does not move when centrics are excluded (`test_centrics_do_not_drive_the_tensor`). Had
the factor leaked into the normalization, a tensor fit would have absorbed the
acentric/centric imbalance into $B$.

**Gauge.** $\Sigma_0$ and $\mathrm{tr}\,B$ are partially degenerate, so reporting fixes
the convention: the eigen-decomposition, with $B_{\mathrm{iso}}=\mathrm{tr}B/3$ and the
comparable anisotropy $\Delta B=\lambda_{\max}-\lambda_{\min}$ separated. Raw $B$
components are basis-dependent and are not the primary output.

### Free $\beta$: the intercept is a parameter, not a constraint

In normalized units the Rice first moment is exact:

$$
E[Z_o \mid E_C] = \sigma_A^2 E_C^2 + \beta
$$

so within a shell $\sigma_A^2$ is the **slope** and $\beta$ the **intercept**. The classical
$\beta = 1-\sigma_A^2$ forces that line through $(1,1)$, which is exactly the assertion that
the Wilson normalization is correct. When it is not — residual anisotropy, an inadequate
solvent model, tNCS — the constrained fit can only reach the data by tilting the slope, and
the normalization error is **laundered into $\sigma_A$**. Measured on synthetic data with
$\beta$ inflated 1.5x at a true $\sigma_A=0.85$: the constrained fit returns $0.80$ and
reports $\sigma_A^2+\beta = 1.000$ by construction, so it cannot even signal the problem;
the free fit returns $0.856$ and reports $1.09$, which is the diagnostic
(`tests/contrib/test_free_beta.py`). Where the normalization is right the two agree, so
freeing $\beta$ costs nothing.

Both $Z_o$ and $E_C^2$ are divided by the same $\Sigma_W$, so the **slope is invariant** to
an error in $\Sigma_0$ and only the intercept scales. That is why $\sigma_A$ is recoverable
at all, and why $\sigma_A^2+\beta$ is the column to read.

**No monotonicity.** $\sigma_A$ is commonly depressed at low resolution where the solvent
model is poor and can dip mid-range (ice rings, detector artifacts). A cumulative-drop
parameterization can only fall, so it pushes such structure into neighbouring shells. It is
replaced by a **second-difference penalty on the logits**, which charges curvature and
leaves a straight trend free — a claim that the profile is smooth, which is defensible,
rather than that it never rises, which is not. The strengths are regularization and are
chosen on the tune set, never on the audit set.

**Exactness.** Freeing $\beta$ required **no change to the quadrature, target or
gradients**. The integrands use $(E_C,\sigma_A)$ only through the product $\sigma_A E_C$ and
through the prior variance $a = 1-\sigma_A^2$, so the substitution

$$
\sigma_A^{\text{eff}} = \sqrt{1-\beta}, \qquad
E_C^{\text{eff}} = \sigma_A E_C/\sqrt{1-\beta}
$$

gives $a=\beta$ while preserving the product, hence a Rice prior with
$E[E^2]=\sigma_A^2E_C^2+\beta$. Verified to machine precision for both parities. See
[`free_beta.py`](free_beta.py).

**Identifiability.** With $\beta$ free, $\sigma_A$ and an overall $F_c$ scale $k$ are exactly
degenerate — only $\sigma_A^2k^2$ enters the slope — so stage 2 refuses to refine a joint
scale rather than report one of infinitely many equally good splits.

**Where $\beta$ lands.** The fitted $\beta$ is not a diagnostic; it is the prior variance, so
it reaches the refinement target, the gradients, the map coefficients, the omit maps and the
Rice surrogate. It travels as `obs.beta_residual` (normalized units — for `ml_i` the `beta`
slot already holds $\Sigma_W$) and every consumer reads it through
`IntensityLogLikelihood.normalized`, which is the single place the reparameterization is
applied. An absent array means the classical $1-\sigma_A^2$, bit-for-bit.

Two chain rules matter. Autograd differentiates the reparameterization itself, so the
**target** gradient needs nothing. A **closed-form** score does:
`posterior_moments().score` is $\partial\log L/\partial E_C$ in whatever parameterization it
was handed, so the maps multiply it by $\mathrm{d}E_C^{\text{eff}}/\mathrm{d}E_C =
\sigma_A/\sqrt{1-\beta}$, and the surrogate — which must live in the true $t=E_C$ because
`amplitude_units` maps it to `ml_f` through $F=SE$ — scales its score by that factor and its
curvature by its square (the factor is independent of $E_C$, so there is no extra term).
Omitting it biases every map gradient by ~6% on the measured case: small, silent, and
checked against finite differences of the exact likelihood in
`test_map_gradient_matches_finite_differences_under_a_free_beta`.

Measured effect of the correctly-plumbed $\beta$ on the laundering case: NLL improves 0.025
nats/reflection, mean $|\partial\log L/\partial|F_c||$ moves 28%, and the mean figure of
merit **falls** from 0.758 to 0.700 — the right direction, because the true residual
variance exceeds $1-\sigma_A^2$ and the constrained prior was overconfident about phases.

### Residual-variance adjustment

Maps use Wilson $\Sigma$ in the `beta` slot and $\sigma_A$ in `alpha`. Residual
$\beta^{\mathrm{res}}=\Sigma(1-\sigma_A^2)$. For window $w$:

$$
\beta^{\mathrm{res}}_{h,w} = \Sigma_h\,(1-\sigma_{A,h}^2) + \sigma_{A,h}^2\,\Sigma^{\mathrm{omit}}_{h,w}
$$

$$
\sigma_{A,h,w} = \sigma_{A,h}\sqrt{\max\bigl(0,\, 1 - \Sigma^{\mathrm{omit}}_{h,w}/\Sigma_h\bigr)}
$$

$\Sigma^{\mathrm{omit}}$ is the B-weighted atomic scattering power of the
window (calibrated by a global $\kappa$ so omitting all atoms approaches the
Wilson prior). Student-$t$ $\nu$ is unchanged across windows.

### Artifact

Default: single MTZ ``{prefix}_omit_windows.mtz`` — Fourier coefficients of the
**stitched** composite omit map, with columns:

- ``FWT`` / ``PHWT`` — omit-model 2mFo−DFc analog
- ``DELFWT`` / ``PHDELWT`` — omit-model mFo−DFc analog

plus ``{prefix}_omit_windows.window_meta.json``. Open the MTZ in Coot/PyMOL like
any map-coefficient file.

Optional: ``PHRIDGE_OMIT_SAVE_NPZ=1`` keeps a diagnostic per-window ``.npz``
(reader: `phridge.contrib.intensity_ll.omit_windows.load_omit_windows`).
``PHRIDGE_OMIT_RESOLUTION_FACTOR`` (default ``0.25``) sets the FFT grid for
stitching.

### Limitation

Atoms were refined in the presence of the omitted region (phase-memory bias).
Do not treat density at the omit site as fully unbiased.

## 9. The S family: S_post and S_prior (reporting only)

Any R factor evaluated at a posterior point estimate (mode or mean) shrinks toward
$\sigma_A E_C$ as noise grows, so the number *improves* when the data get worse.
The integrated residual avoids that pathology:

$$
k_S = \frac{\sum_S \langle E\rangle E_C}{\sum_S E_C^2},\qquad
S_{\mathrm{post}} = \frac{\sum_S \langle |E - k_S E_C|\rangle}{\sum_S \langle E\rangle}
$$

Expectations use the same quadrature nodes as map coefficients / NLL
(`phridge.contrib.intensity_ll.rint`). Work and free each get their own $k_S$;
resolution shells **reuse the parent set's $k_S$**. $k_S$ is least squares on the
posterior means and converges to $\sigma_A$ in the no-data limit.

$S_{\mathrm{prior}}$ is the same pair under the prior only (`prior_only=True`),
implemented by evaluating the identical node machinery with $\sigma_Z = 10^6$
(flat likelihood) — the $\sigma_A$-implied no-data floor. Report the two as a
pair; the gap may be negative when $\sigma_A$ is conservative.

JSON / accessors: `s_post_work`, `s_post_free`, `s_post_all`, `s_prior_work`,
`s_prior_free`, `s_prior_all` (never labeled `r_work` / `r_free`). Direct
intensity R remains `r_intensity_*`.

### 9.0 Notation: why S, and never a bare S

These are **not** the crystallographic R factor. The functional is an expectation
under a probability distribution, and point-estimate variants of it are biased low
by posterior shrinkage. Named with the letter R they get pasted into R columns and
compared against deposited values no matter what the caption says — the field
already paid for that lesson with Rmerge / Rmeas / Rpim, and NMR deliberately
picked "Q-factor" for its R-like statistic. The defining sentence is: *the same
residual functional, evaluated under the posterior versus under the prior.*

The rules, in full:

1. `S_post` — expected residual under the per-reflection posterior. Work/free
   variants `S_post(work)` / `S_post(free)`; fields `s_post_work` / `s_post_free`.
2. `S_prior` — the same functional under the prior only, the $\sigma_A$-implied
   no-data floor. Fields `s_prior_work` / `s_prior_free`.
3. **S never appears bare.** Every user-visible occurrence carries its subscript,
   because bare capital S is the small-molecule goodness-of-fit
   (`_refine_ls_goodness_of_fit`) and lowercase $s$ is $\sin\theta/\lambda$, which
   appears throughout this package as $\sigma_A(s)$.
4. `s_vis` — the visible-numerator (plug-in) diagnostic, evaluating the residual at
   the posterior mean instead of integrating over it. **Internal**: never printed in
   the default report, kept on the stats object for debugging.
5. `rho2`, `xi`, `omega` keep their names — already non-R letters.
6. The only statistic still labeled "R" is the legacy French–Wilson amplitude R
   (plus the direct-intensity R, which is a genuine point-estimate R on intensities
   with no shrinkage). The FW R is the deliberate legacy bridge and fills the
   mandated `R VALUE` / `FREE R VALUE` fields in REMARK 3. Posterior mean and mode
   agreement statistics are demoted to a verbose block labeled
   `shrunken-amplitude agreement (biased low — diagnostic, not an R factor)`.

For readers coming from conventional refinement:
**`S_post(free)` plays the role conventionally played by R_free, with the
shrinkage pathology removed.**

Deprecated aliases (`s_post_work`, `s_prior_work`, `k_S_work`, …) survive as
read-only properties on `IntensityStatsReport` and emit a `DeprecationWarning`
naming the replacement. They will be removed in the next minor version; the
printed report and the worker payload use S names exclusively.

Neither S statistic is the legacy R functional, and neither must be compared
row-for-row against deposited R values.

### 9.1 Visible / latent split ($\rho^2$)

$S_{\mathrm{post}}$ is an $L_1$ quantity and admits no variance decomposition. Its
$L_2$ companion does, exactly:

$$
\sum_S \langle (E - k E_C)^2 \rangle
= \underbrace{\sum_S (\langle E\rangle - k E_C)^2}_{v_{\mathrm{vis}}}
+ \underbrace{\sum_S \operatorname{Var}(E)}_{v_{\mathrm{lat}}},
\qquad
\rho^2 = \frac{v_{\mathrm{vis}}}{v_{\mathrm{vis}} + v_{\mathrm{lat}}}
$$

$v_{\mathrm{vis}}$ is the part of the residual the posterior mean actually commits
to; $v_{\mathrm{lat}}$ is what stays inside the posterior. The reports print
$1-\rho^2$, the latent share, which rises monotonically as the data weaken.

**$\rho^2$ is descriptive, not a calibrated test.** In the weak-data limit the
posterior mean still carries the Rice Jacobian lift, so $v_{\mathrm{vis}}$ does not
go to zero even when the observations constrain nothing. Read $1-\rho^2$ as "how
much of the disagreement the model declines to commit to", never as a p-value.

JSON: `v_vis_{work,free,all}`, `v_lat_{work,free,all}`, `rho2_{work,free,all}`, plus
`rho2_work_bins` / `rho2_free_bins` per shell.

### 9.2 Score test ($\xi$, $\omega$) — opt-in

Set `PHRIDGE_SCORE_TEST=1` to enable. It is off by default because the reference
variance costs a dozen extra posterior solves per reflection.

The numerator is the difference-map coefficient itself,
$\Delta_h = \langle E m\rangle_{\mathrm{post}} - \sigma_A E_C$ — the same expression
`intensity_map_coefficients` uses, evaluated on the same nodes. The reference is its
variance under the predictive distribution of $Z_o$ at the claimed $\sigma_A$:

$$
\xi_S = \frac{\sum_S |\Delta_h|^2}{\sum_S \mathbb{E}_{\mathrm{model}}\!\left[|\Delta_h|^2\right]},
\qquad \omega = \frac{\xi_{\mathrm{free}}}{\xi_{\mathrm{work}}}
$$

**The reference variance must be computed by quadrature, never by Monte Carlo.**
It is evaluated by Gauss-Hermite integration on a rule moment-matched to the exact
predictive mean and variance of $Z_o$ (with $a = 1-\sigma_A^2$, $\langle I\rangle =
\sigma_A^2 E_C^2 + a$ and $\operatorname{Var}(I) = a^2 + 2a\sigma_A^2 E_C^2$ for
acentrics, twice that for centrics, plus $\sigma_Z^2$ of noise). A sampled reference
variance is inflated by Jensen's inequality; that inflation cancels in the ratio
$\omega$ but not in $\xi_{\mathrm{work}}$ or $\xi_{\mathrm{free}}$ separately, which
would leave both individually uninterpretable. Twelve nodes suffice — the value is
converged to better than $10^{-3}$ against a 32-node rule.

Reading the numbers:

- $\xi_{\mathrm{free}} \approx 1$ means the model explains the free data as well as
  it claims to. $\xi_{\mathrm{free}} > 1$ is model error.
- $1 - \xi_{\mathrm{work}}$ estimates the effective number of fitted parameters per
  work reflection.
- **$\omega$'s null value is not 1.** For $p$ effective parameters fitted on
  $N_{\mathrm{work}}$ reflections it is
  $(1 + p/N_{\mathrm{work}})/(1 - p/N_{\mathrm{work}})$. Compare $\omega$ against
  that, not against unity, or ordinary fitting will read as model error.

Per shell, $\xi_{\mathrm{free}}$ and $\omega$ are blanked below
`min_free_per_shell` (default 30) free reflections rather than reported as noise;
the counts stay visible so the blanks are self-explanatory.

JSON: `xi_{work,free,all}`, `omega`, and `xi_work_bins` / `xi_free_bins` /
`omega_bins`.

### 9.3 Work / free

Free-set values are the honest ones; work-set values are optimistically biased by
fitting. $R_{\mathrm{int,free}} - R_{\mathrm{int,work}}$ is twice the optimism, so
their midpoint estimates the true error budget — it is invariant under fitting even
when the two halves separate, which is what the perturbation test in
`tests/contrib/test_rint.py` checks.

## 10. Stein-corrected maps (`stein_difference`, `stein_full`)

The `difference` coefficient is a Tweedie posterior mean of the deviation from
the model term, and it shrinks: on average a true deviation is returned only in
part. With the deviation $\Delta$ in the model-phase frame and
$a = 1 - \sigma_A^2$, Stein's lemma for a complex Gaussian prior gives the
fraction returned,

$$
R = \mathbb{E}\left[c\,\overline{\Delta}\right] / \mathbb{E}|\Delta|^2
$$

which reduces, because only the component along the model phase survives the
average, to

$$
R = \mathbb{E}\left[c\,\mathrm{Re}\,\Delta\right] / a
$$

with $c = \langle E m\rangle - \sigma_A E_C$. In the error-free, noise-free limit
$R \to 1/2$ for acentric and $R \to 1$ for centric reflections, the factor of
Main (1979) and Read (1986); it falls with noise and with model error. The two
maps are

$$
C_\text{diff} = \sqrt{\varepsilon\Sigma}\; c / R \; e^{i\varphi_c}
$$

$$
C_\text{full} = D F_c + C_\text{diff}
$$

Their bias at any feature is zero in the prior-averaged sense: averaged over
structures consistent with the model and over the noise, features come back
at full height. The model term cancels in the error of the full map, so the
full map inherits this from the difference map with no $F_o$ involved.

**Per-shell estimate.** $R$ is estimated per resolution shell, separately for
acentric and centric reflections, by Monte Carlo: for every reflection a truth
is drawn from the $\sigma_A$ prior and an intensity from the target's own noise
model (normal or Student-$t$), and $c$ is evaluated on the same quadrature nodes
as the likelihood. Only $E_C$, $\sigma_A$, $\sigma_Z$ and centricity enter; the
observed intensities do not. Shells are equal-count bins in $d^{*2}$ (in
$\sigma_A$ when no resolution is passed). Centric reflections get more draws
(`stein_draws_centric`, default 32) because they are few; a centric class with
fewer than `stein_min_count` reflections in a shell uses the pooled centric
value. Shells with $R$ at or below `stein_min_response` get zero coefficients
and are counted in `stats["stein_n_unusable"]`; the per-shell table, with
Monte Carlo standard errors, is `stats["stein_shells"]`. The posterior's
warm-start cache is saved and restored around the simulation, so the real
data's Newton modes are untouched.

**Options** (`IntensityMapOptions`): `stein` (default on), `stein_shells` (20),
`stein_draws` (4), `stein_draws_centric` (32), `stein_seed`, `stein_min_count`
(50), `stein_min_response` ($10^{-3}$). The op returns `stein_difference`,
`stein_full` and `stein_response`; `IntensityModel.write_maps` writes them as
`FSTEIN` / `FSTEIN_DIFF` and `*_stein_full.ccp4` / `*_stein_diff.ccp4`.

**Data-based response.** Because $c$ is the posterior mean of $\mathrm{Re}\,\Delta$,
the tower property gives $\mathbb{E}[c\,\mathrm{Re}\,\Delta] = \mathbb{E}[c^2]$, so

$$
R_\text{score} = \mathbb{E}\left[c^{2}\right] / a
$$

and second-order Tweedie, with $\kappa_E = -\partial^2 \log L / \partial E_C^2$, gives

$$
R_\text{curv} = a\, \mathbb{E}[\kappa_E] / (4 \sigma_A^{2})
$$

for acentric reflections and $a\,\mathbb{E}[\kappa_E]/\sigma_A^2$ for centric ones. Both are
shell means over the observed reflections and are reported next to the simulated $R$
in `stats["stein_shells"]` (`R_score_*`, `R_curv_*` with standard errors). They agree
with the simulation when the model is right (tested on synthetic data); their
disagreement with each other is the information-matrix test of the $\sigma_A$ prior and
noise model, shell by shell. On the eleven deposited sets the curvature form matches the
simulation within 1–7% in every shell; the score form drifts in the outer shells.

**Assumptions.** $\sigma_A$ and $D$ are plug-in estimates (their uncertainty is
not propagated); the response is one value per shell, so within-shell
variation of $\sigma_Z$ is averaged; the prior is isotropic.

**Checks.** `tests/test_stein_maps.py`: limits $1/2$ and $1$; $R$ falls with noise
and model error; $c/R$ regresses on the true deviation with unit slope on
independent draws; Student-$t$ noise; pooling; the warm cache is left intact.
On deposited data, `examples/datasets/stein_ligand_benchmark.py`: omitted
ligands return at full height (recovery 0.97–1.11 against 0.82–0.96 for French–Wilson
2mFo − DFc), with the same peak-to-rms contrast as the French–Wilson difference map,
since a per-shell division rescales signal and noise alike.

## 11. Gauss–Markov coefficients (`gm_difference`, `gm_full`)

Along the model phase the Tweedie coefficient is treated as a linear response,
with slope $\beta$ ($2R$ acentric, $R$ centric) and residual variance $N$,

$$
c = \beta\, \mathrm{Re}\,\Delta + \varepsilon
$$

and the height of a template-shaped feature is estimated with minimum variance
subject to being unbiased. With template $f$ (the average atom, $\sqrt{\Sigma}$ up to a
constant) and $\kappa = 1/2$ acentric, $1$ centric, the weight on $c$ in F units is

$$
w = \beta / (N \Lambda)
$$

with the normalisation

$$
\Lambda = \sum \kappa \beta^{2} f^{2} / N \,\Big/ \sum f^{2}
$$

and the coefficients are $f\,w\,c$ (difference) and $f D F_c + f w c$ (full), so a
feature of template shape returns at full height. The per-shell Stein map is the
same construction with weight $1/(\kappa\beta)$ and no template.

$\beta$ and $N$ come from the Stein simulation, pooled in cells of shell ×
$E_C$ quantile × $\sigma_Z$ quantile (coarser for centrics; cells below
`stein_min_count` take their shell value). Two definitions of $N$ are offered:

* `gm_noise="measurement"`: the variance of $c$ with the truth held fixed,
  averaged over the prior, from pairs of independent noise draws on one truth.
  This is the Gauss–Markov definition of the derivation.
* `gm_noise="residual"` (default): the regression residual of $c$ on
  $\mathrm{Re}\,\Delta$, which adds the nonlinear part of the response.

`stats["gm_predicted_contrast_gain"]` is the ratio of predicted feature noise,
Stein over Gauss–Markov, counting $N$ only.

**What the deposited data show** (`examples/datasets/stein_ligand_benchmark.py`,
carbonic anhydrase II, ligand omitted, no refinement). The measurement-noise form
fails: the linear-response step does not hold for strong reflections, which then
carry most of the weight, and omitted acetazolamide returns at 1.44–1.47 with lower
contrast than any other map. The residual form behaves: through the common template
it raises difference-map peak/rms over the template-filtered Stein map by a factor
1.2–1.6. The template itself, however, costs about a third of the contrast of the
unfiltered maps, because the background of a difference map is model-error clutter
concentrated at low resolution, not white measurement noise. Net, the residual form
lands within about ±10% of the plain French–Wilson and Stein maps. The predicted gains
(2–3) count measurement noise only and overstate what is observed.

A contrast gain therefore needs the clutter in the weights: the variance of the other
deviations belongs in the denominator for detection of one feature. That is a different
estimand from the prior-averaged height of Section 2, in which those deviations are
signal; it is the detection problem of the Neyman–Pearson formulation.

## 12. Cross-fitted nuisance parameters and the held-out audit (`nuisance_cv.py`)

The deposited model was refined against the work reflections, so the nuisance
parameters are fitted on free reflections only. The free set is split into $K$ folds
(default 5), stratified by resolution shell and centricity; each fold is audited with
a posterior fitted on the other $K-1$, so every free reflection is audited once and none
is used twice.

**Posterior.** Per free reflection, $\log L$ is evaluated once on a grid in
$(\mathrm{logit}\,\sigma_A, \log \nu)$, with $\nu = \infty$ as the Gaussian member; a fold's
posterior is the sum over its training reflections, with flat priors in those
coordinates. Three modes: `gaussian` ($\nu = \infty$ only), `global` (one $\nu$ shared by all
shells, $\sigma_A$ marginalised per shell) and `per_shell`. The grid posterior is used as
it stands; no Laplace step is needed at the size of a free set.

**Integration.** Gauss–Hermite nodes in $\mathrm{logit}\,\sigma_A$ per shell and in
$\log \nu$, placed from the grid posterior's mean and standard deviation, plus a node at
$\nu = \infty$ carrying the Gaussian mass. Conditional on a node the prior is Gaussian, so
the Tweedie coefficient and both data-based response forms are computed node by node and
averaged with the node weights.

**Audit.** On the held-out fold, per shell, the score form and the curvature form of
the response (Section 10); their ratio is 1 under a correct model.

**Result on the eleven deposited sets** (`examples/datasets/nuisance_audit.py`, waters
omitted, acentric, mean of the three outer shells; inner shells are 0.97–1.00 in every
treatment):

| Treatment | score / curvature, outer |
|---|---|
| plug-in $\sigma_A$ (work + free), audited on work | 0.84 |
| plug-in $\sigma_A$, audited on free | 0.89 |
| Gaussian, cross-fitted point $\sigma_A$ | 0.88 |
| Gaussian, integrated $\sigma_A$ | 0.87 |
| Student-$t$, point $(\sigma_A, \nu)$ | 0.87 |
| Student-$t$, integrated $(\sigma_A, \nu)$ | 0.86 |
| Student-$t$, per-shell $\nu$ | 0.87 |

None of the treatments removes the outer-shell drift. The work/free difference shows
that overfitting accounts for part of it in some entries (3hs4: 0.80 on work, 1.00 on
free; 4hew: 0.70 and 0.86) and none in others (3ks3: 0.63 and 0.63). The posterior of
$\sigma_A$ is narrow (standard deviation 0.06–0.27 in logit units in the outer shells), so
integrating over it changes the ratio by at most 0.03; the cross-fitted $\sigma_A$ is close to
the plug-in. $\nu$ ranges from 3 (5yrk) to effectively Gaussian (1a6m, 6ekx), and the
Student-$t$ treatments move the ratio by at most 0.04, mostly away from 1.

Two further probes, outside the module: a per-shell $\sigma(I)$ multiplier fitted jointly
with $\sigma_A$ on the free folds prefers about 0.85 in the outer shells (the deposited
$\sigma$ inflated by about 15%) but moves the ratio by at most 0.06; and the ratio depends on
reflection direction only in 6ekx, whose outer shells are strongly anisotropic and whose
ratio follows the directional mean intensity (1.05 to 1.46). The remaining undershoot,
0.65–0.9 in most entries, is not explained by the noise model, the uncertainty in
$\sigma_A$ and $\nu$, or the $\sigma(I)$ scale. Candidates still open are within-shell heterogeneity of
the model error (local disorder, which an isotropic shell $\sigma_A$ averages over) and
anisotropic model error.

Tests (`tests/test_nuisance_cv.py`): folds partition the free set and never touch work
reflections; the $\sigma_A$ posterior narrows with more free reflections; well-specified
synthetic data give ratio 1 for all treatments; Student-$t$ synthetic data recover $\nu$, and
the $t$ audit is calibrated where the Gaussian one is not.

**Intensity-dependent error model** (`examples/datasets/error_model_probe.py`). With
$\sigma'^2 = k^2\sigma^2 + (b I)^2$, the SdFac/SdAdd form, fitted with $\sigma_A$ on the free
folds, once for all shells or per shell, the outer-shell audit moves from a mean of 0.88
(deposited $\sigma$) to 0.83 (global) and 0.84 (per shell). Seven entries prefer $b \approx 0$ in
the outer shells and $k$ between 0.55 and 1.2. Three prefer a large intensity term:
6ekx ($b \approx 0.5$, audit 1.19 to 0.95–1.00, the anisotropic case), and 5eh5 and 5yrk
($b = 0.3$–0.5, audit 0.86 to 0.75 and 1.00 to 0.74). Where the likelihood takes the extra
variance for strong reflections, it absorbs model misfit rather than measurement error,
as $\nu$ did: the audit gets worse. The deposited $\sigma(I)$ is not the source of the drift.

**Unrefined model** (`examples/datasets/apo_mr_screen.py`). The apo model 3ks3, isotropic at
the Wilson B and never refined against the target data, placed into four ligand-bound
CA II datasets ($\sigma_A$ 0.67–0.84): the outer-shell score/curvature is 1.07–1.18 in three
and 0.86 in the fourth (4hew, 1.7 Å), while 3ks3 against its own data keeps 0.75. The
undershoot thus goes with a model refined against the same data, and it shows on the
free reflections, which fits a systematic imprint of the refinement target (amplitudes
or $F^2$ rather than the intensity likelihood) better than overfitting. A direct test is to
refine one deposited model against the intensity likelihood and against amplitudes and
audit both.

## 13. Maximum-entropy unmodelled density (`maxent.py`), first version

The density missing from the model is a non-negative field $\rho$ on the unit-cell grid,
added to the model's structure factors with the model's overall scale $k$; its structure
factors $F_\rho$ are those of the space-group average of $\rho$ (checked against cctbx to
$2\times 10^{-6}$). The objective is

$$
J(\rho) = \mathrm{NLL}_\text{work}\left(F_\text{model} + k F_\rho\right) + \alpha \sum_x \left[\rho \log(\rho/m) - \rho + m\right] \Delta V
$$

with the intensity likelihood at the current $\sigma_A$ and the prejudice $m$ a shell around the
model blurred at the Wilson B; $\rho = e^{u}$, bounded at 10 e/Å³, by L-BFGS; $\alpha$ by the
free-set likelihood. A synthetic test recovers a missing atom above the 99th percentile of
the shell.

On the CA II apo-into-ligand setup (`examples/datasets/maxent_screen.py`) this version
detects ligand and water atoms less often than the French–Wilson or Stein difference
maps at a 1% false-positive rate (ligands 0.33–0.73 against 0.67–1.00), and used as the
prior mean of the Stein construction, cross-fitted on halves of the reflections, it leaves
heights and detection unchanged. The free-set likelihood gain is small (−4 to −127 nats) and
absent for the control. Fixed $\sigma_A$ lets the model-error variance absorb what the density
should explain, and a one-level shell prejudice spreads density over the whole shell. The
changes to try are a joint refit of $\sigma_A$ with $\rho$ and the local-B prejudice of
Section 8.7.

## 14. Twinned data: pair likelihood, Tweedie for both mates, 2×2 Stein (`twin.py`)

For a merohedral twin with fraction $a$, a reflection $h$ and its twin mate $h'$ are observed
together. In normalized units, with $J = (|E_h|^2, |E_{h'}|^2)$ and $w$ the ratio of
$\epsilon\Sigma$ between the mates,

$$
y = W J + e, \quad e \sim N(0, C)
$$

$$
W = \begin{pmatrix} 1-a & a w \\ a/w & 1-a \end{pmatrix}
$$

and each mate keeps its own $\sigma_A$ prior. The pair likelihood is a two-dimensional
integral over $(J_1, J_2)$. In polar amplitude coordinates $A_1 = r\cos t$, $A_2 = r\sin t$,
$u = r^2$:

$$
dJ_1\, dJ_2 = 2\sqrt{J_1 J_2}\, du\, dt
$$

The $\sqrt{J_1 J_2}$ factor cancels the centric $1/\sqrt{J}$ prior singularity, so the
integrand is bounded on the quarter arc $t \in [0, \pi/2]$. At fixed $t$ the forward model is
linear in $u$, so the likelihood in $u$ is an exact Gaussian; Gauss–Legendre nodes sit on
its window. The $t$ window comes from a dense profile scan, and Gauss–Legendre nodes follow;
weak data or $a \to 1/2$ open it to the whole arc. Against a dense brute-force trapezoid
over 90 pairs ($a$ from 0 to 0.5, $I/\sigma$ 0.3–30, centric and acentric, diagonal and
correlated $C$) the log-likelihood agrees to $2\times10^{-5}$ and the coefficients to
$3\times10^{-6}$. Cost is under a millisecond per pair.

The coefficient for each mate is the posterior mean of its model-phase component, the
Fisher identity on the same nodes:

$$
c_j = E[m(J_j) \mid y] - \sigma_A E_{C,j}
$$

The Stein response is a matrix per shell, estimated by simulation from the same prior and
noise model, and symmetrised because the mates are exchangeable:

$$
R_{jk} = E[c_j \, \mathrm{Re}\,\Delta_k] / v_k
$$

$$
\hat c = R^{-1} c
$$

With $a = 0$ this is the single-crystal response. Its sum eigenvalue barely moves with $a$;
its difference eigenvalue falls toward zero as $a \to 1/2$, which is the statement that the data
stop separating the mates. An eigenvalue floor (0.05) keeps the inverse finite and is
reported. Self-twinned reflections use the 1-D quadrature and a scalar response. $\sigma_A$ per
shell maximises the pair likelihood on a logit grid.

No detwinning step enters. Proportional detwinning, the model-partition rule behind
twinned 2mFo−DFc maps, splits each observation by the model's share, so an omitted
feature is partitioned as if absent.

**Synthetic test** (`examples/datasets/twin_screen.py`). A host in a point group below its
lattice symmetry (6ql8, P4₃, twin law $k,h,-l$), not refined as twinned, is twinned in index
space. Each twinned observation also gets its own independent error, the size of a twinned
measurement's error, because the transform of measured data alone is invertible and loses
nothing. The ligand (40 atoms) is omitted and waters are kept. All twinned families share the
$\sigma_A$ from the pair likelihood. Recovery is relative to an Fcalc map of the complete model.

| $a$ | twin Stein full / diff | algebraic + FW | proportional + FW | naive FW | min $R_\text{diff}$ |
|---|---|---|---|---|---|
| 0 | 1.14 / 1.15 | 0.94 / 0.50 | 0.94 / 0.50 | 0.94 / 0.50 | 0.19 |
| 0.1 | 1.13 / 1.15 | 0.94 / 0.50 | 0.82 / 0.44 | 0.85 / 0.46 | 0.17 |
| 0.2 | 1.13 / 1.15 | 0.94 / 0.50 | 0.74 / 0.40 | 0.78 / 0.42 | 0.16 |
| 0.3 | 1.13 / 1.14 | 0.93 / 0.49 | 0.67 / 0.36 | 0.72 / 0.39 | 0.13 |
| 0.4 | 1.12 / 1.14 | 0.89 / 0.47 | 0.61 / 0.33 | 0.66 / 0.36 | 0.07 |
| 0.45 | 1.13 / 1.14 | 0.83 / 0.44 | 0.58 / 0.31 | 0.63 / 0.34 | 0.04 |

Untwinned data give 1.13 / 1.15 (Stein) and 0.96 / 0.51 (French–Wilson). The twinned Stein
heights do not move with $a$. Proportional detwinning loses height in proportion to $a$, as
model bias predicts. Algebraic detwinning holds height until noise amplification by
$1/(1-2a)$ sets in. $\sigma_A$ from the pair likelihood stays at 0.93–0.96 per shell for every $a$
(untwinned fit 0.94). Peak/rms of the difference maps at $a = 0.45$ is 6.4 (twin Stein),
5.0 (algebraic), 6.4 (proportional) and 3.4 (naive). The correlation of the full map with
the untwinned Stein map is highest for proportional detwinning at $a = 0.45$ (0.958 against
0.915): a model-biased map correlates with the target through the model.

The replicate on 3r04 (P6₅, twin law $h,-h-k,-l$, 26-atom ligand at partial height in
the deposited data: untwinned Stein 0.86 / 0.87, French–Wilson 0.73 / 0.39) gives the same pattern:

| $a$ | twin Stein full / diff | algebraic + FW | proportional + FW | naive FW | min $R_\text{diff}$ |
|---|---|---|---|---|---|
| 0 | 0.84 / 0.86 | 0.73 / 0.39 | 0.73 / 0.39 | 0.73 / 0.39 | 0.15 |
| 0.1 | 0.84 / 0.86 | 0.73 / 0.39 | 0.63 / 0.34 | 0.67 / 0.35 | 0.15 |
| 0.2 | 0.84 / 0.86 | 0.72 / 0.38 | 0.57 / 0.30 | 0.62 / 0.33 | 0.14 |
| 0.3 | 0.84 / 0.86 | 0.72 / 0.38 | 0.51 / 0.27 | 0.58 / 0.31 | 0.11 |
| 0.4 | 0.84 / 0.86 | 0.70 / 0.37 | 0.46 / 0.25 | 0.54 / 0.29 | 0.06 |
| 0.45 | 0.84 / 0.85 | 0.68 / 0.36 | 0.43 / 0.23 | 0.52 / 0.28 | 0.03 |

Difference-map peak/rms at $a = 0.45$: 6.3 (twin Stein), 6.0 (algebraic), 5.5
(proportional), 3.3 (naive).

**$\sigma_A$ on the free set.** The tables above use $\sigma_A$ fitted on all pairs. The default is
now a twin-consistent free set (a pair is free if either mate is), 10 shells, interpolated
in logit $\sigma_A$ over $d^{*2}$. On 6ql8 at $a = 0.3$ the free and all-pair fits agree (mean 0.936
both) and the ligand recovery moves from 1.13 to 1.11. With flags inherited from an
untwinned refinement the work mate of a free reflection was seen by the model, so this
set is slightly optimistic; a refinement against twinned data would flag whole pairs.

**Incomplete pairs.** When the mate is unmeasured there is one observation and two
unknowns:

$$
y_1 = (1-a) J_1 + a w J_2 + e_1
$$

The unmeasured mate's intensity is a nuisance integrated over its own $\sigma_A$ prior. Its
$F_\text{model}$ comes from the model at its index: the measured set is extended with the
unmeasured mates, and F_calc and F_mask are computed there with the current scale and
bulk solvent. The likelihood is the same two-dimensional integral with a 1×2 forward
model. At fixed angle it is still Gaussian in $u$; the angular profile is flat, so the
window is the whole arc and the prior sets the split. Against brute force the
log-likelihood agrees to $3\times10^{-5}$.

The response for incomplete pairs is a full 2×2 per shell, ordered (measured,
unmeasured). Its smaller singular value is small (0.02–0.06 on 6ql8 at $a = 0.3$), so the
joint inverse amplifies noise into the measured member. The default divides the measured
member by its own diagonal response,

$$
\hat c_k = c_k / R_{kk}
$$

which is unbiased for its own deviation and leaks the mate's deviation with zero mean. The
joint inverse is kept for the unmeasured mate's coefficient, which is mostly prior.

**Gradients.** The likelihood depends on $F_\text{model}$ only through $|F_\text{model}|$, and
the Fisher identity on the Rice prior gives the score as a multiple of the Tweedie
coefficient:

$$
\partial \log L / \partial E_C = 2 \sigma_A c / (1 - \sigma_A^2)
$$

for acentrics, and half that for centrics. The twinned target (the mean of $-\log L$ per
observation over work units, with a twin-consistent free set) therefore has its gradient
with respect to complex $F_\text{model}$ from the same quadrature, unmeasured mates
included, since their $F_\text{model}$ enters the measured member's likelihood. It matches
central differences to $10^{-4}$. Through the structure-factor engine it reaches atomic
coordinates. On 6ql8 the Cartesian site gradients agree with double-precision finite
differences to $5\times10^{-3}$ (relative), which is the engine's single precision
(`examples/datasets/twin_gradient_check.py`). That is a refinement target against
twinned intensities.

With 30% of pairs losing one observation (6ql8, $a = 0.3$), the ligand recovery and
difference-map peak/rms are 1.09 / 7.3 for twin Stein (joint inverse: 1.02 / 6.4),
0.89 / 7.0 for algebraic + FW (which cannot use incomplete pairs), 0.65 / 6.7 for
proportional and 0.69 / 4.6 for naive.

Open points: a real twinned entry (twin fraction then fitted with $\sigma_A$; eleven deposited twinned entries with intensities are now listed in `examples/datasets/README.md`); bulk solvent and scale taken from the untwinned data in
the synthetic test.
