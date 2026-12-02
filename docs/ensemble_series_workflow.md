# Ensemble series workflow for N ground-state datasets

A set of $N$ datasets from one ground state is described by a single common model, a shared series basis, and per-crystal coefficients and nuisance parameters. The basis is learned once from the ensemble and then frozen. Coefficients and nuisance parameters stay free for every new dataset. Every choice that could favour the data being tested is made by cross-fitting.

## 1. Inputs

- $N$ ground-state datasets: intensities $I_{nh}$ with errors $\sigma_{I,nh}$.
- One common model with a fixed bulk-solvent mask. It supplies the phase $\varphi_h$, the model amplitude $e_{c,h}$ and $F^{\text{mask}}_h$.
- One reflection set and one Wilson normalisation $\Sigma_s$ per resolution shell $s$.

## 2. Model

The amplitude of crystal $n$ along the model phase:

$$x_{nh} = z_h + \mathbf t_h^{\mathsf T} \mathbf a_n$$

The observation:

$$E_{nh} \sim \mathcal{CN}\left(D_{nh}\, x_{nh}\, e^{i\varphi_h},\ \beta_{n,s}\right)$$

$$Z_{nh} \sim \mathcal N\left(|E_{nh}|^2,\ \sigma_{Z,nh}^2\right)$$

Here $Z_{nh}$ is the intensity normalised with the crystal's scale (see the nuisance parameters below), and $D_{nh}$ combines $D_{n,s}$ with the crystal's anisotropy. Each cell contributes the single-crystal Rice likelihood $\ell_{nh}(x_{nh})$.

**Basis (shared, learned once, then frozen).** The common mean $z_h$ and the $K_{\max}$ basis vectors $\mathbf t_h$, with

$$z_h \sim \mathcal N\left(\sigma_g e_{c,h},\ v_{z,h}\right)$$

$$\mathbf t_h \sim \mathcal N\left(\mathbf 0,\ \mathbf I\right)$$

**Coefficients (per crystal, random effects).**

$$\mathbf a_n \sim \mathcal N\left(\mathbf 0,\ \boldsymbol\Psi_a\right)$$

$$\boldsymbol\Psi_a = \operatorname{diag}\left(\psi_1, \dots, \psi_{K_{\max}}\right)$$

Each $\psi_k$ is fitted by empirical Bayes. A term the data do not support is driven to $\psi_k \to 0$ (automatic relevance), so the effective rank is estimated rather than chosen. The scale of the series lives in $\boldsymbol\Psi_a$; the basis vectors have unit prior variance.

**Nuisance parameters (per crystal).**

$$\boldsymbol\psi_n = \left(k_n,\ \mathbf B_n,\ k^{\text{sol}}_n,\ B^{\text{sol}}_n,\ D_{n,s},\ \beta_{n,s}\right)$$

These are the overall scale, the Laue-symmetric anisotropic $B$, the bulk solvent, and $D$ and $\sigma_A = D/\sqrt{D^2 + \beta}$ per shell. How they are fitted is the subject of the ablation (Section 6).

## 3. Ensemble fit

The coefficients are integrated out. The marginal likelihood of crystal $n$ is

$$p(\mathbf Z_n \mid \boldsymbol\psi_n) = \int \prod_h \exp \ell_{nh}\left(z_h + \mathbf t_h^{\mathsf T}\mathbf a\right)\ \mathcal N\left(\mathbf a;\ \mathbf 0,\ \boldsymbol\Psi_a\right) \mathrm d\mathbf a$$

It is evaluated by a Laplace approximation in the $K_{\max}$ dimensions of $\mathbf a$. The fit alternates:

1. Per crystal, a Laplace step for $\mathbf a_n$, giving its posterior mean $\hat{\mathbf a}_n$ and covariance $\mathbf V_n$.
2. Per reflection, a Newton step for $(z_h, \mathbf t_h)$, with each $\mathbf a_n$ entering through its posterior ($\hat{\mathbf a}_n$ and $\mathbf V_n$).
3. The empirical-Bayes update for the coefficient variances:

$$\psi_k = N^{-1} \sum_n \left(\hat a_{nk}^2 + V_{n,kk}\right)$$

4. The nuisance update, according to the arm in Section 6.

Convergence is declared on the change of the marginal log-likelihood, which is logged at every step together with the gradient norms.

## 4. Cross-fitting

| Choice | Data it is judged on |
|---|---|
| Effective rank (which $\psi_k$ survive) | Held-out observations, several random partitions |
| Basis ensemble (Section 5) | Folds and bootstrap resamples of crystals |
| Null distribution of any test | Each ground-state crystal scored against a basis fitted without it |
| A crystal's own $\boldsymbol\psi$ and $\mathbf a$ in a test | One half of its reflections; the test uses the other half, or a score test at the null |

## 5. Basis ensemble and correlations between reflections

**Ensemble.** The fit is repeated on $B$ resamples of the crystals (folds and bootstrap). Each fitted basis $\mathbf T_b$ is rotated onto the reference by Procrustes, $\tilde{\mathbf T}_b = \mathbf T_b \mathbf R_b$, because the basis is defined only up to a rotation. The spread of the aligned bases is summarised by a mean $\bar{\mathbf T}$ and a few shared wobble modes $\mathbf W$, a matrix with one row per reflection, from the principal components of $\tilde{\mathbf T}_b - \bar{\mathbf T}$. Together with the per-reflection Laplace term this is a low-rank Gaussian over the basis, the practical form of a matrix-normal distribution.

**Correlated likelihood.** The wobble enters as a second set of random effects with known loadings:

$$x_{nh} = z_h + \bar{\mathbf t}_h^{\mathsf T} \mathbf a_n + \mathbf w_h^{\mathsf T} \mathbf b_n$$

$$\mathbf b_n \sim \mathcal N\left(\mathbf 0,\ \mathbf I\right)$$

Integrating out $\mathbf a_n$ and $\mathbf b_n$ couples the reflections of one crystal. In the Gaussian limit the covariance across reflections is

$$\operatorname{Cov}\left(\mathbf x_n\right) = \bar{\mathbf T} \boldsymbol\Psi_a \bar{\mathbf T}^{\mathsf T} + \mathbf W \mathbf W^{\mathsf T} + \operatorname{diag}\left(\mathbf c_h^{\mathsf T}\boldsymbol\Sigma_h\mathbf c_h\right)$$

- The first term is physical: patterns in which reflections move together from crystal to crystal, learned from the ensemble.
- The second term is the cost of having only $N$ crystals.
- The third term is the per-reflection posterior uncertainty, where $\mathbf c_h = (1, \hat{\mathbf a}_n)$ and $\boldsymbol\Sigma_h$ is the Laplace covariance of $(z_h, \mathbf t_h)$.

The rank is small, so all computations stay per reflection plus a small dense solve (Woodbury identity). With the Rice likelihood the integral is done by Laplace over $(\mathbf a_n, \mathbf b_n)$, not in closed form.

## 6. Nuisance ablation

| Arm | Nuisance handling |
|---|---|
| A0 | $k$, $\mathbf B$ and solvent fitted against the atomic model and frozen; $D$, $\beta$ in the series (current) |
| A1 | $k$, $\mathbf B$ and solvent refitted against each crystal's series prediction $\hat x_{nh}$, alternating with the series fit |
| A2 | All nuisance in one likelihood, with offsets parameterised to leave $\mathrm E|x|$ unchanged |
| A3 | A1, with the nuisance parameters also random effects across the ensemble |

Each arm is scored, by cross-fitting, on:

1. Free-crystal predictive log-likelihood on split halves.
2. Held-out observations.
3. Basis stability: Procrustes distance between bases fitted on different crystal folds.
4. Nuisance leakage: correlation of $\hat{\mathbf a}_n$ with the nuisance parameters.
5. Null calibration: the fraction of ground-state crystals whose site test exceeds the nominal threshold.
6. For the hits: likelihood ratios and occupancy estimates.

## 7. A new dataset

With the basis, $\boldsymbol\Psi_a$ and $\mathbf W$ frozen:

1. Fit $\boldsymbol\psi_{\text{new}}$ as in the winning arm.
2. Compute the posterior of $\mathbf a_{\text{new}}$ under the prior $\mathcal N(\mathbf 0, \boldsymbol\Psi_a)$.
3. **Coefficient test:**

$$d^2 = \hat{\mathbf a}_{\text{new}}^{\mathsf T}\left(\boldsymbol\Psi_a + \mathbf V_{\text{new}}\right)^{-1}\hat{\mathbf a}_{\text{new}}$$

   It is calibrated against the same quantity for held-out ground-state crystals. It flags a dataset outside the ground-state family.
4. **Residual test:** the whitened score energy, under the correlated background, compared with held-out ground-state crystals. It flags anything the basis cannot explain.
5. **Site test:** the log-likelihood gain of one site column $\delta_h$ against the correlated background. A site signal that resembles a known ensemble mode is discounted; a new pattern is not. Two versions:
   - with a ligand pose;
   - displacement only, either at a single site or scanned over the protein surface with a family-wise null.

## 8. Order of work

1. Random-effects coefficients with automatic relevance; this replaces the choice of $K$.
2. Nuisance ablation, arms A0 to A3, on top of it.
3. Basis ensemble, wobble modes and the correlated likelihood.
4. Detection rerun: coefficient, residual and site tests for the 12 hits, against cross-fitted nulls.

## 9. Limits

- Amplitudes are modelled along the model phase only. Shared changes out of phase with the model enter the per-crystal noise $\beta$.
- The correlations are those that vary across crystals. Model error common to every crystal stays in $z_h$.
- The correlated likelihood is a Laplace approximation over the random effects, not an exact marginal.

## 10. Results, step 1 (Mac1, 34 ground-state crystals, 2.5 Å, arm A0)

**Relevance prior.**
- On simulated data with two planted terms and $K_{\max} = 5$, the planted subspace is recovered (principal cosines above 0.99), and the two planted terms carry 85% of the series variance.
- The unsupported columns are not pruned to zero. They absorb per-crystal noise ($\beta$ is underestimated), because the basis is a point estimate.
- The rank is therefore judged on held-out data.

**Held-out observations** (10% held out, two partitions). Gain in log-likelihood per held-out observation over $K = 0$:

| Model | Partition 1 | Partition 2 |
|---|---|---|
| Fixed coefficients, $K = 3$ | +0.168 | +0.175 |
| Random coefficients, $K = 3$ | +0.163 | +0.159 |
| Random coefficients, $K_{\max} = 8$ | +0.094 | +0.109 |

$K_{\max} = 8$ overfits. With about 10,000 reflections per crystal, the coefficient prior hardly matters for crystals inside the fit.

**Free crystals** (same six folds and reflection halves as the fixed-coefficient run). Gain per observation over $K = 0$:

- Random coefficients, $K = 3$: median $+0.201$, 33 of 34 crystals improve.
- Fixed coefficients, $K = 3$: median $+0.200$, 33 of 34.
- Difference between them: median $-0.013$.

**Conclusion.** Random coefficients with $K = 3$ predict as well as fixed coefficients and supply the ensemble Gaussian $\mathcal N(\mathbf 0, \boldsymbol\Psi_a)$ needed for the coefficient test. The full fit with $K_{\max} = 8$ contains the fixed $K = 3$ subspace (cosines 0.98, 0.94, 0.91).

## 11. Results, steps 3–4 (Mac1, 12 hits, 34 ground-state nulls, 2.5 Å, arm A0, K = 3)

**Basis ensemble.**
- Six crystal-fold refits of the common mean give four wobble modes (90% of the spread), 0.013 rms per reflection after the delete-d jackknife scale (0.913).
- The modes enter each crystal fit as unit-prior random effects, so the likelihood of one crystal is correlated across reflections.
- Each ground-state crystal is tested against the fold fit that left it out; each hit against the full fit.

**Optimisation footing of the site test.**
- The per-crystal objective (D, β per shell, coefficients, wobble) has several local optima.
- A site fit started from the q = 0 fit can reach a better basin of these nuisance parameters, giving the same large LR at every site with q ≈ 0 (up to 322 for one ground-state crystal).
- Fix: after each site fit, refit q = 0 from its parameters; the baseline is the best q = 0 objective over all starts, and site fits below it are restarted from the baseline. The LR is then the gain from q alone.
- With this protocol the four affected crystals drop from LR 30–322 to at most 1.9. The hits are unchanged (baseline gain ≤ 1.3).

**Null distributions (34 crystals).**
- Coefficient statistic: median 1.47, 95th percentile 5.72, maximum 9.48.
- Split-half predictive log likelihood per observation: median 2.18, minimum 1.73.
- Site LR over 12 sites × 34 crystals: median 0, 95th percentile 1.9, maximum 6.9.

**Hits.**

| Hit | Deposited occupancy | Coefficient d² (p) | Split-half (nulls below) | Site LR | q̂ |
|---|---|---|---|---|---|
| P0598 | 0.26 | 14.8 (0.03) | 1.37 (0) | 525 | 0.092 |
| P0610 | 0.60 | 42.3 (0.03) | 0.30 (0) | 480 | 0.270 |
| P0639 | 0.05 | 0.9 (0.80) | 1.99 (10) | 405 | 0.043 |
| P1864 | 0.12 | 1.9 (0.31) | 1.96 (8) | 205 | 0.030 |
| P1913 | 0.14 | 3.3 (0.11) | 1.90 (7) | 565 | 0.058 |
| P1927 | 0.38 | 26.3 (0.03) | 0.87 (0) | 463 | 0.146 |
| P2059 | 0.14 | 4.1 (0.11) | 1.80 (1) | 275 | 0.053 |
| P2117 | 0.20 | 6.0 (0.09) | 1.41 (0) | 729 | 0.086 |
| P2188 | 0.20 | 17.5 (0.03) | 1.44 (0) | 381 | 0.066 |
| P2219 | 0.24 | 12.4 (0.03) | 1.08 (0) | 567 | 0.105 |
| P2221 | 0.32 | 8.1 (0.06) | 0.76 (0) | 780 | 0.161 |
| P2285 | 0.18 | 7.7 (0.09) | 1.49 (0) | 296 | 0.067 |

**Conclusions.**
- Site test: every hit exceeds the largest null LR (6.9) by a factor of 30 or more, including the 5% occupancy ligand.
- q̂ tracks deposited occupancy (Spearman 0.96) at about 0.40 of it.
- Whole-crystal tests flag the high-occupancy hits (d² p = 0.03, split-half below every null for 8 of 12) and miss the low-occupancy ones (P0639, P1864, P1913).
- Without a site hypothesis, the split-half test is the stronger of the two global tests.
- The null coefficient statistics were computed from the q = 0 fit before the restart protocol and may shift for the four affected crystals.

## 12. Blind site scan (no pose, no site hypothesis)

**Score map.** Each crystal is fitted once at q = 0 (series coefficients and wobble). The per-reflection score of that fit, back-transformed, gives a real-space map $w_n(\mathbf x)$. The Rao score for replacing the model density inside a sphere of radius $r$ at $\mathbf x_0$ by flat ligand-like density $\bar\rho$ is one convolution:

$$S_n(\mathbf x_0) = \sum_{\mathbf x} k_r(\mathbf x - \mathbf x_0)\, w_n(\mathbf x)\, P(\mathbf x)\, [\bar\rho - \Psi_n(\mathbf x)]$$

Here $P$ excludes protein atoms, $\Psi_n$ is the crystal's model map, and $\bar\rho$ is the mean density inside the masks of the 12 deposited ligands at 2.5 Å.

**Normalisation.**
- Voxel: standardise with the 34 ground-state crystals (each scored against the fold fit that left it out; leave one out for those crystals).
- Self: divide by the crystal's own robust spread over the search region (1.8–6 Å from the protein).
- The self step is needed because an unmodelled ligand raises β in the q = 0 fit and shrinks the whole score map. Under voxel normalisation alone the high-occupancy hits score lowest (P0610: Z = 2.2).

**Search correction.** The null is the maximum over the search region for each ground-state crystal.

**Results, r = 1.6 Å, self-normalised.**
- Null maxima: median 4.5, 95th percentile 5.3, maximum 5.6.
- In all 12 hits the highest peak lies on the deposited ligand, at Z = 9.8–17.5 (P0639 at 5% occupancy: 13.6).
- Scoring the hits against a fold fit instead of the full fit changes nothing.
- Second peaks in the hits reach 4.5–8.2. In 9 of 12 they are above the null maximum, mostly 5–9 Å from the ligand (the A129–A134 loop and the adenosine pocket), so they are probably ligand-induced rearrangements. Three lie about 30 Å away, near chain B (B29, B107, B138), and are candidates for a second, unmodelled copy.
- A 3.0 Å sphere also places the top peak on the ligand in every hit, with less margin.

## 13. Confirmation of blind-scan peaks with a generic blob

**Procedure.** For each crystal, the three strongest distinct peaks of the self-normalised score map (r = 1.6 Å; peaks within 4 Å of a stronger one, symmetry copies included, are suppressed) are tested with the joint site fit. The ligand density is replaced by flat density $\bar\rho$ in a 1.6 Å sphere with the protein excluded. q is fitted jointly with D, β, the coefficients and the wobble, with the equal-footing baseline of section 11. The null is the largest LR over the three peaks of each ground-state crystal, which includes the selection of the peaks.

**Null (34 crystals).** Largest LR per crystal: median 9.9, 95th percentile 16.5, maximum 19.2.

**Hits, strongest peak.**

| Hit | Deposited occupancy | Peak Z | LR | q̂ | Distance to ligand (Å) |
|---|---|---|---|---|---|
| P0598 | 0.26 | 14.2 | 147 | 0.24 | 0.3 |
| P0610 | 0.60 | 9.8 | 252 | 0.92 | 0.5 |
| P0639 | 0.05 | 13.6 | 162 | 0.13 | 0.6 |
| P1864 | 0.12 | 10.9 | 75 | 0.09 | 0.6 |
| P1913 | 0.14 | 14.6 | 141 | 0.14 | 0.5 |
| P1927 | 0.38 | 11.3 | 116 | 0.31 | 1.1 |
| P2059 | 0.14 | 12.0 | 157 | 0.16 | 0.2 |
| P2117 | 0.20 | 17.5 | 156 | 0.20 | 0.9 |
| P2188 | 0.20 | 12.6 | 156 | 0.21 | 0.4 |
| P2219 | 0.24 | 15.4 | 222 | 0.29 | 0.7 |
| P2221 | 0.32 | 15.3 | 231 | 0.42 | 0.4 |
| P2285 | 0.18 | 13.4 | 98 | 0.16 | 0.7 |

**Conclusions.**
- Every hit is found and confirmed without a ligand model: the lowest hit LR (75) is about four times the largest null LR (19.2).
- With the blob, q̂ is on the scale of the deposited occupancy (median ratio 1.04, Spearman 0.98). The blob density was set from the 12 ligands, so this calibration is partly built in. The pose-known fit gives about 0.4 times the deposited occupancy, which remains unexplained.
- Second and third peaks often lie on the same ligand (larger fragments span more than 4 Å).
- Peaks off the ligand that pass the null maximum lie 4.7–9.6 Å from it in P0610, P1927, P2188 and P2221 (q̂ 0.11–0.36), consistent with ligand-induced changes.
- One peak about 30 Å from the ligand, near chain B, passes the null maximum in P2059 (LR 24.9, q̂ 0.07). Two more pass the 95th percentile but not the maximum: P1913 (18.7) and P0639 (15.1, below the 95th percentile). P2059 is the candidate second binding site to inspect.
