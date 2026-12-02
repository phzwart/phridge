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
- One peak about 30 Å from the ligand, near chain B, passes the null maximum in P2059 (LR 24.9, q̂ 0.07). P1913 (18.7) passes the 95th percentile but not the maximum; P0639 (15.1) passes neither. P2059 is the candidate second binding site to inspect.

## 14. The series and the wobble in real space

**Maps of a term.** A term is a vector of real numbers on the reflection set, one per reflection, measured along the model phase. Its density is the synthesis with the model phase and the normalisation factor:

$$\tau_k(\mathbf x) = \mathcal F^{-1}\left[\sqrt{\psi_k}\, t_{hk}\, \sqrt{\varepsilon_h \Sigma_h}\, e^{i\varphi_h}\right](\mathbf x)$$

The factor $\sqrt{\psi_k}$ puts each term in units of its spread between crystals, so $\tau_k$ is the density change for a one-sd change of coefficient $k$. The common mean $\bar\rho$ is the same synthesis of $z_h$. Here $\varepsilon_h$ is the expected-intensity factor, $\Sigma_h$ the Wilson term and $\varphi_h$ the model phase. All maps share the units of the normalised map; over the protein $\bar\rho$ has a spread of 0.42.

**Estimation noise of a term.** The six crystal-fold refits each give a basis $T^{(b)}$. Each is aligned to the full basis by an orthogonal Procrustes rotation in the three-dimensional coefficient space. The aligned deviations, scaled by the delete-d jackknife factor, give replicate noise vectors:

$$\delta t^{(b)}_k = \sqrt{\frac{N-d}{d\,B}}\left(R^{(b)} t^{(b)} - \overline{R t}\right)_k$$

with N = 34 crystals, B = 6 folds and d = N/B. Any linear readout of a term, such as a map value or a fitted displacement, is applied to each replicate, and the sum of squares over replicates is its variance.

**Wobble.** The wobble modes W are the same jackknife deviations of the common mean z, not of the terms. Their summed map $\sqrt{\sum_j w_j(\mathbf x)^2}$ is 0.0044 over the protein and 0.0042 in the solvent (more than 4 Å from any atom). It is flat along both chains and nearly unrelated to the reference B-factors (Spearman 0.14). The wobble is the uncertainty of the common mean from 34 crystals, about 1% of the protein density spread, and has no structure.

**Series spread.** $\sqrt{\sum_k \tau_k(\mathbf x)^2}$ is about twice the wobble, 1.2 times larger over protein than over solvent, and peaks at chain B 98–107 and 129–134 and at the chain A N-terminus. It tracks the reference B-factors (Spearman 0.52).

**Null crystals.** The fitted wobble coefficients scatter with spread 0.72–0.94 against their unit prior. A value below 1 is expected after shrinkage.

## 15. Localisation of the terms

**Global part.** Each term is regressed on per-shell scale ($z_h$ times a shell indicator), per-shell anisotropic scale ($z_h$ times the centred squared direction cosine along c) and per-shell bulk solvent ($F^{\rm mask}_h$ along the model phase). These are the forms a per-crystal scale, B or $k_{\rm sol}$ would give. They explain 2–3% of each term, so the per-crystal D and scale have already absorbed them.

**Concentration.** With per-residue energies $e_r$ (mean squared map value at the residue's atoms), the effective number of residues is:

$$N_{\rm eff} = \frac{\left(\sum_r e_r\right)^2}{\sum_r e_r^2}$$

A term spread evenly over all 336 residues gives 336. The terms give 160–244; the wobble gives 294.

**Above the noise.** Residues whose term rms exceeds twice the jackknife noise:

| Term | rms protein / solvent | Noise (protein) | Residues above 2× noise | Share of term energy |
|---|---|---|---|---|
| 1 | 0.0057 / 0.0045 | 0.0034 | 42 | 25% |
| 2 | 0.0046 / 0.0036 | 0.0029 | 55 | 33% |
| 3 | 0.0042 / 0.0036 | 0.0027 | 72 | 49% |

- Term 1: B98–107 and scattered residues (A101, A160, B28, B168).
- Term 2: the chain B surface (B40–47, B68, B162–169, B130–133).
- Term 3: B129–133 (B133 at 5.7× noise), B99–106, A103–107, the chain A N-terminus (A3 at 5.1×) and B8.

**Identifiability.** The likelihood fixes only the span of the three terms and their covariance; any orthogonal rotation of $T$ with the inverse rotation of the coefficients fits equally well. The variance ordering picks one basis, which is poorly determined where variances are close. Readouts that do not depend on the rotation are preferred: the span, $\sum_k \tau_k^2$, and the per-residue motion of section 17.

## 16. From a density change to atomic displacements

**First-order density change.** If atom j moves by a small vector $\mathbf u_j$, the density changes by:

$$\Delta\rho(\mathbf x) = -\sum_j \mathbf u_j \cdot \nabla\rho_j(\mathbf x)$$

where $\rho_j$ is the density of atom j. A change of occupancy or scale adds a term proportional to $\rho_j$. For shifts of 0.01 Å at 2.5 Å resolution the second-order term is negligible.

**Readout used here.** Within 1.2 Å of each atom, the term map is fitted by least squares on the common-mean density and its gradient:

$$\tau_k(\mathbf x) \approx -\mathbf u_{jk}\cdot\nabla\bar\rho(\mathbf x) + c_{jk}\,\bar\rho(\mathbf x), \qquad |\mathbf x - \mathbf r_j| \le 1.2\ \text{Å}$$

$\mathbf u_{jk}$ is the displacement of atom j per sd of coefficient k, in Å, and $c_{jk}$ a local scale change. The fine maps use a grid of about 0.3 Å with trilinear interpolation at 200 points per sphere. The same fit applied to the six jackknife replicates gives the noise of $\mathbf u_{jk}$.

**Relation to the gradient-projection (Agarwal) form.** The readout above is a windowed version of projecting the map onto each atom's gradient kernel. The principled form uses each atom's own scattering shape and B, with one convolution for all atoms:

$$\mathbf g_j = \int \tau_k(\mathbf x)\, \nabla\rho_j(\mathbf x)\, d\mathbf x$$

The shift follows from the curvature, per atom or as a small block solve where neighbouring atoms overlap:

$$\mathbf u_{jk} = H_{j}^{-1}\,\mathbf g_j, \qquad H_j = \int \nabla\rho_j(\mathbf x)\,\nabla\rho_j(\mathbf x)^{\mathsf T}\, d\mathbf x$$

It is one step of real-space refinement with the term map as the difference map. The two readouts measure the same quantity; the kernel form removes the choice of window and the use of $\bar\rho$ as the atom shape. It is not yet implemented.

**What the readout is and is not.** It interprets a map that is already fixed; it does not change the maps or the likelihood. Neighbouring atoms see overlapping density at 2.5 Å, so their shifts are correlated even when the map is noise (see the coherence control below).

## 17. Motion maps

**Per-residue motion.** For each residue, the backbone shift for term k is the mean over N, CA, C and O. The coefficients are independent with unit variance, so the rms crystal-to-crystal backbone shift is:

$$m_r = \sqrt{\sum_k \left|\bar{\mathbf u}_{rk}\right|^2}$$

The same expression on the jackknife replicates gives the noise $n_r$, and the reported motion is debiased:

$$\hat m_r = \sqrt{\max\left(0,\ m_r^2 - n_r^2\right)}$$

$m_r$ and $n_r$ do not depend on the rotation of the terms.

**Results (336 residues, both chains).**
- Median motion 0.008 Å per residue, maximum 0.022 Å. 47 residues are below 1.5× their noise; 31 are above 3×.
- Strands: median 0.007 Å, 1 of 84 residues above 3× noise. Helices and loops: 12% each above 3× noise. The central β-sheet is the quiet core.
- Motion falls with burial: 21% of the most buried quarter of residues is indistinguishable from zero, against 9% of the most exposed quarter (Spearman −0.34 against neighbouring-atom count).
- Quiet stretches: chain A strands 33–38 and 90–96, helix 48–58 and 112–115; chain B strand 121–125, 142–151, 86–89 and 15–24.
- Most moving: 98–108 (Lys102 loop), 128–135 (Ile131 loop), 157–165 (Phe156 loop into the last helix), 25–29 and 44–46.
- Motion tracks the reference B-factors (Spearman 0.63).

**Around residues 96–109, term by term.** Shifts are 0.007–0.012 Å per sd (median), up to about 0.03 Å.
- Coherence: the mean cosine between shifts of bonded atoms is 0.50–0.66 for the terms and 0.24–0.47 for the jackknife replicates. The margin is modest because smooth maps make neighbours agree even for noise.
- Chains A and B: after superposition, per-residue shifts of the combination of terms with most energy in the window (weights 0.80, −0.23, −0.56; 53% of the window energy) agree in direction (median cosine 0.68). Term 2 moves the two chains in opposite directions (median cosine −0.60).
- The local displacement model explains 61–74% (median) of a term locally, and noise is fitted almost as well; the shifts are an interpretation, not a test.

## 18. Geometry-preserving readout and the 99–101 / Ile131-loop motion

**Choice of stretch.** Over all 3-residue windows in 96–108, both chains and all terms, the product of rigid-body R² and median SNR is highest near chain A 99–101 under term 1. A rigid move explains 73% of its shifts; the median SNR is 3.9 and the backbone shift is about 0.011 Å per sd.

**Hydrogen bonds to the Ile131 loop.** N99 OD1–F132 O, V100 N–F132 O and N101 ND2–I131 O. Shifts at the two ends of each bond agree in direction (cosines 0.72, 0.60, 0.79). The mean shifts of 99–101 and 129–132 agree (cosine 0.95).

**Internal-coordinate fit.** Independent per-atom shifts, exaggerated for display, stretch bonds. Each segment (96–104 and 128–133) is therefore described by a rigid-body move (6 parameters) plus changes of backbone φ/ψ (no φ for Pro) and side-chain χ1/χ2 (no χ for Pro). With $\boldsymbol\theta$ the torsion changes and $\boldsymbol\xi$ the rigid move, the numerical Jacobian $J$ of atom positions gives a ridge fit:

$$\hat{\boldsymbol\theta},\hat{\boldsymbol\xi} = \arg\min\ \left\|\mathbf u - J\,[\boldsymbol\theta;\boldsymbol\xi]\right\|^2 + \lambda\,\|\boldsymbol\theta\|^2$$

Frames apply the fitted changes as exact rotations about bonds, so bond lengths change by at most 0.001 Å even at ×400. Torsions plus rigid moves reproduce 60% (96–104) and 58% (128–133) of the shifts. The largest changes per sd are ψ100 0.30°, χ2 K102 0.29°, φ G133 −0.24°, φ E104 −0.20°, φ101 0.17° and ψ101 0.15°: a crank at Val100–Asn101, the residue whose N hydrogen-bonds to F132 O.

**Figures.** An interactive page shows the two segments moving between −2 and +2 sd, with arrows and the term's density change. A still figure shows the two extreme states over the model at ×50 and the ten largest torsion changes.

**Literature.** Correy et al. (2022) report the largest variation across eight Mac1 structures in the Phe156, Ile131 and Lys102 loops. Schuller et al. (2021) report that ADP-ribose binding shifts the Phe132 loop by 2 Å, coupled to Asn99 and Lys102. The motion here runs along the same pair of loops, about 200 times smaller per sd, in unliganded crystals.

## 19. Checks without the series

**Procedure.** No series, displacement or torsion fit is used. Per crystal, the observed normalised amplitudes $E = \sqrt{Z}$ are scaled per shell to the mean over crystals and the mean is subtracted. Difference maps with the model phases are made from two disjoint random halves of the reflections, so their noise is independent. A region's score per crystal is the first principal component of its voxels over the 34 crystals.

**What the data show.**
- The variation at 99–101 is reproducible: scores from the two reflection halves agree, r = 0.93.
- The fitted term 1 follows it: r = 0.85 between the score and the term-1 coefficient.
- Term 1 tracks quantities the fit never used: the unit-cell c axis from indexing (Spearman −0.64, p ≈ 4×10⁻⁵, over 39.44–39.65 Å), the per-crystal σA at high resolution (−0.83) and $k_{\rm sol}$ (0.61). Term 1 is a lattice and data-quality mode; the loop shifts are its local expression.

**What the data do not show.** The 99–101 score (one half) and the 129–132 score (other half) correlate at |r| = 0.96–0.99, but so do 1,044 control pairs of stretches at the same centroid distance (median 0.96). After removing the three strongest crystal-wide components the pair ranks at the 92nd percentile of the controls; after removing six, no reproducible signal is left at 99–101. Crystal-to-crystal variation in these crystals is carried by a few components shared across the molecule; a coupling specific to the hydrogen bonds cannot be singled out from 34 crystals.

## 20. What can be claimed

**Estimation and interpretation are separate layers.** The maps, coefficients, rank and nulls come from one likelihood, cross-fitted, with error bars. Displacements, torsions and literature come after the maps exist; restraints and chemistry can explain the signal but cannot create it.

**Supported.**
- Crystal-to-crystal variation of the ground state is reproducible, low rank and localised in amplitude to the loops and termini, with the central sheet quiet.
- The variation can be read as backbone motion of about 0.01 Å per sd, with a geometry-preserving form, along the loops that the literature identifies as variable and ligand-responsive.
- Term 1 is tied to the lattice (cell c) and data quality, which the fit never used.

**Not supported by these data.**
- A coupling between the two loops specific to their hydrogen bonds, beyond the crystal-wide mode.
- In-phase versus out-of-phase motion inside one crystal: Bragg data give each crystal's mean density only.
- The Phe156 flip and other bimodal changes, which are nonlinear around one model and fall partly into β.

**Limits of the readout.** Only changes along the model phase enter at first order, so motions that mostly rotate phases are seen in part. Maps are synthesised with the fixed model's phases, which pulls variation in poorly modelled regions toward the model. The noise floor from 34 crystals is about 0.004–0.006 Å of backbone shift per residue.

**Scripts.** Section 14: `mac1_wobble_views.py`, `mac1_wobble_figure.py`. Section 15: `mac1_series_localisation.py`, `mac1_localisation_figure.py`. Sections 16–17: `mac1_mode_motion.py`, `mac1_mode_motion_figure.py`, `mac1_motion_map.py`, `mac1_motion_map_figure.py`. Section 18: `mac1_motion_3d_data.py`, `mac1_motion_torsion.py`, `mac1_motion_2d_figure.py`, `viewers/mac1_loop_motion/`. Section 19: `mac1_model_free_coupling.py`, `mac1_model_free_figure.py`.
