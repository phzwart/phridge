# Ensemble perturbation modes — Phase 6 (plan)

From reciprocal-space modes to atoms, and an orientation-free comparison with generated ensembles (BioEmu or any other generator). Status: planned, nothing built yet.

## Why

The Phase 1–5 fit gives shared modes \(\Delta_k(h)\) with per-dataset scores, validated on held-out crystals. Generators such as BioEmu sample isolated molecules with arbitrary rotation and translation. Comparing the two needs a common, orientation-free language. Taking each data mode back to atomic displacements, and both sides to difference-distance patterns, removes any superposition or docking of generated conformers.

## What already exists

- Mode fit, scores, held-out crystals, gauge and maps: `phridge.contrib.ensemble` (`fit`, `scores`, `holdout`, `ensemble_maps`).
- First-order gradients with a hand-coded Agarwal step: `sfcalc/engine/engine.py`, `gradients(d_target_d_f_calc)` (cctbx convention \(G_h = \partial Q/\partial A_h + i\,\partial Q/\partial B_h\)).
- Gradients on an arbitrary Miller set from the intensity model: `client/intensity/model.py`, `gradients_on(miller_set, d_target_d_f_model)`.
- Synthetic campaign with known modes: `contrib/ensemble/helix_ensemble.py` (helix, three soft elastic-network modes).

## Tasks

### 1. Mode to atom displacements

For mode \(k\), feed \(\Delta_k\) as `d_target_d_f_calc` (with the gauge's scale and the \(D_n\) weighting of the fit) and collect the per-atom gradient \(g_{k}\), the Agarwal back-projection \(J^{\mathsf H}\Delta_k\).

Scale with a per-atom diagonal of the Gauss–Newton normal matrix to get a displacement estimate:

$$u_{k,a} \approx \left(\mathrm{diag}_a\, J^{\mathsf H} W J\right)^{-1} g_{k,a}$$

- Options (pydantic, `extra="forbid"`): selection (all atoms, main chain, side chain, Cα), aggregation (per residue; main chain / side chain; Gaussian neighbourhood weighting with a radius), damping for weakly determined atoms.
- Remove per-chain rigid-body translation and rotation from \(u_k\), so lattice wobble earns no credit.
- New op `ensemble_mode_atoms` on the worker; client helper without torch.

Acceptance: on the helix campaign, the recovered \(u_k\) has cosine ≥ 0.9 with the planted elastic-network modes (after rigid-body removal); split-half stability across crystal halves reported per residue.

### 2. Difference-distance patterns from data modes

Linearised change of the distance between atoms \(i\) and \(j\) along mode \(k\):

$$\Delta d_{ij,k} = \frac{(x_i - x_j)\cdot(u_{k,i} - u_{k,j})}{\lVert x_i - x_j \rVert}$$

- Residue-level matrices for main chain and side chain (Cα first), optionally restricted to pairs within a cutoff.
- Invariant to rotation and translation by construction (ESCET-style).

Acceptance: identical patterns under random rigid motions of the reference; finite-difference check against displaced models on the helix campaign.

### 3. Generated ensemble (BioEmu) on the DGX Spark

- Mac1 construct sequence; about 10 000 samples (an afternoon on one GPU for ~170 residues), side chains reconstructed as in the BioEmu paper.
- Store conformers with provenance (model version, seed, sequence) next to the fit outputs.
- No placement in the crystal: everything that follows is in distance space.

### 4. Conformer distance patterns

- For each conformer, \(D(\text{conformer}) - D(\text{reference})\) on the same atom selection as Task 2.
- Flag conformers outside the small-displacement regime (rms over a threshold), where the linear mode picture does not apply; report them separately.

### 5. Scoring and classification

- Per conformer and mode: normalised projection of its distance pattern on the mode's pattern.
- Per generator: share of each data mode's pattern captured by the conformer distribution; principal angles between the generator's leading distance-space modes and the data modes.
- Relevant versus not relevant: threshold on the score, calibrated against nulls of the same rms (random displacements, restraint / elastic-network soft modes, residue-scrambled patterns).
- Circularity: a split defined by a mode's score says nothing new about that mode. Report what comes with it: co-moving residues outside the mode's support, and whether other data modes load on the same split.

Acceptance: nulls give the expected false-positive rate; results stable across the two crystal halves used for the loadings.

### 6. Paper hooks (Conformations + X workshop)

- One figure: per-residue data-mode displacements beside the generator's coverage of each mode.
- One sentence of method in the paper, details in the appendix; no code or module names in the main text.

## Open questions

- Normal-matrix scaling: diagonal per atom, or per-residue 3×3 blocks.
- Neighbourhood weighting radius and whether to weight by B factor.
- Treatment of the asymmetric unit with more than one molecule (one pattern per copy, or averaged).
- Whether to compare in distance space only, or also after a core superposition as a check.
