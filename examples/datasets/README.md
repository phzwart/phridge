# Deposited-intensity test datasets

PDB entries whose deposited reflection files carry measured intensities
(`_refln.intensity_meas`, or `pdbx_I_plus` / `pdbx_I_minus`), for testing the
intensity targets and map coefficients on real data. Most PDB entries deposit
amplitudes only; every entry here was checked for populated intensity columns.

Data are fetched from RCSB on demand into `examples/datasets/data/` (gitignored).

```bash
python -m examples.datasets.deposited_intensities --list
python -m examples.datasets.deposited_intensities 3ks3        # one entry
python -m examples.datasets.deposited_intensities --all --check
```

```python
from examples.datasets.deposited_intensities import fetch
from phridge.client.intensity.cli import from_files

pdb_path, mtz_path = fetch("3ks3")
model = from_files(pdb_path, mtz_path, target="intensity")
```

Each MTZ holds `IOBS,SIGIOBS` (mean intensities, first intensity column so it is
picked up without a label), `I(+),SIGI(+),I(-),SIGI(-)` where anomalous data were
deposited, and `FreeR_flag` (1 = test set). Free flags come from
`_refln.status == 'f'`, then `pdbx_r_free_flag`, and are generated (5%, fixed
seed) only where none were deposited. Systematic absences and reflections with
non-positive sigma are dropped; negative intensities are kept.

## Entries

R values: deposited model against the converted data (`--check`: mmtbx f_model,
bulk solvent and anisotropic scaling, French–Wilson amplitudes, no hydrogens),
next to the deposited values. They confirm the model/data pairing and the
free-set transfer.

| PDB | Protein | d_min (Å) | Space group | Reflections | Notes | R / Rfree (check) | R / Rfree (deposited) |
|---|---|---|---|---|---|---|---|
| 3ks3 | carbonic anhydrase II, apo | 0.90 | P2₁ | 164,820 | | 0.125 / 0.128 | 0.138 / 0.145 |
| 3d92 | carbonic anhydrase II + CO₂ | 1.10 | P2₁ | 98,496 | substrate at Zn site | 0.123 / 0.124 | 0.100 / 0.129 |
| 3hs4 | carbonic anhydrase II + acetazolamide | 1.10 | P2₁ | 92,539 | sulfonamide ligand | 0.120 / 0.142 | 0.112 / 0.140 |
| 5eh5 | carbonic anhydrase II + ligand | 1.21 | P2₁ | 72,869 | | 0.173 / 0.188 | 0.171 / 0.187 |
| 4hew | carbonic anhydrase II | 1.70 | P2₁ | 26,325 | moderate resolution | 0.162 / 0.201 | 0.165 / 0.206 |
| 4i8h | bovine trypsin | 0.75 | P2₁2₁2₁ | 254,127 | | 0.106 / 0.108 | 0.100 / 0.111 |
| 1rqw | thaumatin I | 1.05 | P4₁2₁2 | 116,753 | I(+)/I(−) stored as separate rows | 0.132 / 0.138 | – / 0.152 |
| 5kxv | proteinase K | 0.98 | P4₃2₁2 | 141,327 | | 0.101 / 0.114 | 0.100 / 0.114 |
| 1a6m | oxy-myoglobin | 1.00 | P2₁ | 65,676 | no test set deposited; flags generated | 0.132 / 0.133 | – / 0.159 |
| 6ekx | aromatic peroxygenase | 1.13 | P2₁ | 124,505 | heme Fe; full I(+)/I(−) | 0.191 / 0.201 | 0.166 / 0.175 |
| 5yrk | PPL3-b lectin | 1.35 | P2₁2₁2₁ | 60,006 | full I(+)/I(−) | 0.189 / 0.216 | 0.179 / 0.206 |

The five carbonic anhydrase II entries share one crystal form, so ligand-bound
and apo data can be compared directly (CO₂ and acetazolamide at the Zn site).
For 1a6m the generated test set was never excluded from refinement, so its
R-free is not a free statistic.

## Deposited twinned entries

Entries deposited with a twin annotation (`_pdbx_reflns_twin`) and measured
intensities, for testing the twinned targets and maps on real data. Found by
scanning 6,000 randomly drawn 8xxx/9xxx entries with structure factors: 26 carry
a twin annotation and 12 of those deposit intensities. The peptide framework 9meq
(b = 9.8 Å) is left out. Laws and fractions are as deposited; `--twinned` fetches
the set.

```bash
python -m examples.datasets.deposited_intensities --twinned --check
```

The check refines only bulk solvent, scales and, with the deposited law, the twin
fraction (mmtbx f_model). 9oer, 9md7 and 9i80 have no PDB-format model; their
mmCIF model is fetched as `<id>.cif`.

| PDB | Protein | d_min (Å) | Space group | Twin law | α deposited / refined | neg I % | R / Rfree, twinned (check) | R / Rfree, untwinned (check) | R / Rfree (deposited) |
|---|---|---|---|---|---|---|---|---|---|
| 8jcs | procerain-B | 1.25 | P2₁ (β 90.02°) | h,−k,−l | 0.50 / 0.49 | 0.0 | 0.191 / 0.213 | 0.286 / 0.299 | 0.192 / 0.214 |
| 9y12 | N-acetyltransferase (Bacteroides) | 2.41 | P3₁ | k,h,−l | 0.50 / 0.50 | 4.3 | 0.199 / 0.199 | 0.302 / 0.300 | 0.189 / 0.224 |
| 9oer | HalA halogenase | 1.72 | R3 | h,−h−k,−l | 0.46 / 0.46 | 3.5 | 0.169 / 0.202 | 0.284 / 0.302 | 0.168 / 0.201 |
| 9h4r | antibody VH/VL + ZP-N1 | 1.53 | P2₁2₁2₁ (a≈b≈c) | k,h,−l | 0.30 / 0.30 | 0.0 | 0.208 / 0.235 | 0.269 / 0.290 | 0.206 / 0.233 |
| 8ak5 | Sirt6 + ADP-ribose + fragment | 2.12 | P6₃ | −k,−h,−l | 0.30 / 0.30 | 12.7 | 0.192 / 0.209 | 0.261 / 0.273 | 0.191 / 0.222 |
| 8e2q | TadA variant + ssDNA | 2.34 | P3₁21 | −h,−k,l | 0.28 / 0.28 | 5.1 | 0.168 / 0.203 | 0.247 / 0.272 | 0.169 / 0.205 |
| 9md7 | Hip1 + covalent inhibitor | 2.72 | P3₁21 | −h,−k,l | 0.21 / 0.22 | 5.2 | 0.219 / 0.259 | 0.268 / 0.310 | 0.219 / 0.259 |
| 8qkr | PfRH5 + antibody | 3.23 | P1 | −h,k−l,−l | 0.21 / 0.18 | 13.3 | 0.240 / 0.298 | 0.256 / 0.325 | 0.254 / 0.327 |
| 9i80 | LecA + glycomimetic | 1.95 | P4₁ | −k,−h,−l | 0.13 / 0.13 | 2.6 | 0.161 / 0.197 | 0.188 / 0.227 | 0.166 / 0.203 |
| 8ayj | D-amino acid aminotransferase | 1.75 | P2₁ | −h,−k,l | 0.13 / 0.06 | 10.7 | 0.203 / 0.239 | 0.208 / 0.245 | 0.201 / 0.239 |
| 9qi4 | PMS2 N-terminal domain + AMP-PNP | 2.19 | P2₁2₁2₁ | −k,−h,−l | 0.11 / 0.10 | 5.3 | 0.216 / 0.253 | 0.232 / 0.255 | 0.215 / 0.246 |

The twinned check reproduces the deposited R values and twin fractions for every
entry except 8ayj, whose fraction refines to 0.06 and whose R values barely depend
on the law. The fraction ladder runs from perfect twins (8jcs, 9y12, 9oer) to
small fractions (9i80, 9qi4, 8ayj). Two entries deposit no negative intensities
(8jcs, 9h4r), so their "intensities" have probably been treated or truncated
before deposition. 9i80 links its raw images on Zenodo.

## Ligand screen (Stein-corrected maps)

`stein_ligand_benchmark.py` always removes ligands (and glycerol), removes or
keeps the waters, fits σ_A against the intensities and makes maps with no
refinement. Bulk solvent is fitted once per model, with the mask from the
stripped model, and the same scale, solvent and σ_A feed every map. Density is
read at the omitted ligand atoms and at protein atoms within 8 Å; the same
ratio in an Fcalc map of the complete deposited model is the reference, so a
recovery of 1.0 is full height. The apo entry 3ks3 (same crystal form and
frame) is probed at the acetazolamide and CO₂ positions of 3hs4 and 3d92.

```bash
python -m examples.datasets.stein_ligand_benchmark                 # 3hs4, 3d92, 3ks3 × waters removed/kept
```

Maps: `fw` is classic 2mFo − DFc (centric mFo) and mFo − DFc with French–Wilson
amplitudes; `stein` is D·Fc + c/R and c/R with the per-shell Stein response.

Recovery (1.0 = full height):

| Entry | Waters | FW 2mFo−DFc | Stein full | FW mFo−DFc | Stein c/R |
|---|---|---|---|---|---|
| 3hs4 (acetazolamide) | removed | 0.89 | 1.07 | 0.45 | 1.06 |
| 3hs4 (acetazolamide) | kept | 0.96 | 1.11 | 0.49 | 1.11 |
| 3d92 (CO₂) | removed | 0.82 | 0.97 | 0.38 | 0.90 |
| 3d92 (CO₂) | kept | 0.94 | 1.04 | 0.47 | 1.02 |

Difference-map peak over map rms (the detection contrast):

| Entry | Waters | FW mFo−DFc | Stein c/R |
|---|---|---|---|
| 3hs4 | removed | 9.0 | 8.9 |
| 3hs4 | kept | 11.1 | 11.1 |
| 3d92 | removed | 6.2 | 6.3 |
| 3d92 | kept | 9.6 | 9.7 |
| 3ks3, acetazolamide site | removed | 1.4 | 1.4 |
| 3ks3, acetazolamide site | kept | 0.4 | 0.5 |
| 3ks3, CO₂ site | removed | 0.2 | 0.1 |
| 3ks3, CO₂ site | kept | 1.0 | 0.9 |

The per-shell Stein division puts omitted features at their full absolute
height, where the French–Wilson difference map returns about half, but it scales
signal and noise together: the peak-to-rms contrast is unchanged. The apo control
stays at noise level at both sites; with waters removed its acetazolamide site
shows the omitted active-site waters at about 1.4 rms. Gains in contrast require
weighting by information, the R c / N form.

### Gauss–Markov coefficients

The same screen adds the Gauss–Markov coefficients, a matched filter against the
average-atom template √Σ. Filtering alone changes peak/rms, so French–Wilson and
Stein are also read through the same template (`_t`). Difference-map peak/rms:

| Entry | Waters | FW | Stein | FW_t | Stein_t | GM, measurement N | GM, residual N |
|---|---|---|---|---|---|---|---|
| 3hs4 | removed | 9.0 | 8.9 | 5.8 | 5.8 | 4.0 | 9.4 |
| 3hs4 | kept | 11.1 | 11.1 | 7.1 | 7.2 | 5.4 | 11.7 |
| 3d92 | removed | 6.2 | 6.3 | 4.3 | 4.4 | 2.7 | 5.8 |
| 3d92 | kept | 9.6 | 9.7 | 6.9 | 7.1 | 5.4 | 8.5 |

Difference-map recovery (1.0 = full height):

| Entry | Waters | Stein_t | GM, measurement N | GM, residual N |
|---|---|---|---|---|
| 3hs4 | removed | 1.00 | 1.47 | 1.17 |
| 3hs4 | kept | 1.09 | 1.44 | 1.11 |
| 3d92 | removed | 0.70 | 1.01 | 0.78 |
| 3d92 | kept | 0.84 | 0.96 | 0.82 |

The apo control stays at noise level (|peak/rms| ≤ 1.2) in every map. Within the
template-filtered maps the residual form gains 1.2–1.6× in contrast over Stein; the
template costs about a third against unfiltered maps, so net the residual form is
within about ±10% of plain French–Wilson. The measurement-noise form over-recovers
acetazolamide and loses contrast: the linear-response step fails where weights are
largest.

## Omit screen over all entries (`map_screen.py`)

Every entry is run with its waters omitted (waters as probes); the eight entries
with a ligand get a second run with the ligand, additives and waters omitted.
No refinement; σ_A fitted against the intensities; one bulk-solvent fit per
stripped model. Recovery as above (1.0 = full height); contrast is the
difference-map value at the probes over the map rms.

```bash
python -m examples.datasets.map_screen          # 11 water runs + 8 ligand runs
```

| Entry | Omitted | d_min (Å) | neg % (outer shell) | FW 2mFo−DFc | Stein full | FW mFo−DFc | Stein c/R | contrast FW / Stein |
|---|---|---|---|---|---|---|---|---|
| 1a6m | O₂ | 1.00 | 8.8 | 0.86 | 1.04 | 0.46 | 1.05 | 13.0 / 12.8 |
| 1rqw | tartrate | 1.05 | 13.6 | 0.91 | 1.10 | 0.48 | 1.08 | 15.5 / 15.4 |
| 3d92 | CO₂ | 1.11 | 8.0 | 0.82 | 0.97 | 0.38 | 0.90 | 6.2 / 6.2 |
| 3hs4 | acetazolamide | 1.09 | 10.1 | 0.89 | 1.07 | 0.45 | 1.06 | 8.9 / 8.9 |
| 4hew | 2MZ | 1.70 | 5.4 | 0.79 | 0.93 | 0.40 | 0.93 | 5.0 / 5.0 |
| 4i8h | benzamidine | 0.75 | 14.5 | 0.97 | 1.15 | 0.50 | 1.13 | 12.2 / 12.1 |
| 5eh5 | XCZ | 1.21 | 9.6 | 0.85 | 1.04 | 0.42 | 1.01 | 12.5 / 12.8 |
| 6ekx | 1NP | 1.13 | 14.5 | 0.66 | 0.85 | 0.33 | 0.80 | 2.9 / 2.8 |
| 1a6m | waters | 1.00 | 8.8 | 0.92 | 1.10 | 0.47 | 1.10 | 6.2 / 6.2 |
| 1rqw | waters | 1.05 | 13.6 | 0.88 | 1.06 | 0.46 | 1.04 | 5.9 / 5.9 |
| 3d92 | waters | 1.11 | 8.0 | 0.92 | 1.09 | 0.46 | 1.06 | 6.6 / 6.6 |
| 3hs4 | waters | 1.09 | 10.1 | 0.93 | 1.10 | 0.45 | 1.05 | 4.6 / 4.6 |
| 3ks3 | waters | 0.90 | 13.8 | 0.91 | 1.08 | 0.45 | 1.03 | 5.3 / 5.3 |
| 4hew | waters | 1.70 | 5.4 | 0.97 | 1.16 | 0.50 | 1.17 | 5.6 / 5.7 |
| 4i8h | waters | 0.75 | 14.5 | 0.97 | 1.16 | 0.50 | 1.15 | 7.1 / 7.1 |
| 5eh5 | waters | 1.21 | 9.6 | 0.85 | 1.02 | 0.42 | 0.99 | 4.7 / 4.7 |
| 5kxv | waters | 0.98 | 5.9 | 0.96 | 1.12 | 0.50 | 1.10 | 5.9 / 5.9 |
| 5yrk | waters | 1.35 | 16.3 | 0.74 | 0.93 | 0.39 | 0.94 | 4.5 / 4.6 |
| 6ekx | waters | 1.13 | 14.5 | 0.88 | 1.13 | 0.43 | 1.10 | 5.0 / 5.1 |

Ligands return at 1.02 on average in the Stein full map against 0.84 for French–Wilson
2mFo − DFc; waters at 1.09 against 0.90. The Stein − FW gap is 0.14–0.25 in every run
and only weakly related to the outer-shell negative fraction (correlation +0.42 over
the water runs, eleven points). The contrast ratio Stein/FW lies between 0.97 and 1.02
in all nineteen runs.

### Stein response: simulated versus data-based

The response is also estimated from the observed data, two ways (see `maps.md`):
the score form E[c²]/(1 − σ_A²) and the curvature form, the shell mean of the
observed −∂²log L/∂E_c² times (1 − σ_A²)/(4σ_A²). Ratios to the simulated value,
acentric, mean of the five inner and three outer shells (water runs):

| Entry | R_sim inner / outer | score / sim, inner | score / sim, outer | curvature / sim, inner | curvature / sim, outer |
|---|---|---|---|---|---|
| 1a6m | 0.421 / 0.334 | 0.94 | 0.78 | 1.02 | 0.99 |
| 1rqw | 0.421 / 0.345 | 1.03 | 0.90 | 1.01 | 1.01 |
| 3d92 | 0.427 / 0.331 | 1.00 | 0.89 | 1.01 | 1.00 |
| 3hs4 | 0.423 / 0.316 | 0.92 | 0.80 | 1.02 | 0.99 |
| 3ks3 | 0.424 / 0.265 | 0.96 | 0.65 | 1.02 | 1.01 |
| 4hew | 0.438 / 0.361 | 1.00 | 0.71 | 0.99 | 1.01 |
| 4i8h | 0.426 / 0.247 | 0.99 | 0.81 | 1.02 | 0.99 |
| 5eh5 | 0.424 / 0.341 | 1.01 | 0.89 | 0.99 | 1.04 |
| 5kxv | 0.436 / 0.395 | 1.02 | 0.83 | 1.01 | 1.00 |
| 5yrk | 0.412 / 0.326 | 1.02 | 0.94 | 1.00 | 1.06 |
| 6ekx | 0.408 / 0.254 | 0.93 | 1.26 | 1.02 | 1.07 |

The curvature form reproduces the simulated response within 1–7% in every shell of
every entry. The score form drifts in the outer shells (0.65–0.94, and 1.26 for 6ekx).
Under a correct model the two forms agree (the information-matrix equality), so their
disagreement per shell is a misspecification diagnostic of the σ_A prior and noise
model, strongest at high resolution.

## Nuisance audit (`nuisance_audit.py`)

Score form over curvature form of the Stein response (1 = calibrated), acentric,
mean of the three outer shells, waters omitted. V0 uses the current plug-in σ_A
(fitted on work + free); V1–V5 are cross-fitted on 5 folds of the free set and
audited on the held-out fold.

```bash
python -m examples.datasets.nuisance_audit
```

| Entry | V0 work | V0 free | V1 Gauss point | V2 Gauss integrated | V3 t point | V4 t integrated | V5 t per-shell ν | ν (global) | P(Gaussian) |
|---|---|---|---|---|---|---|---|---|---|
| 1a6m | 0.78 | 0.78 | 0.79 | 0.77 | 0.79 | 0.77 | 0.77 | 39 | 0.88 |
| 1rqw | 0.89 | 1.01 | 0.95 | 0.94 | 0.93 | 0.92 | 0.93 | 4.9 | 0.00 |
| 3d92 | 0.89 | 0.81 | 0.91 | 0.90 | 0.91 | 0.89 | 0.89 | 9.3 | 0.00 |
| 3hs4 | 0.80 | 1.00 | 0.81 | 0.80 | 0.80 | 0.79 | 0.80 | 15 | 0.00 |
| 3ks3 | 0.63 | 0.63 | 0.67 | 0.67 | 0.66 | 0.66 | 0.65 | 8.0 | 0.00 |
| 4hew | 0.70 | 0.86 | 0.80 | 0.78 | 0.79 | 0.77 | 0.79 | 23 | 0.39 |
| 4i8h | 0.81 | 0.83 | 0.81 | 0.81 | 0.81 | 0.81 | 0.79 | 32 | 0.01 |
| 5eh5 | 0.85 | 0.93 | 0.87 | 0.86 | 0.86 | 0.84 | 0.87 | 4.0 | 0.00 |
| 5kxv | 0.83 | 0.84 | 0.88 | 0.87 | 0.88 | 0.87 | 0.87 | 21 | 0.05 |
| 5yrk | 0.88 | 0.96 | 0.98 | 0.97 | 0.94 | 0.94 | 0.96 | 3.0 | 0.00 |
| 6ekx | 1.18 | 1.15 | 1.21 | 1.21 | 1.21 | 1.20 | 1.21 | 39 | 0.87 |
| mean | 0.84 | 0.89 | 0.88 | 0.87 | 0.87 | 0.86 | 0.87 | | |

No treatment removes the drift; see `maps.md` Section 12 for the attribution.

### Intensity-dependent error model (`error_model_probe.py`)

σ′² = k²σ² + (b·I)², fitted with σ_A on the free folds; outer-shell score/curvature
on the held-out folds.

| Entry | deposited σ | global (k, b) | audit | per-shell audit | outer-shell (k, b), fold 0 |
|---|---|---|---|---|---|
| 3ks3 | 0.66 | (0.85, 0.15) | 0.70 | 0.71 | (0.85, 0), (0.85, 0), (0.7, 0.3) |
| 3d92 | 0.90 | (1.2, 0) | 0.91 | 0.91 | (1.0, 0), (0.85, 0), (0.85, 0) |
| 3hs4 | 0.79 | (1.0, 0) | 0.79 | 0.81 | (1.2, 0), (0.55, 0), (0.85, 0) |
| 5eh5 | 0.86 | (1.0, 0.3) | 0.75 | 0.77 | (0.55, 0.3), (1.0, 0.3), (0.55, 0.5) |
| 4hew | 0.84 | (0.7, 0.3) | 0.79 | 0.85 | (1.2, 0.15), (0.85, 0), (0.85, 0) |
| 4i8h | 0.82 | (1.0, 0) | 0.82 | 0.83 | (0.85, 0), (1.0, 0), (1.0, 0) |
| 1rqw | 0.94 | (1.2, 0.07) | 0.92 | 0.93 | (1.2, 0), (1.2, 0), (1.2, 0) |
| 5kxv | 0.89 | (1.0, 0.07) | 0.87 | 0.91 | (0.85, 0.07), (0.85, 0), (1.0, 0) |
| 1a6m | 0.78 | (0.85, 0) | 0.81 | 0.83 | (0.7, 0), (0.7, 0), (0.85, 0) |
| 6ekx | 1.19 | (0.7, 0.3) | 1.00 | 0.95 | (0.55, 0.5), (0.55, 0.5), (0.55, 0.5) |
| 5yrk | 1.00 | (1.2, 0.5) | 0.74 | 0.74 | (1.2, 0.5), (1.2, 0.5), (1.2, 0.5) |
| mean | 0.88 | | 0.83 | 0.84 | |

The grid is k ∈ {0.4, 0.55, 0.7, 0.85, 1.0, 1.2}, b ∈ {0, 0.03, 0.07, 0.15, 0.3, 0.5}; 5yrk sits on
the upper edge in both.

## Post-MR simulation: apo model into ligand-bound data (`apo_mr_screen.py`)

The apo model 3ks3 (protein and Zn; waters and glycerol removed) is used as is in
each dataset's cell, every atom isotropic at the dataset's Wilson B, with σ_A fitted
against the intensities and no refinement. 5eh5 is deposited at an equivalent origin
of P2₁ (Cα RMSD 21 Å as is, 0.9 Å after a (½, 0, 0) shift), so it gets that origin
shift. 3ks3 against its own data is the control. Movers are deposited side-chain atoms
more than 1 Å from the nearest same-named apo atom.

```bash
python -m examples.datasets.apo_mr_screen
```

| Dataset | Wilson B (Å²) | ⟨σ_A⟩ | score/curv inner | score/curv outer | R_sim outer |
|---|---|---|---|---|---|
| 3hs4 | 7.8 | 0.78 | 1.04 | 1.07 | 0.245 |
| 3d92 | 8.0 | 0.70 | 1.11 | 1.18 | 0.179 |
| 5eh5 | 9.3 | 0.67 | 1.10 | 1.12 | 0.168 |
| 4hew | 17.5 | 0.83 | 0.97 | 0.86 | 0.295 |
| 3ks3 (control) | 7.9 | 0.84 | 1.06 | 0.75 | 0.219 |

Recovery (1.0 = full height) and difference-map contrast:

| Dataset | Probe | FW 2mFo−DFc | Stein full | FW mFo−DFc | Stein c/R | contrast FW / Stein |
|---|---|---|---|---|---|---|
| 3hs4 | acetazolamide | 0.72 | 0.96 | 0.36 | 0.95 | 5.4 / 5.6 |
| 3d92 | CO₂ | 0.57 | 0.73 | 0.30 | 0.74 | 3.0 / 3.0 |
| 5eh5 | XCZ | 0.74 | 0.97 | 0.37 | 0.95 | 5.1 / 4.7 |
| 4hew | 2MZ | 0.72 | 0.87 | 0.35 | 0.84 | 3.4 / 3.4 |
| 3hs4 | waters | 0.74 | 0.98 | 0.36 | 0.93 | 2.7 / 2.6 |
| 3d92 | waters | 0.71 | 0.97 | 0.35 | 0.95 | 3.4 / 3.4 |
| 5eh5 | waters | 0.68 | 1.00 | 0.34 | 0.98 | 1.9 / 1.8 |
| 4hew | waters | 0.89 | 1.18 | 0.46 | 1.18 | 4.0 / 4.1 |
| 3ks3 | waters | 0.77 | 1.02 | 0.38 | 0.98 | 4.0 / 4.0 |
| 3hs4 | movers (94) | 0.81 | 0.81 | 0.06 | 0.14 | 0.5 / 0.4 |
| 3d92 | movers (69) | 0.74 | 0.84 | 0.20 | 0.55 | 1.5 / 1.5 |
| 5eh5 | movers (96) | 0.74 | 0.81 | 0.13 | 0.34 | 0.7 / 0.6 |
| 4hew | movers (27) | 0.71 | 0.73 | 0.03 | 0.09 | 0.2 / 0.3 |

At σ_A 0.67–0.84 the French–Wilson maps return omitted ligands and waters at 0.57–0.89
of full height, the Stein maps at 0.73–1.18; the gap (0.15–0.32) is larger than for the
deposited models. Contrast is unchanged. Moved side chains barely show in any
difference map: the apo atom sits 1–6 Å away and its density covers much of the new
position.

With a model never refined against the data, the outer-shell score/curvature returns to
1 or above in three of four datasets (1.07–1.18); the control, the same atoms against the
data they were refined against, keeps the undershoot (0.75). The undershoot seen with
deposited models therefore goes with refinement against those data, and it appears on
the free reflections as well, which points to a systematic imprint of the refinement
(target mismatch) rather than to overfitting alone. The overshoot of the unrefined
models is a separate misspecification of the opposite sign.

## Stratified post-MR screen over the PDB (`mr_pipeline.py`)

The apo-into-ligand experiment, generalised. For a target entry with deposited
intensities, a partner entry of the same protein in the same crystal form plays the
molecular-replacement model: identical protein chain sequences, same space group,
cell edges within 1% and angles within 1°. The partner is stripped to protein and
metals, set isotropic at the target's Wilson B, brought onto the target's origin
(symmetry operators × discrete and continuous origin shifts of the space group;
accepted when the median nearest-Cα distance is below 1 Å) and used without
refinement. Density is read at the target's ligands, waters and moved side chains.
All structure factors, including the reference Fcalc of the complete target model, go
through the phridge structure-factor engine (`--device cpu|cuda|auto`); the solvent
mask is mmtbx's (0.6 Å grid, F_mask to 3 Å, about 0.05 s per entry).

Discovery uses only the PDB index files on files.rcsb.org (`resolu.idx`, `entries.idx`,
`crystal.idx`, `pdb_seqres.txt`), so no search API is needed. A 64 kB range request on
each sf-cif header skips entries without intensity columns (about half of the
candidates) before any model is downloaded.

```bash
python -m examples.datasets.mr_pipeline index                       # ~205k X-ray entries
python -m examples.datasets.mr_pipeline select --per-bin 20 --oversample 3
python -m examples.datasets.mr_pipeline run --workers 8 --device cuda
python -m examples.datasets.mr_pipeline summarize                   # summary.json by resolution bin
```

Resolution bins (Å): 3.00–2.50, 2.50–2.00, 2.00–1.75, 1.75–1.50, 1.50–1.25, better
than 1.25. Each run writes `results/<target>.json` (placement, Wilson B, ⟨σ_A⟩, data
strength in the outer shell, per-probe recovery and contrast for French–Wilson,
posterior and Stein maps, and the per-shell Stein response with its score and
curvature forms). Finished results are skipped on restart; failures are recorded with
their reason (no intensities, no sf-cif, no origin alignment, …). One run takes about
20–60 s on one CPU core, dominated by the σ_A fit.

### Pilot: 4 targets per resolution bin

24 successful runs out of 56 candidates (28 without intensity columns, 2 without an
sf-cif, 1 without an origin alignment, 1 more without intensities). Medians per bin;
recovery 1.0 = full height; contrast = difference map at the probe over its rms.

| Bin (Å) | ⟨σ_A⟩ | outer I/σ | outer neg % | score/curv outer | ligand FW → Stein (full) | waters FW → Stein (full) | ligand contrast FW / Stein |
|---|---|---|---|---|---|---|---|
| 3.00–2.50 | 0.76 | 4.7 | 7.0 | 1.03 | 0.77 → 1.03 | 0.65 → 1.17 | 2.1 / 1.8 |
| 2.50–2.00 | 0.78 | 1.8 | 12.4 | 1.06 | 0.80 → 1.02 | 0.70 → 1.04 | 3.8 / 3.7 |
| 2.00–1.75 | 0.78 | 4.7 | 5.4 | 0.98 | 0.58 → 0.82 | 0.60 → 0.93 | 2.9 / 2.6 |
| 1.75–1.50 | 0.70 | 2.5 | 10.4 | 1.07 | 0.67 → 0.87 | 0.64 → 0.95 | 2.8 / 2.7 |
| 1.50–1.25 | 0.80 | 1.2 | 18.7 | 0.91 | 0.79 → 1.01 | 0.80 → 1.11 | 4.3 / 4.3 |
| < 1.25 | 0.73 | 1.4 | 24.6 | 1.28 | 0.76 → 1.00 | 0.77 → 1.06 | 3.8 / 3.6 |

With unrefined partner models the score/curvature audit centres on 1 (bin medians
0.91–1.28), with wide scatter in single weak entries (0.38–2.83). The Stein maps return
ligands and waters at about full height in every bin; French–Wilson returns 0.58–0.80.
Contrast is the same.

**Noise floor on weak data.** The posterior (gradient-type) difference map and the
French–Wilson map have the same contrast in full syntheses even at outer-shell I/σ
0.3–0.9. In reciprocal space they are not the same: for 9g5a, in the outer 20% of
reflections with I/σ < 1, the French–Wilson coefficients have ten times the rms of the
posterior ones (2.14 against 0.22, correlation 0.18), since French–Wilson pulls weak
amplitudes towards the Wilson mean and mFo − DFc passes that on. Those reflections carry
little of the map's power, so the full maps hardly differ. In high-resolution-only
syntheses (d < 1.25 d_min) the penalty shows for 9g5a, the weakest entry (outer I/σ 0.31,
42% negative, σ_A 0.57): water contrast 0.76 for French–Wilson against 1.39 for the
posterior map. In five other entries, two of them at outer I/σ 0.3–0.5, all maps agree
within a few percent.

## Maximum-entropy unmodelled density (`maxent_screen.py`)

On the apo-into-ligand CA II setup, a non-negative density ρ for the unmodelled part is
added to the model, F = F_model + k·F_ρ (space-group symmetrised), and fitted against the
work reflections under the intensity likelihood with an entropy penalty relative to a
prejudice m: 0.02 e/Å³ in a shell 1.6–6 Å from the model atoms, 10⁻³ of that elsewhere,
blurred at the Wilson B. α is chosen by the free-set log-likelihood from
{30, 10, 3, 1, 0.3}. Detection rate: fraction of probe atoms above the 99th percentile of
the background (shell points more than 2.5 Å from every deposited atom). The Stein
prior route uses μ′ = F_model + k·F_ρ, cross-fitted on two halves of the reflections,
with σ_A refitted per shell.

```bash
python -m examples.datasets.maxent_screen
```

| Dataset | α | e⁻ added | ΔNLL free | ligand: FW / Stein / max-ent / Stein-prior | waters: FW / Stein / max-ent / Stein-prior |
|---|---|---|---|---|---|
| 3hs4 | 1 | 308 | −127 | 0.85 / 0.82 / 0.72 / 0.85 | 0.56 / 0.55 / 0.34 / 0.53 |
| 3d92 | 3 | 430 | −9 | 0.67 / 0.67 / 0.33 / 0.67 | 0.75 / 0.71 / 0.50 / 0.71 |
| 5eh5 | 1 | 2104 | −4 | 0.91 / 0.91 / 0.73 / 0.82 | 0.42 / 0.39 / 0.18 / 0.39 |
| 4hew | 1 | 1262 | −4 | 1.00 / 0.92 / 0.50 / 0.92 | 0.93 / 0.93 / 0.84 / 0.92 |
| 3ks3 (control) | 30 | 74 | +63 | – | 0.78 / 0.77 / 0.35 / 0.77 |

Full-map recovery with the Stein prior route matches plain Stein (ligands 0.69–0.97
against 0.72–0.96; waters 0.96–0.99 against 0.97–0.99).

This first version detects less than either difference map in every dataset, and the
Stein prior route changes nothing. The free-set gain is small or absent (3ks3 improves at
no α), so the fitted density adds little that generalises: with fixed σ_A the model-error
variance still absorbs the deviations, the positive density spreads over the whole shell
and raises the background percentile, and 60 L-BFGS steps on ~3·10⁶ grid values may stop
short. A shell-shaped prejudice with one level is the weakest part; the local-B field and
the joint refit of σ_A as density is added are the obvious next changes.

## Synthetic twinning (`twin_screen.py`)

Hosts in point groups below their lattice symmetry, not refined as twinned (6ql8, P4₃;
3r04, P6₅), are twinned in index space at fraction a, with an independent error on each
twinned observation. The ligand is omitted, waters are kept, and σ_A comes from the pair
likelihood for every family. Ligand recovery (full map, relative to an Fcalc map of the
complete model), at a = 0 → 0.45:

| Entry | twin Stein | algebraic + FW | proportional + FW | naive FW |
|---|---|---|---|---|
| 6ql8 | 1.14 → 1.13 | 0.94 → 0.83 | 0.94 → 0.58 | 0.94 → 0.63 |
| 3r04 | 0.84 → 0.84 | 0.73 → 0.68 | 0.73 → 0.43 | 0.73 → 0.52 |

Untwinned Stein: 1.13 (6ql8), 0.86 (3r04). Full tables and the response eigenvalues are
in maps.md section 14. About 2.5 min (6ql8) and 5 min (3r04) per twin fraction on 2 CPUs.

    python -m examples.datasets.twin_screen 6ql8 3r04

## Weak data: 9rrl, EuXFEL lysozyme (`weak_data_screen.py`)

Room-temperature SFX to 1.67 Å, 9.7% negative intensities; shell I/σ falls below 3 past
2.27 Å and to 0.36 in the last shell. All solvent (waters, Na, Cl, PEG) omitted, no
refinement. Water detection at 1% / 0.1% false-positive rate in the solvent shell, and the
separation of the weakest-decile waters from the background 99.9th percentile (in sd), for
coefficients truncated at each limit:

| Data used | FW | FW, σ outliers removed | Stein |
|---|---|---|---|
| d ≥ 2.60 | 0.93 / 0.72, −0.37 | 0.93 / 0.72, −0.39 | 0.95 / 0.70, −0.30 |
| d ≥ 2.27 | 0.95 / 0.90, −0.02 | 0.95 / 0.88, −0.07 | 0.97 / 0.90, 0.10 |
| d ≥ 2.00 | 0.97 / 0.88, −0.02 | 0.95 / 0.88, −0.05 | 0.97 / 0.90, 0.31 |
| d ≥ 1.85 | 0.97 / 0.90, 0.01 | 0.95 / 0.93, 0.11 | 0.97 / 0.90, 0.31 |
| all (1.67) | 0.72 / 0.42, −1.46 | 0.97 / 0.93, 0.09 | 0.97 / 0.90, 0.36 |
| 1.67–2.27 only | 0.00 / 0.00, −3.18 | 0.47 / 0.25, −2.18 | 0.50 / 0.25, −2.33 |

The French–Wilson collapse with all data comes from 254 reflections at the detector edge
whose σ is 10–500× the shell median: French–Wilson returns amplitudes of 200–1200 for them
(expected about 2), while their posterior coefficients are near zero. Removing them (σ above
10× the shell median) brings French–Wilson back level with Stein on detection, as in every
other screen; Stein separates the weakest waters slightly better (0.1–0.3 sd) and needs no
outlier step or threshold. Per shell, the two coefficient sets correlate equally with the
omitted-solvent signal (0.05–0.57).

    python -m examples.datasets.weak_data_screen 9rrl

### Map correlations and shapes (same run)

Correlation of the difference map with the density of the omitted solvent (Fcalc of the
deposited solvent atoms, same reflections), over the cell; median local correlation in a
1.5 Å sphere around each omitted water; radius at which the mean water profile falls to
half its centre value (truth 1.46 Å at full resolution); and correlation of the full map
with the complete deposited model.

| Data used | Diff CC: FW / FW clip / Stein | Local CC | r½ (Å) | Full CC: FW / FW clip / Stein |
|---|---|---|---|---|
| d ≥ 2.27 | 0.269 / 0.267 / 0.270 | 0.80 / 0.80 / 0.81 | 1.37 / 1.37 / 1.36 | 0.781 / 0.775 / 0.743 |
| d ≥ 1.85 | 0.266 / 0.264 / 0.263 | 0.83 / 0.82 / 0.83 | 1.31 / 1.31 / 1.27 | 0.780 / 0.774 / 0.736 |
| all (1.67) | 0.173 / 0.263 / 0.261 | 0.61 / 0.83 / 0.83 | 1.24 / 1.29 / 1.25 | 0.653 / 0.773 / 0.733 |
| 1.67–2.27 only | 0.038 / 0.179 / 0.182 | 0.17 / 0.55 / 0.59 | 0.83 / 0.85 / 0.85 | 0.205 / 0.733 / 0.550 |

Shapes and difference-map correlations of Stein and clipped French–Wilson agree. The full
2mFo−DFc map correlates better with the deposited model because it is pulled toward the
model, which here is also the reference; in the weak band, where m is small, that pull
dominates (0.73 against 0.55).

### Composite omit maps (`composite_omit.py`)

The protein is split into 20 contiguous groups (k-means on atom positions); each is omitted
in turn, with the full model's bulk-solvent mask kept and σ_A refitted, and every voxel
within 3 Å of the protein takes its value from the map that omitted its nearest atom.
Correlation with Fcalc of the complete deposited model, over the cell, over the protein
region, and per residue (median; median for residues below and above the median B; 10th
percentile):

| Data used | Map | Cell | Protein | Residue median | Low B / high B | Residue q10 |
|---|---|---|---|---|---|---|
| d ≥ 2.27 | FW | 0.733 | 0.794 | 0.880 | 0.902 / 0.853 | 0.807 |
| | FW clip | 0.722 | 0.785 | 0.869 | 0.891 / 0.836 | 0.764 |
| | Stein | 0.779 | 0.821 | 0.884 | 0.899 / 0.863 | 0.808 |
| all (1.67) | FW | 0.591 | 0.662 | 0.747 | 0.778 / 0.689 | 0.612 |
| | FW clip | 0.720 | 0.783 | 0.875 | 0.896 / 0.837 | 0.763 |
| | Stein | 0.772 | 0.815 | 0.885 | 0.904 / 0.862 | 0.803 |
| 1.67–2.27 only | FW | 0.162 | 0.177 | 0.206 | 0.270 / 0.154 | 0.080 |
| | FW clip | 0.674 | 0.700 | 0.748 | 0.811 / 0.689 | 0.591 |
| | Stein | 0.620 | 0.654 | 0.717 | 0.793 / 0.659 | 0.533 |

Without the model's own atoms under the voxel, the Stein composite agrees best with the
deposited structure in full-resolution maps, most at high-B residues and in the worst
decile. In the weak band alone the figure-of-merit weighting of 2mFo−DFc, which shrinks
noisy terms, wins over the unbiased coefficients (0.674 against 0.620). Clipping σ
outliers costs French–Wilson a little at low resolution, where some of the 254 clipped
reflections lie. About 80 s for 20 omits.

## Mac1 DMSO controls (`mac1_dmso.py`)

34 DMSO-only soaks of the SARS-CoV-2 NSP3 macrodomain, P4₃ (two molecules per ASU), from
the Gahbauer et al. 2022 PanDDA deposit (Zenodo 6974665, CC BY 4.0): the datasets in the
shared, never-hit ID range UCSF-P0067–P0113. All are 1.05 Å, 99.6–100% complete, cells
within 0.28% of the median (88.75, 39.55 Å); outer-shell ⟨I/σ⟩ 1.1–3.5 with 9–20%
negatives. Each has merged IMEAN/SIGIMEAN with free flags and a Dimple (REFMAC) model and
map coefficients refined from the same reference (3124 atoms, 582 waters, no altlocs).
Only the needed zip members are read over HTTP (438 MB on disk, gitignored).

    python -m examples.datasets.mac1_dmso

## Ground state and perturbative series from the Mac1 DMSO controls (`mac1_series.py`)

All 34 controls phased with the same model (the Dimple reference, waters included), no
refinement, data cut at 2.5 Å (10,635 common reflections; σ_A 0.940–0.947 per crystal).
The difference coefficients along the model phase are whitened per crystal and shell; scale,
overall and anisotropic B, bulk-solvent (k_sol, B_sol) and cell-change (a, c) regressors are
projected out per crystal; the centred matrix is decomposed.

| Component | λ | Split-half cosine | Loadings track | Protein residues with most weight |
|---|---|---|---|---|
| 1 | 9.10 | 0.90 | σ_A −0.86, B_sol +0.76, c −0.69 | B97–105 loop, A157–158, B2 |
| 2 | 4.14 | 0.77 | k_sol −0.63, σ_A +0.42 | A3, B130–133 loop, B98–104 |
| 3 | 2.73 | 0.57 | k_total −0.67 | A3–4, B105, A169, B114 |
| 4 | 1.77 | 0.38 | a +0.76 | B74, B40, A125, A161 |
| 5 | 1.31 | 0.08 | – | diffuse |

Marchenko–Pastur edge 1.11 (five components above it); split-half cosines for pure noise
0.01–0.04, so four directions reproduce between independent halves of the crystals. A
basis fitted without a crystal explains a median 23% of its whitened variance with one
component and 37% with three (noise expectation 10⁻⁴). Weight is spread evenly over waters
and protein (rms ratio 0.93–1.02). French–Wilson coefficients give the same spectrum at
this resolution. The ground state has its largest features at model waters, mostly
negative (−3 map rms): waters in the reference that the crystals do not share.

The projection changes the spectrum little: each crystal's F_model already absorbs its own
scale and bulk solvent, so the loadings' correlation with those fitted values reflects real
crystal-to-crystal differences that also move the fits (component 1 with c, component 4 with
a). Fixing scale, k_sol, B_sol and σ_A at common values would make the nuisance explicit
in the coefficients, where the projection can remove it.

    python -m examples.datasets.mac1_series extract      # 34 x ~5 s at 2.5 A
    python -m examples.datasets.mac1_series analyse

### Fitting the control series to liganded crystals (`mac1_ligand_fit.py`)

12 modelled hits drawn at random from the same deposit (bound-state occupancy 0.05–0.60,
median 0.2), phased with the common model like the controls (no ligand, 2.5 Å). The
control ground state and the first r components, fitted by least squares on each hit's own
reflections, are removed; the basis never saw a hit. Medians over the 12 hits, at the
ligand atoms (z and detection against solvent-shell background voxels away from all model
and ligand atoms; recovery against an Fcalc map of the ligand at its refined occupancy,
with the factor 2 of an in-phase difference coefficient):

| Map | Stein: recovery / z / detect@1% | FW: recovery / z / detect@1% |
|---|---|---|
| difference | 0.82 / 1.48 / 0.20 | 0.39 / 1.54 / 0.24 |
| − ground state | 0.45 / 3.75 / 0.72 | 0.22 / 4.07 / 0.73 |
| − ground − 1 component | 0.43 / 3.97 / 0.75 | 0.21 / 4.33 / 0.77 |
| − ground − 3 components | 0.42 / 4.28 / 0.79 | 0.21 / 4.72 / 0.81 |
| − ground − 4 components | 0.42 / 4.30 / 0.80 | 0.21 / 4.74 / 0.81 |
| − ground − 5 components | 0.42 / 4.30 / 0.80 | 0.21 / 4.76 / 0.80 |

The ground state carries most of the gain (z 1.5 → 3.8), the series adds about 15% more and
saturates at four components, the number that reproduce between halves of the controls.
Stein heights are twice the French–Wilson ones throughout; French–Wilson contrast is about
10% higher once the background is removed. Recovery drops from 0.82 to 0.45 when the ground
state is removed because the apo crystals already have density at the ligand site (what the
ligand displaces); the event map measures the change, not the ligand alone.

    python -m examples.datasets.mac1_ligand_fit --n 12

### Why the likelihood-fitted event maps are noisier (diagnostics in `diagnostics/mac1_event_*.py`)

Putting the control ground state (and components) into each hit's model as partial
structure factors improves the free-set likelihood a lot (median 0.54–0.84 nats per
reflection; σ_A 0.94 → 0.98), but the Stein event maps relative to that model have about
40% more background noise than simply subtracting the controls' mean coefficients
(0.044 against 0.033), at the same ligand signal. Checks, medians over the 12 hits:

| Variant | Free −log L per refl | Background sd | Ligand z | z after nuisance projection |
|---|---|---|---|---|
| subtract controls' mean, no projection | – | 0.033 | 3.55 | 3.75 |
| likelihood, D fitted per shell | −0.206 | 0.045 | 2.53 | 2.98 |
| likelihood, D fixed at 0.5 | −0.204 | 0.044 | 2.83 | 3.23 |
| likelihood, D = 0.5, power matched per shell | −0.252 | 0.045 | 2.79 | 3.17 |

The Stein response is unchanged (0.45–0.49), so noise amplification is not the cause. The
likelihood event coefficients carry a large term shaped like the model (along its phase, in
proportion to |F_model|): |F_model| explains 92% of their difference from the subtraction at
8.8 Å and 37–50% at 2.6–3 Å. Read as: the residual against σ_A·F keeps a share of the model
wherever the crystals agree with it better than the Gaussian error model assumes; the
controls carry the same term, so subtracting their coefficients cancels it whatever σ_A is.

Follow-up checks (medians over the 12 hits, background sd / ligand z):

| Variant | Background sd | z |
|---|---|---|
| hit minus controls' mean coefficients | 0.033 | 3.55 |
| likelihood, D = 0.5 | 0.044 | 2.83 |
| … with a per-shell \|F_model\| term projected out | 0.043 | 2.85 |
| … Stein response per (shell × σ(I)) cell instead of per shell | 0.045 | 2.77 |
| … raw (unprojected) ground state in the model | 0.046 | 2.40 |
| … minus the matched null (controls' mean residual, leave-one-out basis) | 0.032 | 3.51 |

Ten controls run through the same augmented model, each with a basis built without it,
have a common mean residual of rms 70–141 per shell against a noise expectation of 5–7:
the augmented model leaves the same systematic residual in every crystal (for the
subtraction route the controls' mean residual is at the noise level, 3.4–4.4). Subtracting
it from the hits' likelihood event coefficients recovers the subtraction route's
background and contrast. The residual is mostly shaped like the model at low resolution:
D = σ_A moves from 0.94 to 0.98 once the ground state is in the model, which shifts the
D·F term along the model phase.

## PanDDA-style analysis on Stein maps (`pandda_stein.py`)

A reimplementation of PanDDA's statistics (mean map, deconvolved structural spread, dataset
uncertainty, z-maps, blobs of z > 2.5 with peak ≥ 3 and ≥ 10 Å³, 1−BDC by PanDDA's
correlation rule), run with only the input maps changed: each dataset's own Dimple-refined
2mFo−DFc (FWT, the standard input); French–Wilson 2mFo−DFc against one common model with no
per-dataset refinement; and Stein full maps against the same common model. 2.5 Å; ground
state = the 34 DMSO controls (each analysed leave-one-out for false events); test = the 12
hits. Blob counts are over the unit cell, so each event appears four times (P4₃).

| | Refined 2mFo−DFc (FWT) | FW 2mFo−DFc, common model | Stein, common model |
|---|---|---|---|
| hits found | 12/12 | 12/12 | 12/12 |
| ligand z, median of per-hit means | 3.10 | 2.92 | 2.92 |
| blobs per hit dataset, median | 20 | 16 | 10 |
| hit datasets with only the ligand event (4 blobs) | 2 | 3 | 4 |
| false blobs per control | 0.35 (3 of 34 controls) | 0 (0 of 34) | 0.12 (1 of 34) |
| mean \|1−BDC − deposited PanDDA value\| | 0.022 | 0.018 | 0.008 |

Dropping per-dataset refinement (one common model for every map) removes most of the false
events on the controls, whichever coefficients are used. Between the two common-model inputs,
z at the ligand is the same; Stein maps leave fewer extra blobs in the hit datasets and
their 1−BDC values sit closer to the deposited PanDDA analysis (which used refined
2mFo−DFc maps over many more datasets); the false-event difference on the controls is one
event. PanDDA itself could not be installed here.

### PanDDA-style analysis at full resolution (1.05 Å, 0.5 Å grid)

| | Refined 2mFo−DFc (FWT) | FW 2mFo−DFc, common model | Stein, common model |
|---|---|---|---|
| hits found | 12/12 | 10/12 | 9/12 |
| ligand z, median of per-hit means | 5.42 | 4.50 | 4.46 |
| false blobs per control | 0.12 (1 of 34) | 0 | 0 |
| mean \|1−BDC − deposited value\| | 0.008 | 0.013 | 0.032 |

At atomic resolution per-dataset refinement wins: the common-model maps lose the weakest
hits (1−BDC 0.05–0.09). Stein and French–Wilson on the common model are level. Event counts
and z depend on the grid (on a 0.5 Å grid the 2.5 Å Stein run gives z 3.32 and 14 blobs per
hit dataset instead of 2.92 and 10), so families are only compared on a common grid.

## Composite omit maps on all entries (`composite_omit.py --windows all`)

Everything that is not protein omitted throughout; protein omitted in 20 groups; full data.
Correlation with Fcalc of the complete deposited model over the cell and over the protein
region; per residue, the fraction where Stein's local correlation beats raw French–Wilson
(bootstrap 95% interval) and the median difference.

| Entry | Cell: FW / FW clip / Stein | Protein: FW / Stein | Stein wins | Median ΔCC |
|---|---|---|---|---|
| 9rrl | 0.591 / 0.720 / 0.772 | 0.662 / 0.815 | 1.00 [1.00, 1.00] | +0.130 |
| 3r04 | 0.770 / 0.758 / 0.810 | 0.877 / 0.889 | 0.53 [0.47, 0.59] | +0.0002 |
| 6ql8 | 0.811 / 0.810 / 0.834 | 0.881 / 0.888 | 0.58 [0.52, 0.65] | +0.0006 |
| 1rqw | 0.817 / 0.808 / 0.839 | 0.908 / 0.911 | 0.42 [0.36, 0.49] | −0.0004 |
| 4hew | 0.825 / 0.809 / 0.834 | 0.868 / 0.873 | 0.62 [0.56, 0.68] | +0.0009 |
| 5eh5 | 0.813 / 0.796 / 0.821 | 0.851 / 0.853 | 0.35 [0.30, 0.41] | −0.0012 |
| 6ekx | 0.797 / 0.792 / 0.805 | 0.850 / 0.847 | 0.07 [0.05, 0.10] | −0.0047 |
| 1a6m | 0.806 / 0.763 / 0.812 | 0.824 / 0.827 | 0.56 [0.48, 0.64] | +0.0007 |
| 5yrk | 0.828 / 0.784 / 0.830 | 0.866 / 0.866 | 0.45 [0.39, 0.51] | −0.0002 |
| 3d92 | 0.856 / 0.824 / 0.858 | 0.884 / 0.884 | 0.34 [0.28, 0.40] | −0.0008 |
| 3hs4 | 0.853 / 0.839 / 0.853 | 0.875 / 0.875 | 0.37 [0.31, 0.43] | −0.0010 |
| 3ks3 | 0.857 / 0.823 / 0.854 | 0.881 / 0.878 | 0.24 [0.19, 0.29] | −0.0019 |
| 5kxv | 0.886 / 0.858 / 0.888 | 0.910 / 0.911 | 0.62 [0.56, 0.67] | +0.0005 |
| 4i8h | 0.869 / 0.797 / 0.872 | 0.897 / 0.897 | 0.28 [0.22, 0.34] | −0.0010 |

Only 9rrl shows a large gain. On the other 13 entries the Stein composite correlates at
least as well over the cell in 12 (by up to 0.04, largest where more non-protein density was
omitted), the protein region is level, and per residue French–Wilson is ahead by about 0.001
in seven entries and Stein in three. σ-clipping hurts French–Wilson on clean data, so raw
French–Wilson is the baseline there.

## Weak serial screen with damped height maps (`serial_screen.py`)

Deposited models are used as deposited, with no refinement. Alternate conformations are stripped to the highest-occupancy conformer, and the deleted conformers form a truth set. Variant a omits hets and keeps waters; variant b omits waters too. The omitted groups of each class are split into two folds at random. Anything fitted on one fold is scored on the other (the audit fold). Detection uses the random-field threshold at an expected Euler characteristic of 0.05. Heights are compared with the Fcalc map of the omitted atoms. 2G38 uses wavelength 1 only, and the deposited model gives R 0.32 against it (0.247 deposited), so its anisotropy is not modelled. 2G38 has no free-set transfer.

The Bayes-damped map scales each shell of the Stein coefficients by

$$g_s = \frac{q^2 A}{1 + q^2 P}\,\frac{a_s}{\sigma_s^2}$$

with $A = \sum_s N_s a_s$ and $P = \sum_s N_s a_s^2/\sigma_s^2$. It is built on a B-bank and interpolated with the local model B. Variant i uses the noise-only $\sigma_s^2$, equal to $(1 - R_s/R_\infty)$ times the shell variance; variant ii uses noise plus clutter. The closed form is checked against numerical minimisation in `tests/test_bayes_damping.py`.

Heights, variant b, bias/RMSE in e/Å³ averaged over the two folds (truth mean in brackets):

| entry · class | FW | Stein | Tweedie/φ | Newton λ̂ | Bayes i | Bayes ii |
|---|---|---|---|---|---|---|
| 7BHK water (1.01) | −0.74/0.75 | −0.40/0.42 | −0.44/0.46 | −0.38/0.43 | −0.37/0.39 | −0.43/0.44 |
| 7BHK alt (0.50) | −0.34/0.36 | −0.15/0.21 | −0.16/0.22 | −0.19/0.25 | −0.23/0.26 | −0.18/0.23 |
| 6PRY water (0.80) | −0.59/0.63 | −0.30/0.35 | −0.34/0.38 | −0.31/0.38 | −0.36/0.40 | −0.41/0.45 |
| 6PRY ligand (1.29) | −0.88/0.92 | −0.33/0.39 | −0.35/0.39 | −0.33/0.40 | −0.33/0.38 | −0.22/0.31 |
| 6PRY alt (0.39) | −0.28/0.30 | −0.13/0.21 | −0.15/0.22 | −0.16/0.23 | −0.17/0.23 | −0.18/0.25 |
| 9SIG water (1.05) | −0.73/0.74 | −0.30/0.32 | −0.34/0.36 | −0.33/0.34 | −0.36/0.37 | −0.38/0.42 |
| 9SIG Fe (5.55) | −3.33/3.33 | −0.42/0.43 | −0.53/0.54 | −0.65/0.65 | −0.46/0.46 | −0.39/0.40 |
| 9RRL water (0.74) | −0.50/0.51 | −0.20/0.22 | −0.26/0.27 | −0.22/0.26 | −0.22/0.24 | −0.32/0.34 |
| 9RRL alt (0.34) | −0.25/0.27 | −0.15/0.20 | −0.16/0.21 | −0.18/0.23 | −0.18/0.22 | −0.18/0.22 |
| 2G38 water (1.07) | −0.81/0.84 | +0.18/0.76 | +0.09/0.76 | −0.31/0.52 | −0.06/0.52 | −0.13/0.50 |

q table: the prior RMS height $q_H$ in e/Å³, fitted on fold 1 / fold 2 (variant b, noise plus clutter). "vis." is the visible fraction $q^2P/(1+q^2P)$ at the class median local B.

| entry · class | $q_H$ empirical Bayes | $q_H$ best on audit fold | $q_H$ Newton-equivalent (audit-best λ) | vis. (EB) | λ fit |
|---|---|---|---|---|---|
| 7BHK water | 0.65 / 0.66 | ≥6.5 (grid edge) | ∞ (level 1.18) | 0.96 | 0.05 |
| 6PRY water | 0.49 / 0.50 | ≥4.9 (edge) | ∞ (1.20) | 0.93 | 0.05 |
| 6PRY alt | 0.32 / 0.27 | 3.2 / 2.7 | 2.1 | 0.86 / 0.82 | 0.1 |
| 9SIG water | 0.77 / 0.76 | ≥7.6 (edge) | ∞ (1.09) | 0.97 | 0.05 |
| 9RRL water | 0.48 / 0.46 | ≥4.6 (edge) | ∞ (1.20) | 0.95 | 0.05 |
| 9RRL alt | 0.23 / 0.21 | 2.3 / 0.45 | 2.4 / 0.31 | 0.84 / 0.81 | 0.15 / 0.1 |
| 2G38 water | 1.22 / 1.14 | 0.92 / 0.91 | 0.66 | 0.84 / 0.82 | 0.15 |

Where the coefficients are calibrated (σ_A 0.83–0.94), every calibrated family is still 10–40% low against the omit truth. The shortfall is a bias shared by all families. Absorption of the omitted density by the deposited neighbours, and the solvent mask filling the vacated sites, are the likely causes; neither has been tested yet. Damping can only add to it. Empirical Bayes keeps 82–100% of the height. The audit fold prefers no damping (its best $q_H$ sits at the grid edge). The Newton trial constant runs to the bottom of its grid, where it anti-damps (1.06–1.21 times Stein) to offset the bias.

2G38 (σ_A 0.65, anisotropy not modelled) is the one entry where damping is justified. Stein overshoots there, and Bayes ii cuts the water RMSE from 0.76 to 0.50. Its empirical-Bayes $q_H$ (1.2) agrees with the audit-best value (0.9) to within about 30%, while the Newton-equivalent (0.66) is lower. Where Bayes beats Stein on the calibrated entries, the gain comes from the matched-filter shape, not from the damping.

Decision rule (fixed before the results; FW mFo−DFc is the reference):

| criterion | 7BHK | 6PRY | 9SIG | 9RRL | 2G38 | verdict |
|---|---|---|---|---|---|---|
| 1a false peaks ×½ at matched recovery | 2→0 (a) with ion detection 1.0→0.83; b 0→0 | 0→0 | 26/20→18/14 (×1.4) | FW collapsed; GM 0 false with water detection 0.25 vs 0.02 | 2→0 (a) | – |
| 1b effective resolution at 0.25 improves ≥0.1 Å | ≤0.03 Å | ≤0.02 Å or worse | GM a: 0.11 (fold 1) / 0.08 (fold 2) | ≤0.04 Å | 0.25 not reached | – |
| entry passes criterion 1 | fail | fail | fail (audit fold 0.08 Å) | pass (FW σ-outlier failure, removed by clipping) | fail | 1 of 5 |
| 2 ≥3 of 5 including 7BHK and 6PRY | | | | | | **fail** |
| 3 holds on the audit fold | | | fold 1 only | yes | | **fail** |

The scope is therefore the Acta Cryst theory-and-diagnostics paper. Intermediate results are in `data/serial_screen/` (JSON per entry and variant, plus per-atom heights in `*_probes.npz`).

### Anisotropic arm on 2G38 (`aniso_arm.py`)

The serial screen's client is isotropic throughout. Here the same stripped model (variant b) is refitted with the `IntensityFModel` engine, and the Stein heights are recomputed on the screen's probes. Water heights: 72 atoms, truth 1.07 e/Å³.

| arm | anisotropy carried by | σ_A by shell | NLL/refl work / free | Stein water bias/RMSE |
|---|---|---|---|---|
| serial screen (`IntensityModel`) | nothing | 0.52–0.77 | – | +0.18 / 0.76 |
| engine, isotropic Σ_W | model-side k_anisotropic (ΔB 132 Å²) | 0.81–0.97 | 5.477 / 5.511 | −0.30 / 0.43 |
| engine, default | Σ_W tensor (ΔB 82 Å²) plus M_A, M_β | 0.42–0.93, directional sd 0.05–0.10 | 5.539 / 5.540 | +0.12 / 0.49 |

Carrying the anisotropy either way removes most of the Stein water error, to about the level the Bayes-damped map reached on the isotropic fit (0.50). On this entry the default (Σ_W carries the anisotropy) loses 0.028 nats per free reflection to the model-side scale. Its M_A and M_β both sit at the bound (eigenvalue 0.50 along b*), so the tensor range limits the fit. R against the default engine is not comparable (0.46), because its F_model carries no anisotropy. The two ions (n = 2) overshoot by about 2 e/Å³ in every arm.

#### Anisotropy carriers, corrected

The earlier engine default held `k_anisotropic` isotropic on the grounds that it is degenerate with an anisotropic Σ_W. It is not: Σ_W divides the observations as well as the model. The real degeneracy is `k_anisotropic` with a directional σ_A, because the model enters only as σ_A·k·|F_c|. The engine now keeps the Σ_W tensor for the data anisotropy and lets `PHRIDGE_MODEL_ANISOTROPY` choose the model-side carrier. The default `scale` frees `k_anisotropic`. `sigma_a` holds it isotropic and fits anisotropic-B tensors on σ_A and β, of the form exp(−¼ sᵀΔB_A s). These replace the earlier bounded √(ŝᵀMŝ) form. Results for variant b, with NLL per reflection (work / free):

| entry · arm | Σ_W | model side | NLL work / free | σ_A spread within shell | Stein water bias/RMSE, resolution bins | Stein water bias/RMSE, SNR bins |
|---|---|---|---|---|---|---|
| 2G38 · old default | tensor | √(ŝᵀMŝ), saturated | 5.539 / 5.540 | 0.05–0.10 | +0.12 / 0.49 | – |
| 2G38 · scalar Σ_W | scalar | k_anisotropic (ΔB 132 Å²) | 5.477 / 5.511 | ≤0.02 | −0.30 / 0.43 | −0.25 / 0.49 |
| 2G38 · `scale` (new default) | tensor | k_anisotropic | **5.378 / 5.402** | ≤0.02 | −0.27 / 0.39 | −0.39 / 0.52 |
| 2G38 · `sigma_a` | tensor | ΔB_A eigenvalues −51/−26/+77 Å² | 5.427 / 5.433 | 0.12–0.32 | −0.15 / 0.37 | −0.33 / 0.53 |
| 9SIG · scalar Σ_W | scalar | k_anisotropic (ΔB ≈ 7 Å²) | 11.827 / 11.921 | ≤0.01 | −0.24 / 0.27 | −0.17 / 0.23 |
| 9SIG · `scale` | tensor | k_anisotropic | 11.826 / 11.915 | ≤0.01 | −0.24 / 0.27 | −0.17 / 0.23 |
| 9SIG · `sigma_a` | tensor | ΔB_A −4/−1/+5 Å² | 11.831 / 11.916 | 0.02–0.11 | −0.24 / 0.26 | −0.17 / 0.22 |

On 2G38 the new default improves the free NLL by 0.14 nats per reflection over the old default. It also beats the B-form σ_A tensor by 0.03, although the two are degenerate in the Rice term; the cause of that gap has not been established. The ΔB_A tensor no longer saturates. 9SIG, which is nearly isotropic, is unchanged across arms, as it should be. Binning the Stein response on noise-to-prior ratio helped the 9SIG waters (0.27 → 0.23) but hurt the 2G38 waters (0.39 → 0.52) and the 9SIG iron (+0.16 → +0.68 e/Å³ bias). It is therefore opt-in (`stein_basis="snr"`), and resolution shells remain the default.

### Ligand screen redone with the engine nuisance fit

`stein_ligand_benchmark.py --client engine` fits the nuisances with `IntensityFModel`: Σ_W tensor, free β, `k_anisotropic` free, and mmtbx bulk-solvent scaling followed by the NLL k_mask. The maps come from the same op, and `--client model` reproduces the table above exactly. Difference-map peak/rms (model client → engine):

| Entry | Waters | FW mFo−DFc | Stein c/R | GM (residual) |
|---|---|---|---|---|
| 3hs4 | removed | 9.0 → 9.7 | 8.9 → 9.9 | 9.4 → 10.6 |
| 3hs4 | kept | 11.1 → 13.8 | 11.1 → 13.9 | 11.7 → 13.9 |
| 3d92 | removed | 6.2 → 6.7 | 6.3 → 6.6 | 5.8 → 6.3 |
| 3d92 | kept | 9.6 → 11.9 | 9.7 → 11.8 | 8.5 → 10.4 |
| 3ks3 (apo, both sites) | both | ≤1.5 either way | ≤1.5 either way | ≤1.2 either way |

Recovery ratios (model → engine) fall: Stein full 1.07 → 0.95 and 1.11 → 0.95 on 3hs4, and 0.97 → 0.88 and 1.04 → 0.92 on 3d92. On 3d92 (waters removed) the Stein difference density at the CO₂ atoms is unchanged (0.166 in both). What moves is the protein density in the full map, the ratio's denominator, which rises 10%: the engine's σ_A is higher (0.96–0.98 against 0.93–0.97) and its overall scale differs by about 8%. The contrast gain is real, since the ligand peak stays put and the difference-map rms drops. The recovery change is a shift in the protein reference, not in the ligand.

The gain is not anisotropy: the Σ_W tensor is 1–2 Å² and the scale anisotropy under 1 Å² on these entries. Ablations on the two waters-removed entries (β tied, NLL k_mask off, scalar Σ_W) leave the FW and Stein numbers unchanged to two decimals. That leaves the remaining difference between the clients, the mmtbx bulk-solvent and scale fit and the σ_A fit, as the source; the two have not been separated.

### Composite omit with Tweedie, damped Newton and Tweedie/φ(B)

These are per-residue median ΔCC against raw FW, with 95% bootstrap intervals (20 omit groups). 4i8h is still running.

| Entry | Stein | Tweedie | Newton λ=0.25 | Newton λ=0.5 | Tweedie/φ(B) |
|---|---|---|---|---|---|
| 9rrl | +0.130 | +0.126 | +0.138 | +0.142 | **+0.143** [+0.130, +0.150] |
| 3ks3 | −0.002 | −0.011 | −0.003 | −0.002 | −0.000 [−0.001, +0.000] |
| 3d92 | −0.001 | −0.008 | −0.003 | −0.002 | +0.000 [−0.000, +0.000] |
| 3hs4 | −0.001 | −0.012 | −0.002 | −0.002 | +0.001 [−0.000, +0.001] |
| 5kxv | +0.001 | −0.005 | −0.001 | −0.001 | +0.001 [+0.000, +0.001] |

Tweedie/φ(B) is the best family on every entry. On clean data it ties raw FW, and on 9rrl it is the largest gain. Uncalibrated Tweedie loses on clean data, which is the shrinkage the φ(B) calibration undoes.

### 6PRY through the engine fit (`serial_screen.py --client engine`)

The engine fit has a Σ_W tensor, free β and `k_anisotropic` free. 6PRY has a modest anisotropy, ΔB ≈ 12 Å² in both Σ_W and the scale. Free NLL is 9.08 (a) and 9.11 (b), and R 0.222/0.246 (a). Effective resolution where the relative correlation falls to 0.25, fold 1 / fold 2 (Å):

| variant | client | FW | Tweedie | Tweedie/φ | GM |
|---|---|---|---|---|---|
| a | isotropic | 1.82 / 1.99 | 1.82 / 1.98 | 1.82 / 1.97 | 1.90 / 1.97 |
| a | engine | 1.77 / 1.81 | 1.77 / 1.81 | 1.75 / 1.80 | **1.67 / 1.77** |
| b | isotropic | 1.81 / 1.86 | 1.81 / 1.86 | 1.81 / 1.85 | 1.81 / 1.87 |
| b | engine | 1.75 / 1.76 | 1.74 / 1.76 | 1.71 / 1.74 | **1.66 / 1.67** |

With the engine fit, the GM matched filter gains 0.09–0.10 Å over FW in variant b on both folds, and 0.10 / 0.04 Å in variant a. That sits at the 0.1 Å threshold of decision criterion 1b. The engine fit itself moves every family by 0.05–0.19 Å. Heights barely change. Stein still halves the FW bias, and the VRB chromophore comes back at −0.28/0.35 e/Å³ against a truth of 1.29. No family produces false peaks above the random-field threshold. Stein detects fewer omitted atoms than FW, and Tweedie/φ detects the most ligand atoms (0.86–0.90 against FW 0.79–0.83). Empirical-Bayes damping again keeps 82–98% of the height.

Under free β the damped-Newton family as written (P = k σ_A²/((1 − σ_A²) ε Σ_W)) is not the Tweedie map at λ = 1. The built-in check shows this (gradient–Tweedie correlation 0.92–0.94), so the engine-client Newton rows are not used.

### Damped Newton on the engine fit (all five entries)

The Newton prior precision now uses the fitted β when β is free, P = (4|1)σ_A²/(β ε Σ_W). The built-in checks pass on every entry and variant: the gradient–Tweedie correlation is 1.000000, and Newton at λ = 1 matches Tweedie to 1e-15. Heights are bias/RMSE in e/Å³, variant b except where marked. "Newton λ̂" uses λ fitted on the other fold.

| entry · class (truth) | FW | Stein | Tweedie/φ | Newton 0.25 | Newton 0.5 | Newton λ̂ | λ̂ |
|---|---|---|---|---|---|---|---|
| 7BHK ion, variant a (2.19) | −1.39/1.41 | −0.45/0.50 | −0.60/0.62 | −0.87/0.88 | −1.13/1.14 | **−0.34/0.41** | 0.05 |
| 7BHK water (1.01) | −0.69/0.70 | −0.30/0.33 | −0.36/0.38 | −0.48/0.49 | −0.58/0.59 | −0.26/0.35 | 0.05 |
| 6PRY ligand (1.29) | −0.86/0.90 | −0.28/0.35 | −0.30/0.35 | −0.59/0.62 | −0.73/0.77 | −0.27/0.36 | 0.05 |
| 6PRY water (0.80) | −0.59/0.63 | −0.31/0.36 | −0.35/0.39 | −0.46/0.49 | −0.54/0.57 | −0.31/0.38 | 0.05 |
| 9SIG Fe (5.55) | −3.13/3.13 | +0.16/0.19 | **+0.02/0.10** | −1.64/1.64 | −2.47/2.47 | −0.09/0.11 | 0.05 |
| 9SIG water (1.05) | −0.71/0.73 | −0.24/0.27 | −0.30/0.32 | −0.50/0.51 | −0.62/0.63 | −0.27/0.29 | 0.05 |
| 9RRL water (0.74) | −0.49/0.50 | **−0.16/0.19** | −0.25/0.26 | −0.35/0.35 | −0.43/0.43 | −0.18/0.21 | 0.05 |
| 2G38 water (1.07) | −0.81/0.82 | **−0.27/0.39** | −0.37/0.48 | −0.66/0.69 | −0.75/0.77 | −0.53/0.63 | 0.05/0.1 |
| alt conformers (all) | – | – | – | – | – | ≈ Stein | 0.1–0.15 |

Fixed damping at λ = 0.25 or 0.5 always lands between FW and Stein. The cross-fitted λ goes to the bottom of the scan (0.05) for every class except alternate conformers. There Newton runs 1.06–1.31 times the Stein level and matches or beats Stein on ions and metals; on waters it ties or trails. Newton maps detect the same atoms as Stein and FW, with no false peaks, and their effective resolution equals FW's to within 0.02 Å.

### 6PRY chromophore omit figure (`chromophore_omit_figure.py`)

The chain B chromophore (VRB, 43 atoms) is omitted at 1.50 Å. The figure shows the engine fit, with sections through the chromophore plane on a shared e/Å³ scale and present model atoms drawn as sticks (`data/chromophore_figure/6pry_vrb_omit_context.png`). The top row is difference maps, the bottom row full maps. Mean density over the 43 chromophore atoms and over the 150 present protein atoms within 6 Å:

| Full map | Present atoms | Omitted chromophore | Omitted / present |
|---|---|---|---|
| Truth (Fcalc of model + VRB) | 1.14 | 1.15 | 1.01 |
| FW 2mFo−DFc | 1.12 | 0.91 | 0.82 |
| Stein full | 1.14 | 1.17 | 1.03 |

Difference maps at the chromophore atoms: truth 1.45, FW 0.50, Stein 1.19 e/Å³. The residual after least-squares rescaling of FW onto Stein (2.19 for difference maps, 1.19 for full maps) is featureless, with correlation 0.05 with the truth. Stein therefore removes the model bias of 2mFo−DFc on the omitted part while leaving the present atoms unchanged.
