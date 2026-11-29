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

## Ligand recovery benchmark (Stein-corrected maps)

`stein_ligand_benchmark.py` removes the ligand and all waters from the
deposited model, fits σ_A against the intensities, makes maps without any
refinement, and reads density at the omitted ligand atoms relative to protein
atoms within 8 Å. The same ratio from an Fcalc map of the complete deposited
model sets the reference, so 1.0 is full recovery.

```bash
python -m examples.datasets.stein_ligand_benchmark 3hs4 3d92
```

| Entry | Ligand | 2mFo−DFc | posterior 2⟨Fm⟩−DFc | D·Fc + c/R | mFo−DFc | posterior ⟨Fm⟩−DFc | c/R |
|---|---|---|---|---|---|---|---|
| 3hs4 | acetazolamide | 0.93 | 0.84 | 1.07 | 0.46 | 0.42 | 1.06 |
| 3d92 | CO₂ | 0.84 | 0.79 | 0.97 | 0.39 | 0.37 | 0.90 |

The first three columns are full maps; the last three are difference maps,
read against the protein height of the full map of the same family. The
classical and posterior difference maps return the omitted ligand at about
half height, the factor R; the Stein-corrected maps return it at full height.
