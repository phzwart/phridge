"""Ground state plus a perturbative series from the Mac1 DMSO controls, against one model.

Step 1 (``extract``): every control is phased with the same model (the shared Dimple
reference, waters included), with no refinement; scale, bulk solvent and sigma_A are
fitted per crystal against its intensities. Stored per crystal: Stein difference and full
coefficients, French–Wilson mFo-DFc on the same F_model, D|F_model| and the per-reflection
sigma_A. All 34 controls are in the reference indexing setting (CC with the model 0.37-0.41
against 0.17-0.21 for k,h,-l).

Step 2 (``analyse``), on the reflections common to all crystals, with x_kh the component of
crystal k's difference coefficient along the common model phase (the part the data
determine; the out-of-phase part, which includes first-order rigid-body shifts, is not
seen):

* nuisance: per crystal, the scale term D|F|, the overall-B term s^2 D|F| and the six
  anisotropic terms s_i s_j D|F| are projected out by least squares;
* whitening: each crystal and shell is divided by its residual rms, so noise has unit
  variance and good crystals are not outweighed by poor ones;
* ground state: the mean over crystals of x (the systematic part: what the model misses
  in every crystal);
* series: SVD of the centred, whitened matrix (K crystals by N reflections). Under pure
  noise the eigenvalues of X X^T / N lie below the Marchenko–Pastur edge (1 + sqrt(K/N))^2;
  components above it are kept;
* cross-fitting: the crystals are split in half several times, the basis is fitted on
  each half, and the principal angles between the two subspaces show which directions
  reproduce; held-out crystals report the variance a basis fitted without them explains;
* localization: each component is mapped to real space (coefficients times the model
  phase) and its rms is read per residue.

    python -m examples.datasets.mac1_series extract            # 2.5 A cutoff by default
    python -m examples.datasets.mac1_series analyse
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import maptbx, xray  # noqa: F401
import iotbx.pdb  # noqa: F401
import mmtbx.model  # noqa: F401

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from examples.datasets.mac1_dmso import DEFAULT_DIR as DMSO_DIR
from examples.datasets.stein_ligand_benchmark import french_wilson_maps

REF = DMSO_DIR / "UCSF-P0110" / "UCSF-P0110_phenix_refined_dimple-input.pdb"
WORK = Path(__file__).resolve().parent / "data" / "mac1_series"


def extract(ids: list[str], d_min: float | None, work: Path = WORK, mtz_dir: Path = DMSO_DIR) -> None:
    from phridge.client.intensity.cli import from_files

    work.mkdir(parents=True, exist_ok=True)
    for d in ids:
        dest = work / f"{d}.npz"
        if dest.exists() and "fw_full" in np.load(dest).files:
            continue
        t0 = time.time()
        m = from_files(str(REF), str(mtz_dir / d / f"{d}_original.mtz"), target="intensity", device="cpu",
                       use_bulk_solvent=True, d_min=d_min)
        m.estimate_sigma_a()
        res = m.compute_all_map_coefficients(gauss_markov=False)
        fw_full, fw_diff, _ = french_wilson_maps(m)
        io = m.i_obs
        mt = io.match_indices(fw_diff)
        fwd = np.zeros(io.size(), complex)
        fwf = np.zeros(io.size(), complex)
        pr = np.asarray(mt.pairs())
        fwd[pr[:, 0]] = np.asarray(fw_diff.data())[pr[:, 1]]
        fwf[pr[:, 0]] = np.asarray(fw_full.data())[pr[:, 1]]
        np.savez_compressed(
            dest, hkl=np.asarray(io.indices(), dtype=np.int32), d=np.asarray(io.d_spacings().data()),
            centric=np.asarray(io.centric_flags().data(), bool),
            stein_diff=np.asarray(res["stein_difference"].data()), stein_full=np.asarray(res["stein_full"].data()),
            fw_diff=fwd, fw_full=fwf, f_model=np.asarray(m.f_model.data()), sigma_a=np.asarray(m.sigma_a_per_refl),
            k_total=m.k_total, k_sol=m.k_sol, b_sol=m.b_sol, cell=np.asarray(io.unit_cell().parameters()))
        print(f"{d}: {io.size()} reflections, mean sigma_A {np.mean(m.sigma_a_per_refl):.3f}, "
              f"k_sol {m.k_sol:.2f} B_sol {m.b_sol:.0f}, {time.time() - t0:.0f}s", flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Mac1 DMSO controls: ground state and perturbative series")
    p.add_argument("step", choices=["extract", "analyse"])
    p.add_argument("--ids", nargs="*")
    p.add_argument("--d-min", type=float, default=2.5, dest="d_min",
                   help="resolution cutoff applied on loading (scale, bulk solvent and sigma_A fitted on it)")
    args = p.parse_args(argv)
    ids = args.ids or json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    if args.step == "extract":
        extract(ids, args.d_min)
    else:
        from examples.datasets.mac1_series_analysis import analyse

        analyse(ids)
    return 0


if __name__ == "__main__":
    sys.exit(main())
