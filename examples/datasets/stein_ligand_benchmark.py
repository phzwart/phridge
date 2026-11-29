"""Ligand recovery in Stein-corrected maps versus classical 2mFo-DFc, on deposited intensities.

Benchmark design: take the deposited model as is, remove ligands and waters, fit
sigma_A against the intensities, and build maps. No refinement. Density is read at
the omitted ligand atoms and at protein atoms near the ligand. Each map is put on a
common footing by the ratio

    recovery = [map(ligand) / map(protein)] / [Fcalc(ligand) / Fcalc(protein)],

where Fcalc is the complete deposited model (ligand, waters and all) at the same
resolution. 1.0 means the ligand comes back at the height the deposited model gives
it relative to its surroundings; omitted features are typically under-recovered by
model-biased maps.

Maps compared (all from the same sigma_A and model):

* ``read``        classical 2mFo-DFc, Fo = sqrt(max(I, 0)), Rice/Woolfson m
* ``posterior``   2<Fm> - DFc, the intensity-posterior analogue (Tweedie, no Stein)
* ``stein``       D Fc + c / R_shell (Tweedie difference over the per-shell Stein response)

and the matching difference maps (``*_diff``), whose ligand height is read against
the protein height of the full map of the same family.

    python -m examples.datasets.stein_ligand_benchmark 3hs4 3d92
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import maptbx, xray  # noqa: F401
import iotbx.pdb  # noqa: F401
import mmtbx.model  # noqa: F401

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from examples.datasets.deposited_intensities import fetch

LIGANDS = {"3hs4": ["AZM"], "3d92": ["CO2"]}
REMOVE = {"HOH", "GOL", "AZM", "CO2", "EDO", "SO4", "DMS"}


def _split_model(pdb_path: Path, ligands: list[str], out_path: Path):
    pdb_inp = iotbx.pdb.input(file_name=str(pdb_path))
    h = pdb_inp.construct_hierarchy()
    cs = pdb_inp.crystal_symmetry()
    asc = h.atom_selection_cache()
    not_h = "not (element H or element D)"
    lig_sel = asc.selection(f"({' or '.join(f'resname {r}' for r in ligands)}) and {not_h}")
    keep_sel = asc.selection(
        f"not ({' or '.join(f'resname {r}' for r in sorted(REMOVE))}) and {not_h}"
    )
    lig_xyz = h.select(lig_sel).atoms().extract_xyz()
    omit = h.select(keep_sel)
    omit.write_pdb_file(str(out_path), crystal_symmetry=cs)
    # protein atoms within 8 A of the ligand, heavy atoms only
    prot = h.select(asc.selection(f"protein and {not_h}"))
    pxyz = np.asarray(prot.atoms().extract_xyz())
    lxyz = np.asarray(lig_xyz)
    near = np.min(np.linalg.norm(pxyz[:, None, :] - lxyz[None, :, :], axis=2), axis=1) < 8.0
    full_xrs = pdb_inp.xray_structure_simple(crystal_symmetry=cs)
    return cs, lxyz, pxyz[near], full_xrs, int(lig_sel.count(True)), int(near.sum())


def _values(coeffs, cs, xyz: np.ndarray) -> np.ndarray:
    fft = coeffs.fft_map(resolution_factor=0.25)
    fft.apply_volume_scaling()
    m = fft.real_map_unpadded()
    uc = cs.unit_cell()
    return np.array([maptbx.eight_point_interpolation(m, uc.fractionalize(tuple(p))) for p in xyz])


def run(pdb_id: str, out_dir: Path) -> dict:
    from phridge.client.intensity.cli import from_files

    pdb_path, mtz_path = fetch(pdb_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    omit_pdb = out_dir / f"{pdb_id}_omit.pdb"
    cs, lig, prot, full_xrs, n_lig, n_prot = _split_model(pdb_path, LIGANDS[pdb_id], omit_pdb)

    m = from_files(str(omit_pdb), str(mtz_path), target="intensity", device="cpu", use_bulk_solvent=True)
    m.estimate_sigma_a()
    res = m.compute_all_map_coefficients()
    _, read_full, read_diff = m.compute_map_coefficients(weighted=True, from_gradient=False)

    i_obs = m.i_obs
    fcalc = i_obs.structure_factors_from_scatterers(full_xrs, algorithm="direct" if full_xrs.scatterers().size() < 200 else "fft").f_calc()
    truth = _values(fcalc, cs, lig).mean() / _values(fcalc, cs, prot).mean()

    families = {
        "read": (read_full, read_diff),
        "posterior": (res["model"], res["difference"]),
        "stein": (res["stein_full"], res["stein_difference"]),
    }
    out: dict = {"pdb_id": pdb_id, "ligand": LIGANDS[pdb_id], "n_ligand_atoms": n_lig, "n_protein_atoms_near": n_prot,
                 "truth_ratio": round(float(truth), 4)}
    for name, (full, diff) in families.items():
        p_full = _values(full, cs, prot).mean()
        l_full = _values(full, cs, lig).mean()
        l_diff = _values(diff, cs, lig).mean()
        out[name] = {
            "full_recovery": round(float(l_full / p_full / truth), 3),
            "diff_recovery": round(float(l_diff / p_full / truth), 3),
            "protein_height": round(float(p_full), 4),
        }
    out["stein_shells"] = [
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
        for row in res["stats"].get("stein_shells", [])
    ]
    (out_dir / f"{pdb_id}_stein_benchmark.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Ligand recovery: Stein vs 2mFo-DFc on deposited intensities")
    p.add_argument("ids", nargs="*", default=list(LIGANDS))
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "data" / "stein_benchmark"))
    args = p.parse_args(argv)
    for pid in args.ids:
        r = run(pid.lower(), Path(args.out))
        shells = r.pop("stein_shells")
        print(json.dumps(r))
        print("  shell  sigmaA  R_acen  R_cen(n)")
        for row in shells:
            print(f"  {row['shell']:5d}  {row['sigma_a']:.3f}  {row['R_acentric']:.3f}  "
                  f"{row['R_centric']:.3f}({row['n_centric']}{'p' if row['centric_pooled'] else ''})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
