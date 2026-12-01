"""Is there a ligand? The hit's density at the ligand site against the same site in the DMSO controls.

For the hit and every DMSO control, the same ground-state median model (placed in each crystal's
cell, site waters removed) phases the crystal's own data; the difference map (French-Wilson
mFo-DFc, Stein c/R and the Gauss-Markov filter) is z-scored over the cell and read at the ligand
atoms (fractional coordinates of the hit's ligand-bound conformer, so the site moves with the cell).
Read-outs per crystal: mean z at the ligand atoms, and the correlation of the map with the ligand
template (Fcalc of the ligand at full occupancy) inside 2 A of the ligand atoms. The controls give
the null distribution: what this site looks like in crystals with no ligand.

    python -m examples.datasets.mac1_site_null UCSF-P1913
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

from examples.datasets.maxent_screen import _grid_map, _interp
from examples.datasets.mac1_lowocc_figure import DMSO, HITS, OUT, median_model
from examples.datasets.stein_ligand_benchmark import french_wilson_maps


def site_readout(mtz: Path, cs, lig_frac: np.ndarray, lig_rows: list, tag: str) -> dict:
    from cctbx.array_family import flex

    from phridge.client.intensity.cli import from_files
    from phridge.contrib.intensity_ll.maxent import distance_to_sites
    from phridge.contrib.intensity_ll.stein import equal_count_shells

    lig_xyz = np.asarray(cs.unit_cell().orthogonalize(flex.vec3_double([tuple(r) for r in lig_frac])))
    model_path, _ = median_model(cs, lig_xyz, OUT / f"null_{tag}.pdb")
    model = iotbx.pdb.input(file_name=str(model_path)).construct_hierarchy()
    m = from_files(str(model_path), str(mtz), target="intensity", device="cpu", use_bulk_solvent=True)
    m.estimate_sigma_a()
    res = m.compute_all_map_coefficients(gauss_markov=False)
    _, fw_diff, _ = french_wilson_maps(m)
    io = m.i_obs
    n = io.size()
    pr = np.asarray(io.match_indices(fw_diff).pairs())
    fwd = np.zeros(n, complex)
    fwd[pr[:, 0]] = np.asarray(fw_diff.data())[pr[:, 1]]
    stein = np.asarray(res["stein_difference"].data(), np.complex128)
    d = np.asarray(io.d_spacings().data(), np.float64)
    s2 = 1 / d**2
    g_ = maptbx.crystal_gridding(cs.unit_cell(), d_min=float(d.min()), resolution_factor=1 / 3, space_group_info=cs.space_group_info())
    n_real = g_.n_real()

    def grid(c):
        return _grid_map(io.customized_copy(data=flex.complex_double(np.ascontiguousarray(c)), sigmas=None, observation_type=None), cs, n_real)

    shell = equal_count_shells(s2, 20)
    sig2 = np.array([np.mean(np.abs(stein[shell == s_]) ** 2) / 2 for s_ in range(20)])
    B = float(np.median([r[2] for r in lig_rows]))         # ligand-site template at the site's B
    a = np.exp(-(B + 8.0) * s2 / 4)
    gm = grid(a / sig2[shell] * stein)
    xs = xray.structure(crystal_symmetry=cs)
    for (el, fr, b) in lig_rows:
        xs.add_scatterer(xray.scatterer(label=el, site=tuple(fr), u=b / (8 * np.pi**2), occupancy=1.0, scattering_type=el))
    tmpl = grid(np.asarray(io.structure_factors_from_scatterers(xs, algorithm="fft").f_calc().data(), np.complex128))
    mask = distance_to_sites(lig_xyz, cs, n_real) < 2.0
    out = {"crystal": tag, "sigma_a": round(float(np.mean(m.sigma_a_per_refl)), 3)}
    for k, mp in (("fw", grid(fwd)), ("stein", grid(stein)), ("gm", gm)):
        z = mp / mp.std()
        out[f"{k}_z"] = round(float(_interp(z, cs, lig_xyz).mean()), 3)
        out[f"{k}_cc"] = round(float(np.corrcoef(mp[mask], tmpl[mask])[0, 1]), 3)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("hit", nargs="?", default="UCSF-P1913")
    p.add_argument("--max-controls", type=int, default=34)
    args = p.parse_args(argv)
    hd = HITS / args.hit
    own = hd / f"{args.hit}_dimple_refined.pdb"
    cs_hit = iotbx.pdb.input(file_name=str(own)).crystal_symmetry()
    ens = next(iter(sorted(hd.glob("*phenix_refined.pdb"))))
    eh = iotbx.pdb.input(file_name=str(ens)).construct_hierarchy()
    lig = [a for a in eh.atoms() if a.parent().resname.strip().startswith("L") and a.parent().altloc.strip()
           and a.element.strip() not in ("H", "D") and a.parent().resname.strip() not in ("LYS", "LEU")]
    lig_frac = np.asarray(cs_hit.unit_cell().fractionalize(eh.atoms().select(
        __import__("cctbx").array_family.flex.size_t([a.i_seq for a in lig])).extract_xyz()))
    rows = [(a.element.strip().capitalize(), tuple(f), a.b) for a, f in zip(lig, lig_frac)]
    results = []
    hit_mtz = hd / f"{args.hit}_original.mtz"
    results.append({"role": "hit", **site_readout(hit_mtz, cs_hit, lig_frac, rows, args.hit)})
    print(json.dumps(results[-1]), flush=True)
    for cd in sorted(DMSO.glob("UCSF-P*"))[: args.max_controls]:
        mtz = cd / f"{cd.name}_original.mtz"
        pdb = cd / f"{cd.name}_dimple_refined.pdb"
        if not (mtz.exists() and pdb.exists()):
            continue
        cs = iotbx.pdb.input(file_name=str(pdb)).crystal_symmetry()
        try:
            results.append({"role": "control", **site_readout(mtz, cs, lig_frac, rows, cd.name)})
        except Exception as e:  # keep going; report the failure
            results.append({"role": "control", "crystal": cd.name, "error": f"{type(e).__name__}: {e}"})
        print(json.dumps(results[-1]), flush=True)
    ctrl = [r for r in results if r["role"] == "control" and "error" not in r]
    hit = results[0]
    summ = {}
    for k in ("fw_z", "fw_cc", "stein_z", "stein_cc", "gm_z", "gm_cc"):
        v = np.array([r[k] for r in ctrl])
        summ[k] = {"hit": hit[k], "controls_mean": round(float(v.mean()), 3), "controls_sd": round(float(v.std(ddof=1)), 3),
                   "controls_max": round(float(v.max()), 3), "n_controls_ge_hit": int(np.sum(v >= hit[k])), "n_controls": int(v.size),
                   "z_vs_controls": round(float((hit[k] - v.mean()) / v.std(ddof=1)), 2)}
    (OUT / f"{args.hit}_site_null.json").write_text(json.dumps({"summary": summ, "rows": results}, indent=1) + "\n")
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
