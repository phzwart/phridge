"""Weak data: Stein versus French–Wilson maps as the weak shells come in.

All solvent (waters, ions, PEG) is omitted from the deposited model; sigma_A, scale and
bulk solvent are fitted once against all intensities; no refinement. The coefficients are
then truncated at a series of resolution limits (the cutoff series: one deposition, same
model, the weak shells added step by step), plus a weak-shells-only band. For each map:

* water detection: fraction of omitted water oxygens above the (1 - FPR) quantile of the
  background, at FPR 1% and 0.1%; background = solvent-shell voxels (2.5-6 A from protein
  atoms) farther than 2.5 A from every deposited atom
* z_median: (median water value - median background) / background sd
* separation: weakest-decile water value minus the background 99.9th percentile, in
  background sd (positive: the weak waters clear the noise peaks)
* ions/PEG: the same rate for the other omitted solvent atoms

Families: ``fw`` (French–Wilson mFo-DFc), ``fw_clip`` (the same after removing reflections
whose sigma exceeds ``--clip`` times the median sigma of their shell, the usual outlier
step before French–Wilson), and ``stein`` (c / R, no outlier step).

Shell statistics (I/sigma, negative fraction, Stein response) come first.

    python -m examples.datasets.weak_data_screen 9rrl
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
from examples.datasets.maxent_screen import _grid_map, _interp
from examples.datasets.stein_ligand_benchmark import NOT_H, _sel, french_wilson_maps

SOLVENT = ["HOH", "NA", "CL", "PEG"]


def _stats_band(v_probe, bg, fpr):
    thr = np.quantile(bg, 1 - fpr)
    return float(np.mean(v_probe > thr))


def run(pdb_id: str, out_dir: Path, cutoffs: list[float], band: float, clip: float = 10.0) -> dict:
    from cctbx.array_family import flex

    from phridge.client.intensity.cli import from_files
    from phridge.contrib.intensity_ll.maxent import distance_to_sites

    out_dir.mkdir(parents=True, exist_ok=True)
    pdb_path, mtz_path = fetch(pdb_id)
    pdb_inp = iotbx.pdb.input(file_name=str(pdb_path))
    h = pdb_inp.construct_hierarchy()
    cs = pdb_inp.crystal_symmetry()
    expr = " or ".join(f"resname {r}" for r in SOLVENT)
    stripped = out_dir / f"{pdb_id}_nosolvent.pdb"
    h.select(_sel(h, f"not ({expr}) and {NOT_H}")).write_pdb_file(str(stripped), crystal_symmetry=cs)
    waters = np.asarray(h.select(_sel(h, f"resname HOH and {NOT_H}")).atoms().extract_xyz())
    other = np.asarray(h.select(_sel(h, f"(resname NA or resname CL or resname PEG) and {NOT_H}")).atoms().extract_xyz())
    prot = np.asarray(h.select(_sel(h, f"protein and {NOT_H}")).atoms().extract_xyz())
    allat = np.asarray(h.select(_sel(h, NOT_H)).atoms().extract_xyz())

    m = from_files(str(stripped), str(mtz_path), target="intensity", device="cpu", use_bulk_solvent=True)
    m.estimate_sigma_a()
    res = m.compute_all_map_coefficients(gauss_markov=False)
    fw_full, fw_diff, n_rej = french_wilson_maps(m)
    io = m.i_obs
    d = np.asarray(io.d_spacings().data())
    I, sI = np.asarray(io.data()), np.asarray(io.sigmas())

    # shell table
    from phridge.contrib.intensity_ll.stein import equal_count_shells

    shells = res["stats"].get("stein_shells", [])
    sh = equal_count_shells(1 / d**2, max(len(shells), 1))
    table = []
    for k in range(sh.max() + 1):
        s = sh == k
        row = {"d_mid": round(float(np.median(d[s])), 3), "i_over_sig": round(float(np.mean(I[s] / sI[s])), 2),
               "neg_frac": round(float(np.mean(I[s] < 0)), 3)}
        if k < len(shells):
            row.update({key: round(v, 3) for key, v in shells[k].items()
                        if key in ("R_sim", "R_score", "R_curv", "sigma_a") and isinstance(v, float)})
        table.append(row)

    g = maptbx.crystal_gridding(cs.unit_cell(), d_min=float(d.min()), resolution_factor=1 / 3,
                                space_group_info=cs.space_group_info())
    n_real = g.n_real()
    dist_prot = distance_to_sites(prot, cs, n_real)
    dist_all = distance_to_sites(allat, cs, n_real)
    bg_mask = (dist_prot > 2.5) & (dist_prot < 6.0) & (dist_all > 2.5)

    def cut(arr, lo, hi):
        sel = flex.bool((d >= lo) & (d <= hi))
        return arr.select(sel)

    # sigma outliers per shell, removed before French–Wilson for the fw_clip family
    sh20 = equal_count_shells(1 / d**2, 20)
    med = np.array([np.median(sI[sh20 == k]) for k in range(sh20.max() + 1)])
    keep = sI <= clip * med[sh20]
    from types import SimpleNamespace

    sel = flex.bool(keep)
    shim = SimpleNamespace(i_obs=io.select(sel), f_model=m.f_model.select(sel),
                           sigma_a_per_refl=np.asarray(m.sigma_a_per_refl)[keep],
                           mean_i_per_refl=np.asarray(m.mean_i_per_refl)[keep])
    _, fwc_diff, _ = french_wilson_maps(shim)
    fwc_full_d = np.zeros(io.size(), complex)
    fwc_full_d[keep] = np.asarray(fwc_diff.data())
    fwc_diff = io.customized_copy(data=flex.complex_double(np.ascontiguousarray(fwc_full_d)), sigmas=None,
                                  observation_type=None)
    n_clip = int((~keep).sum())
    fam = {"fw": fw_diff, "fw_clip": fwc_diff, "stein": res["stein_difference"]}
    windows = [(c, 999.0, f"d >= {c:.2f}") for c in cutoffs] + [(float(d.min()), band, f"band {d.min():.2f}-{band:.2f}")]
    rows = []
    for lo, hi, label in windows:
        row = {"window": label, "n_refl": int(((d >= lo) & (d <= hi)).sum())}
        for name, coeffs in fam.items():
            grid = _grid_map(cut(coeffs, lo, hi), cs, n_real)
            bg = grid[bg_mask]
            mu, sd = float(np.median(bg)), float(bg.std())
            vw = _interp(grid, cs, waters)
            vo = _interp(grid, cs, other) if len(other) else np.zeros(0)
            row[name] = {
                "water_rate_1pct": round(_stats_band(vw, bg, 0.01), 3),
                "water_rate_0.1pct": round(_stats_band(vw, bg, 0.001), 3),
                "z_median": round((float(np.median(vw)) - mu) / sd, 2),
                "separation": round((float(np.quantile(vw, 0.1)) - float(np.quantile(bg, 0.999))) / sd, 2),
                "other_rate_1pct": round(_stats_band(vo, bg, 0.01), 3) if len(vo) else None,
            }
        rows.append(row)
        print(f"{pdb_id} {label:<18} n {row['n_refl']:6d}  " + "  ".join(
            f"{k}: {row[k]['water_rate_1pct']:.2f}/{row[k]['water_rate_0.1pct']:.2f} "
            f"z {row[k]['z_median']:5.2f} sep {row[k]['separation']:5.2f}"
            for k in fam), flush=True)

    out = {"pdb_id": pdb_id, "n_refl": int(io.size()), "n_waters": int(len(waters)), "n_other": int(len(other)),
           "n_fw_rejected": n_rej, "n_sigma_clipped": n_clip, "clip": clip, "neg_frac": round(float(np.mean(I < 0)), 4), "shells": table, "windows": rows}
    (out_dir / f"{pdb_id}_weak_data.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Weak data: Stein vs French–Wilson as weak shells come in")
    p.add_argument("ids", nargs="*", default=["9rrl"])
    p.add_argument("--cutoffs", nargs="*", type=float, default=[2.6, 2.27, 2.0, 1.85, 0.0])
    p.add_argument("--clip", type=float, default=10.0, help="sigma outlier factor for fw_clip")
    p.add_argument("--band", type=float, default=2.27, help="upper d of the weak-shells-only band")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "data" / "weak_data"))
    args = p.parse_args(argv)
    for pid in args.ids:
        r = run(pid.lower(), Path(args.out), args.cutoffs, args.band, args.clip)
        print(f"{pid}: {r['n_sigma_clipped']} reflections with sigma > {args.clip:g} x shell median; "
              f"{r['n_fw_rejected']} rejected by French–Wilson; {100 * r['neg_frac']:.1f}% negative")
        for row in r["shells"]:
            print(f"  shell d {row['d_mid']:.2f}  I/sig {row['i_over_sig']:5.2f}  neg {row['neg_frac']:.3f}  "
                  + "  ".join(f"{k} {v}" for k, v in row.items() if k.startswith(("R_", "sigma"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
