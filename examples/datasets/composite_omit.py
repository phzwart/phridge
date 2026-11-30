"""Composite omit maps: French–Wilson 2mFo-DFc against Stein D Fc + c/R, without model bias.

Solvent (waters, ions, PEG) is omitted throughout. The protein is split into K spatially
contiguous groups (k-means on atom positions, about 1/K of the atoms each). For each group
the model without it gives F_calc (structure-factor engine); scale, k_sol, B_sol and the
bulk-solvent mask of the full protein model are kept, so the omitted region is not filled
with bulk solvent; sigma_A is refitted against the intensities for the less complete model.
Every voxel within ``r_own`` of the protein takes its value from the map in which its
nearest protein atom was omitted; voxels farther out (solvent, omitted everywhere) take the
mean of all K maps.

Families: ``fw`` (French–Wilson as deposited), ``fw_clip`` (sigma outliers above 10x the
shell median removed first), ``stein``. Each composite is compared, per resolution window,
with Fcalc of the complete deposited model: the cell correlation, the correlation over the
protein region, and the median local correlation per residue (1.5 A spheres around its
atoms), split by residue B.

    python -m examples.datasets.composite_omit 9rrl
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
from types import SimpleNamespace

import numpy as np

from examples.datasets.deposited_intensities import fetch
from examples.datasets.maxent_screen import _grid_map
from examples.datasets.stein_ligand_benchmark import NOT_H, _sel, french_wilson_maps
from examples.datasets.weak_data_screen import _cc, _local


def _owner(prot_xyz: np.ndarray, group: np.ndarray, cs, n_real, r_own: float):
    from scipy.spatial import cKDTree

    from phridge.contrib.intensity_ll.maxent import _expanded_sites, grid_cart

    exp = _expanded_sites(prot_xyz, cs)
    d, idx = cKDTree(exp).query(grid_cart(cs, n_real), k=1, distance_upper_bound=50.0)
    near = idx % len(prot_xyz)
    own = np.where(d <= r_own, group[near], -1)
    return own.reshape(n_real), d.reshape(n_real), near.reshape(n_real)


def paired(row: dict, n_boot: int = 2000, seed: int = 0, ref: str = "fw") -> dict:
    """Per-residue paired comparison of each map family against raw French–Wilson: fraction of
    residues where the family's local correlation is higher, and the median difference, with
    bootstrap 95% intervals over residues."""
    rng = np.random.default_rng(seed)
    o = row[ref]["per_residue"]
    out = {}
    for other in [k for k in row if isinstance(row[k], dict) and "per_residue" in row[k] and k != ref]:
        st = row[other]["per_residue"]
        keys = [k for k in st if st[k] is not None and o.get(k) is not None]
        dlt = np.array([st[k] - o[k] for k in keys])
        idx = rng.integers(0, dlt.size, (n_boot, dlt.size))
        wins = (dlt[idx] > 0).mean(1)
        meds = np.median(dlt[idx], 1)
        out[other] = {"n_residues": int(dlt.size), "win_rate": round(float((dlt > 0).mean()), 3),
                      "win_ci": [round(float(np.quantile(wins, q)), 3) for q in (0.025, 0.975)],
                      "median_diff": round(float(np.median(dlt)), 4),
                      "diff_ci": [round(float(np.quantile(meds, q)), 4) for q in (0.025, 0.975)]}
    return out


def run(pdb_id: str, out_dir: Path, n_groups: int, windows: list[tuple[float, float, str]], clip: float = 10.0,
        r_own: float = 3.0) -> dict:
    from cctbx.array_family import flex
    from scipy.cluster.vq import kmeans2

    from phridge.client.intensity.cli import from_files
    from phridge.contrib.intensity_ll.stein import equal_count_shells

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    pdb_path, mtz_path = fetch(pdb_id)
    pdb_inp = iotbx.pdb.input(file_name=str(pdb_path))
    h = pdb_inp.construct_hierarchy()
    cs = pdb_inp.crystal_symmetry()
    # omit everything that is not protein (waters, ions, ligands, additives) throughout
    stripped = out_dir / f"{pdb_id}_protein.pdb"
    hs = h.select(_sel(h, f"protein and {NOT_H}"))
    hs.write_pdb_file(str(stripped), crystal_symmetry=cs)

    m = from_files(str(stripped), str(mtz_path), target="intensity", device="cpu", use_bulk_solvent=True)
    m.estimate_sigma_a()
    io = m.i_obs
    d = np.asarray(io.d_spacings().data())
    sI = np.asarray(io.sigmas())
    xrs = m.xray_structure
    sites = np.asarray(xrs.sites_cart())
    atoms = list(hs.atoms())
    assert len(atoms) == len(sites)
    rng_seed = np.random.default_rng(0)
    _, group = kmeans2(sites, n_groups, seed=rng_seed, minit="++")
    sh20 = equal_count_shells(1 / d**2, 20)
    med = np.array([np.median(sI[sh20 == k]) for k in range(sh20.max() + 1)])
    keep = sI <= clip * med[sh20]

    def cplx(a):
        return np.asarray(a.data(), np.complex128)

    def fw_pair(sel_mask):
        sel = flex.bool(sel_mask)
        shim = SimpleNamespace(i_obs=io.select(sel), f_model=m.f_model.select(sel),
                               sigma_a_per_refl=np.asarray(m.sigma_a_per_refl)[sel_mask],
                               mean_i_per_refl=np.asarray(m.mean_i_per_refl)[sel_mask])
        f, _, _ = french_wilson_maps(shim)
        full = np.zeros(io.size(), complex)
        full[sel_mask] = cplx(f)
        return full

    f_sol = cplx(m.f_model) - m.k_total * cplx(m.f_calc)        # bulk-solvent part of the full model, fixed
    newton_lams = (0.25, 0.5)
    coeffs = {"fw": [], "fw_clip": [], "stein": [], "tweedie": [], **{f"newton_{lam:g}": [] for lam in newton_lams}}
    tw_parts = []                                       # (model, difference, phi(B) table) per group
    b_grid = np.linspace(2.0, 120.0, 60)
    s2_all = 1 / d**2
    sa_means = []
    for g in range(n_groups):
        sub = xrs.select(flex.bool(group != g))
        fc = cplx(m.sf.f_calc(sub, io, d_min=m.d_min))
        m.f_model = io.customized_copy(data=flex.complex_double(np.ascontiguousarray(m.k_total * fc + f_sol)))
        m.estimate_sigma_a()
        sa_means.append(float(np.mean(m.sigma_a_per_refl)))
        res = m.compute_all_map_coefficients(gauss_markov=False)
        coeffs["stein"].append(cplx(res["stein_full"]))
        # D F_model (res["model"] is the 2mFo-DFc analogue, not D F_model)
        mdl = cplx(res["stein_full"]) - cplx(res["stein_difference"])
        dif = cplx(res["difference"])
        coeffs["tweedie"].append(mdl + dif)
        # damped Newton along the model phase: c = k sA g / ((1 - lam) H_obs + lam P), with P the
        # prior precision of |F_c| (lam = 1 gives Tweedie exactly; Stein uses the shell mean of H)
        fm_ = cplx(m.f_model)
        ph_ = fm_ / np.maximum(np.abs(fm_), 1e-300)
        g_ = np.real(cplx(res["gradient"]) * np.conj(ph_))
        H_ = np.maximum(np.asarray(res["curvature"].data(), np.float64), 0.0)
        sa_ = np.asarray(m.sigma_a_per_refl, np.float64)
        eps_ = np.asarray(io.epsilons().data().as_double(), np.float64)
        cen_ = np.asarray(io.centric_flags().data(), bool)
        k_ = np.where(cen_, 1.0, 2.0)
        P_ = np.where(cen_, sa_**2, 4 * sa_**2) / ((1 - sa_**2) * eps_ * np.asarray(m.mean_i_per_refl, np.float64))
        for lam in newton_lams:
            coeffs[f"newton_{lam:g}"].append(mdl + k_ * sa_ * g_ / ((1 - lam) * H_ + lam * P_) * ph_)
        # phi(B): fraction of a feature's peak height surviving in the Tweedie difference map,
        # for a feature with the spectrum of an atom at B (form-factor width ~8 A^2 added)
        R_h = np.asarray(res["stein_response"].data(), np.float64)
        phi = np.array([np.sum(R_h * np.exp(-(B + 8.0) * s2_all / 4)) / np.sum(np.exp(-(B + 8.0) * s2_all / 4))
                        for B in b_grid])
        tw_parts.append((mdl, dif, phi))
        coeffs["fw"].append(fw_pair(np.ones(io.size(), bool)))
        coeffs["fw_clip"].append(fw_pair(keep))
        print(f"  omit group {g + 1}/{n_groups}: {int((group == g).sum())} atoms, mean sigma_A {sa_means[-1]:.3f}, "
              f"{time.time() - t0:.0f}s", flush=True)

    g_ = maptbx.crystal_gridding(cs.unit_cell(), d_min=float(d.min()), resolution_factor=min(0.5, max(1 / 3, 0.4 / float(d.min()))),
                                 space_group_info=cs.space_group_info())
    n_real = g_.n_real()
    own, dist, near_atom = _owner(sites, group, cs, n_real, r_own)
    b_field = np.asarray(xrs.extract_u_iso_or_u_equiv()) * 8 * np.pi**2
    b_field = b_field[near_atom]                                # local B: nearest protein atom
    prot_region = own >= 0
    full_xrs = pdb_inp.xray_structure_simple(crystal_symmetry=cs)
    fc_true = io.structure_factors_from_scatterers(full_xrs, algorithm="fft").f_calc()

    # residues: atoms per residue and mean B, for local shape statistics
    res_atoms: dict[tuple, list[int]] = {}
    for i, a in enumerate(atoms):
        rg = a.parent().parent()
        res_atoms.setdefault((a.chain().id, rg.resseq_as_int(), rg.icode), []).append(i)
    res_b = {k: float(np.mean([atoms[i].b for i in v])) for k, v in res_atoms.items()}
    b_med = float(np.median(list(res_b.values())))

    def arr(c, lo, hi):
        sel = (d >= lo) & (d <= hi)
        return io.customized_copy(data=flex.complex_double(np.ascontiguousarray(np.where(sel, c, 0))), sigmas=None,
                                  observation_type=None)

    rows = []
    for lo, hi, label in windows:
        sel_t = flex.bool((d >= lo) & (d <= hi))
        truth = _grid_map(fc_true.select(sel_t), cs, n_real)
        row = {"window": label, "n_refl": int(((d >= lo) & (d <= hi)).sum())}
        for name in list(coeffs) + ["tweedie_phi"]:
            # built incrementally: mean of all omit maps outside the protein, owner's map inside
            acc = np.zeros(tuple(n_real), np.float64)
            comp = np.zeros(tuple(n_real), np.float64)
            for gi in range(n_groups):
                if name == "tweedie_phi":
                    # Tweedie difference scaled in real space by 1/phi(B(x)), B from the nearest atom
                    mdl, dif, phi = tw_parts[gi]
                    scale_field = 1.0 / np.interp(b_field, b_grid, phi)
                    mg = _grid_map(arr(mdl, lo, hi), cs, n_real) + _grid_map(arr(dif, lo, hi), cs, n_real) * scale_field
                else:
                    mg = _grid_map(arr(coeffs[name][gi], lo, hi), cs, n_real)
                acc += mg
                comp[own == gi] = mg[own == gi]
            comp[own < 0] = acc[own < 0] / n_groups
            loc = _local(comp, cs, sites, 1.5)
            loc_t = _local(truth, cs, sites, 1.5)
            per_res = {}
            for key, idxs in res_atoms.items():
                v = np.concatenate([loc[i][0] for i in idxs])
                t = np.concatenate([loc_t[i][0] for i in idxs])
                per_res[key] = _cc(v, t)
            lo_b = [c for k, c in per_res.items() if res_b[k] <= b_med]
            hi_b = [c for k, c in per_res.items() if res_b[k] > b_med]
            row[name] = {"cc_cell": round(_cc(comp.ravel(), truth.ravel()), 4),
                         "cc_protein": round(_cc(comp[prot_region], truth[prot_region]), 4),
                         "res_cc_median": round(float(np.nanmedian(list(per_res.values()))), 3),
                         "res_cc_low_b": round(float(np.nanmedian(lo_b)), 3),
                         "res_cc_high_b": round(float(np.nanmedian(hi_b)), 3),
                         "res_cc_q10": round(float(np.nanquantile(list(per_res.values()), 0.1)), 3),
                         "per_residue": {"/".join(str(x) for x in k): (round(v, 4) if np.isfinite(v) else None)
                                         for k, v in per_res.items()}}
        rows.append(row)
        print(f"{pdb_id} {label:<16} " + "  ".join(
            f"{k}: cell {row[k]['cc_cell']:.3f} prot {row[k]['cc_protein']:.3f} res {row[k]['res_cc_median']:.3f} "
            f"(lowB {row[k]['res_cc_low_b']:.3f} highB {row[k]['res_cc_high_b']:.3f} q10 {row[k]['res_cc_q10']:.3f})"
            for k in list(coeffs) + ["tweedie_phi"]), flush=True)
        row["paired"] = paired(row)
        print("    paired vs raw FW: " + "; ".join(f"{k}: win {v['win_rate']:.2f} [{v['win_ci'][0]:.2f}, {v['win_ci'][1]:.2f}], "
                                                f"median dCC {v['median_diff']:+.4f} [{v['diff_ci'][0]:+.4f}, {v['diff_ci'][1]:+.4f}]"
                                                for k, v in row["paired"].items()), flush=True)
    phis = np.array([p_[2] for p_ in tw_parts])
    out = {"phi_at_B": {f"{b:.0f}": round(float(phis[:, i].mean()), 3) for i, b in enumerate(b_grid) if i % 10 == 0},
           "pdb_id": pdb_id, "n_groups": n_groups, "r_own": r_own, "n_sigma_clipped": int((~keep).sum()),
           "sigma_a_mean_per_omit": np.round(sa_means, 4).tolist(), "residue_b_median": round(b_med, 2),
           "windows": rows, "seconds": round(time.time() - t0, 1)}
    (out_dir / f"{pdb_id}_composite_omit.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Composite omit maps: French–Wilson vs Stein")
    p.add_argument("ids", nargs="*", default=["9rrl"])
    p.add_argument("--groups", type=int, default=20)
    p.add_argument("--windows", choices=["all", "series"], default="series",
                   help="all: full data only; series: the 9rrl cutoff series")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "data" / "composite_omit"))
    args = p.parse_args(argv)
    windows = [(0.0, 999.0, "all")] if args.windows == "all" else \
        [(2.27, 999.0, "d >= 2.27"), (1.85, 999.0, "d >= 1.85"), (0.0, 999.0, "all"), (0.0, 2.27, "band <= 2.27")]
    for pid in args.ids:
        try:
            run(pid.lower(), Path(args.out) / f"g{args.groups}", args.groups, windows)
        except Exception as e:  # keep the series going; report the failure
            print(f"{pid}: failed: {type(e).__name__}: {e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
