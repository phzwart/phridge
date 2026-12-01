"""Partial-occupancy ligand detection against the Mac1 ground-state series: null and planted calibration.

Six folds of the 34 ground-state crystals; the plain K-term series (free D, beta) is fitted on the
other crystals and every crystal is tested while held out. Site and bound state come from one posed
ligand (default: the P0610 hit, chain A site). For each held-out crystal:

  null     its own data; likelihood ratio in q for the pose-known and displacement-only offsets.
  planted  intensities shifted by the change in expected value for q in --q (Z' = Z + D^2(|x+q d|^2 - |x|^2)),
           its own (D, beta, a) refitted, then the same two tests.

Outputs in data/mac1_ground_state/series/site_detection: results.json, figure, fold fits (cached).

    python -m examples.datasets.mac1_site_detection --K 3
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import maptbx, miller  # noqa: F401
import iotbx.pdb  # noqa: F401

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from examples.datasets.mac1_ground_state import DMSO_DIR, OUT, REF
from examples.datasets.mac1_series_likelihood import _data

SOUT = OUT / "series" / "site_detection"
HITS = Path(__file__).resolve().parent / "data" / "mac1_hits"
STD = set("ALA GLY SER THR VAL LEU ILE MET PHE TYR TRP PRO HIS LYS ARG ASP GLU ASN GLN CYS".split())


def ligand_atoms(hit: str):
    path = sorted((HITS / hit).glob("*phenix_refined.pdb"))[0]
    h = iotbx.pdb.input(file_name=str(path)).construct_hierarchy()
    lig = [a for a in h.atoms() if a.parent().resname.strip() not in STD | {"HOH", "DMS", "EDO"}
           and a.element.strip() not in ("H", "D")]
    alts = sorted({a.parent().altloc for a in lig})
    lig = [a for a in lig if a.parent().altloc == alts[0]]
    return lig, lig[0].parent().resname.strip(), alts[0]


def fold_fit(M, g, keep, K, cache: Path):
    from phridge.contrib.intensity_ll.low_rank_series import SeriesFit, SeriesOptions, fit_series

    if cache.exists():
        c = np.load(cache)
        return SeriesFit(c["z"], c["T"], c["A"], c["D"], c["beta"], c["lam"], c["z0"], c["vz"], c["cov"], [])
    rho0 = np.minimum(g["rho"], 0.99)
    f = fit_series(M["Zo"][:, keep], M["sZ"][:, keep], M["obs"][:, keep], M["cen"], M["shell"], M["ec"],
                   g["sigma_g"], rho0[:, keep], K, options=SeriesOptions(n_outer=3, n_inner=3, free_scale=True))
    np.savez_compressed(cache, z=f.z, T=f.T, A=f.A, D=f.D, beta=f.beta, lam=f.lam, z0=f.z0, vz=f.vz, cov=f.cov)
    return f


def main(argv: list[str] | None = None) -> int:
    from cctbx import crystal, xray
    from cctbx.array_family import flex
    from scipy.spatial import cKDTree

    from phridge.contrib.intensity_ll.low_rank_series import free_crystal_loglik
    from phridge.contrib.intensity_ll.site_detection import crystal_prior, likelihood_ratio, site_profile

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--hit", default="UCSF-P0610")
    p.add_argument("--q", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    p.add_argument("--planted-per-fold", type=int, default=2)
    p.add_argument("--shift", type=float, default=0.4, help="mismatched planting: ligand shift (A)")
    p.add_argument("--db", type=float, default=15.0, help="mismatched planting: ligand B increase (A^2)")
    p.add_argument("--lig-radius", type=float, default=1.6)
    p.add_argument("--prot-exclude", type=float, default=1.4)
    a = p.parse_args(argv)
    SOUT.mkdir(parents=True, exist_ok=True)
    ids = json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    M, g = _data(ids)
    nr, nc = M["obs"].shape
    shell = M["shell"]
    root = np.sqrt(M["eps"] * M["Sig"])
    phase = M["phase"]

    # ---------------- site: ligand pose, symmetry-expanded mask on the map grid ----------------
    lig, lig_name, alt = ligand_atoms(a.hit)
    ref_h = iotbx.pdb.input(file_name=str(REF)).construct_hierarchy()
    cs = crystal.symmetry(unit_cell=tuple(g["cell"]), space_group_symbol="P 43")
    uc = cs.unit_cell()
    prot = ref_h.select(ref_h.atom_selection_cache().selection("not water and not element H"))
    lig_xyz = np.array([at.xyz for at in lig])
    prot_xyz = np.array(prot.atoms().extract_xyz())
    d_lp = cKDTree(prot_xyz).query(lig_xyz)[0]
    print(f"ligand {lig_name} alt {alt}: {len(lig)} atoms; distance to nearest protein atom "
          f"min {d_lp.min():.2f} median {np.median(d_lp):.2f} A", flush=True)

    ms = miller.set(cs, flex.miller_index([tuple(int(v) for v in h) for h in M["hkl"]]), anomalous_flag=False)
    gridding = maptbx.crystal_gridding(uc, d_min=float(M["dref"].min()), resolution_factor=1 / 3,
                                       space_group_info=cs.space_group_info())
    n_grid = gridding.n_real()
    ops = cs.space_group().all_ops()

    def expand(xyz):
        fr = np.array(uc.fractionalize(flex.vec3_double(xyz)))
        out = []
        for op in ops:
            r = np.array(op.r().as_double()).reshape(3, 3)
            t = np.array(op.t().as_double())
            out.append(((fr @ r.T) + t) % 1.0)
        return np.concatenate(out)

    cellv = np.array([uc.parameters()[0], uc.parameters()[1], uc.parameters()[2]])
    assert np.allclose(uc.parameters()[3:], 90.0)
    gi = np.indices(n_grid).reshape(3, -1).T / np.array(n_grid)
    gcart = gi * cellv
    d_lig = cKDTree(expand(lig_xyz) * cellv, boxsize=cellv).query(gcart, distance_upper_bound=4.0)[0]
    d_pro = cKDTree(expand(prot_xyz) * cellv, boxsize=cellv).query(gcart, distance_upper_bound=4.0)[0]

    def smooth_le(d, r0, r1):          # 1 for d <= r0, cosine to 0 at r1
        return np.where(d <= r0, 1.0, np.where(d >= r1, 0.0, 0.5 * (1 + np.cos(np.pi * (d - r0) / (r1 - r0)))))

    chi = smooth_le(d_lig, a.lig_radius, a.lig_radius + 0.6) * (1 - smooth_le(d_pro, a.prot_exclude - 0.2,
                                                                                 a.prot_exclude + 0.2))
    chi = chi.reshape(n_grid)
    print(f"site mask: {np.sum(chi > 0.5)} grid points above 0.5 ({np.sum(chi > 0.5) / chi.size * 100:.3f} % of cell)",
          flush=True)

    def synth(coef):
        mp = ms.array(data=flex.complex_double(np.ascontiguousarray(coef))).fft_map(crystal_gridding=gridding)
        mp.apply_volume_scaling()
        return mp.real_map_unpadded().as_numpy_array()

    def back(rmap):
        fm = flex.double(np.ascontiguousarray(rmap).ravel())
        fm.reshape(flex.grid(n_grid))
        # use_sg sums over the symmetry operators: divide by the group order to invert the synthesis
        return ms.structure_factors_from_map(map=fm, use_scale=True, anomalous_flag=False,
                                             use_sg=True).data().as_numpy_array() / cs.space_group().order_z()

    # check the synthesis / back-transform pair on a random coefficient set
    test = (np.random.default_rng(0).standard_normal(nr) + 1j * np.random.default_rng(1).standard_normal(nr)) * root
    test[M["cen"]] = 0.0                         # centric phases are restricted; check on acentric reflections
    rt = back(synth(test))
    print(f"synthesis/back-transform check (acentric): rel. error "
          f"{np.linalg.norm(rt - test) / np.linalg.norm(test):.2e}", flush=True)

    # ligand structure factors (occupancy 1, model B), absolute scale
    xs = xray.structure(crystal_symmetry=cs)
    for at in lig:
        xs.add_scatterer(xray.scatterer(label=at.name.strip(), site=uc.fractionalize(at.xyz),
                                        u=at.b / (8 * np.pi**2), occupancy=1.0, scattering_type=at.element.strip()))
    Lam = ms.structure_factors_from_scatterers(xs, algorithm="direct").f_calc().data().as_numpy_array()
    # mismatched bound state for planting: rigid shift along a fixed random direction and higher B
    v = np.random.default_rng(11).standard_normal(3)
    v *= a.shift / np.linalg.norm(v)
    xs_m = xray.structure(crystal_symmetry=cs)
    for at in lig:
        xs_m.add_scatterer(xray.scatterer(label=at.name.strip(), site=uc.fractionalize(tuple(np.array(at.xyz) + v)),
                                          u=(at.b + a.db) / (8 * np.pi**2), occupancy=1.0,
                                          scattering_type=at.element.strip()))
    Lam_m = ms.structure_factors_from_scatterers(xs_m, algorithm="direct").f_calc().data().as_numpy_array()

    # ---------------- folds ----------------
    perm = np.random.default_rng(7).permutation(nc)
    folds = np.array_split(perm, 6)
    q_grid = np.array([0, .005, .01, .02, .03, .05, .07, .1, .13, .16, .2, .25, .3, .35, .4, .5, .6, .8, 1.0])
    res_path = SOUT / f"results_{a.hit}_K{a.K}.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else {}
    t0 = time.time()
    for fi, held in enumerate(folds):
        keep = np.setdiff1d(np.arange(nc), held)
        fit = fold_fit(M, g, keep, a.K, SOUT / f"fold{fi}_K{a.K}.npz")
        for j, n in enumerate(held):
            cid = ids[n]
            do_plant = j < a.planted_per_fold
            if cid in res and (not do_plant or all(f"{q:g}" in res[cid].get("mismatched", {}) for q in a.q)):
                continue
            allr = M["obs"][:, n]
            Zo, sZ = M["Zo"][:, n], M["sZ"][:, n]

            def psi(Zdat):
                r = free_crystal_loglik(fit, Zdat, sZ, allr, M["cen"], shell, allr, allr, use_series=True)
                return np.array(r["D"]), np.array(r["beta"]), np.array(r["a"])

            D, b, av = psi(Zo)
            xh, _ = crystal_prior(fit, av)
            Psi = synth(xh * root * phase)
            Phi = back(chi * Psi)
            d_known = (Lam - Phi) * np.conj(phase) / root
            d_mis = (Lam_m - Phi) * np.conj(phase) / root
            d_disp = -Phi * np.conj(phase) / root

            def tests(Zdat, D_, b_, a_):
                out = {}
                for lab, dl in (("known", d_known), ("displacement", d_disp)):
                    prof = site_profile(fit, Zdat, sZ, allr, M["cen"], shell, D_, b_, a_, dl, q_grid)
                    lr, qh = likelihood_ratio(prof, q_grid)
                    out[lab] = {"LR": round(lr, 3), "q_hat": qh}
                return out

            entry = {"fold": fi, "null": tests(Zo, D, b, av), "planted": {}, "mismatched": {}}
            if do_plant:
                for key, dl in (("planted", d_known), ("mismatched", d_mis)):
                    for q in a.q:
                        Dh = D[shell]
                        Zp = Zo + Dh**2 * (np.abs(xh + q * dl) ** 2 - xh**2)
                        Dp, bp, ap = psi(Zp)
                        entry[key][f"{q:g}"] = tests(Zp, Dp, bp, ap)
            res[cid] = entry
            res_path.write_text(json.dumps(res, indent=1))
            pl = "  ".join(f"q{q:g}: {entry[k_][f'{q:g}']['known']['LR']:.0f}/{entry[k_][f'{q:g}']['known']['q_hat']:.2f}"
                           f"|disp {entry[k_][f'{q:g}']['displacement']['LR']:.0f}/"
                           f"{entry[k_][f'{q:g}']['displacement']['q_hat']:.2f}"
                           for k_ in ("planted", "mismatched") for q in a.q if f"{q:g}" in entry[k_])
            print(f"[{time.time() - t0:.0f}s] fold {fi} {cid}: null known LR {entry['null']['known']['LR']:.2f} "
                  f"disp LR {entry['null']['displacement']['LR']:.2f} | planted {pl}", flush=True)
    summarise(res, a, res_path)
    return 0


def summarise(res, a, res_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cids_all = sorted(res)
    cids = [c for c in cids_all if res[c].get("mismatched")]
    out = {"n_null": len(cids_all), "n_planted": len(cids), "hit": a.hit, "mismatch": {"shift_A": a.shift, "dB": a.db}}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for k, lab in enumerate(("known", "displacement")):
        null = np.array([res[c]["null"][lab]["LR"] for c in cids_all])
        thr = float(np.max(null))
        q95 = float(np.quantile(null, 0.95))
        row = {"null_LR_median": round(float(np.median(null)), 2), "null_LR_q95": round(q95, 2),
               "null_LR_max": round(thr, 2), "null_q_hat_median": float(np.median([res[c]["null"][lab]["q_hat"]
                                                                                  for c in cids_all])),
               "null_n_LR_above_3.84": int(np.sum(null > 3.84))}
        for key in ("planted", "mismatched"):
            for q in a.q:
                lr = np.array([res[c][key][f"{q:g}"][lab]["LR"] for c in cids])
                qh = np.array([res[c][key][f"{q:g}"][lab]["q_hat"] for c in cids])
                row[f"{key}_q{q:g}"] = {"power_vs_null_max": round(float(np.mean(lr > thr)), 3),
                                        "LR_median": round(float(np.median(lr)), 1),
                                        "LR_min": round(float(np.min(lr)), 1),
                                        "q_hat_median": round(float(np.median(qh)), 3),
                                        "q_hat_range": [round(float(qh.min()), 3), round(float(qh.max()), 3)]}
        out[lab] = row
        ax = axes[k]
        pos = [0] + list(a.q)
        data = [null] + [np.array([res[c]["planted"][f"{q:g}"][lab]["LR"] for c in cids]) for q in a.q]
        data_m = [np.array([res[c]["mismatched"][f"{q:g}"][lab]["LR"] for c in cids]) for q in a.q]
        ax.boxplot([np.maximum(dd, 1e-2) for dd in data], positions=np.arange(len(pos)) - 0.15, widths=0.25)
        bm = ax.boxplot([np.maximum(dd, 1e-2) for dd in data_m], positions=np.arange(1, len(pos)) + 0.15, widths=0.25,
                        patch_artist=True)
        for patch in bm["boxes"]:
            patch.set_facecolor("tab:orange")
            patch.set_alpha(0.5)
        ax.axhline(thr, color="tab:red", ls="--", lw=1, label="max over the 34 nulls")
        ax.set_yscale("log")
        ax.set_xticks(range(len(pos)))
        ax.set_xticklabels(["null"] + [f"q = {q:g}" for q in a.q])
        ax.set_ylabel("likelihood ratio 2ΔlogL")
        ax.set_title(f"{'Pose known' if lab == 'known' else 'Displacement only (no ligand)'}: white = exact planting, "
                     f"orange = mismatched (shift {a.shift} Å, B +{a.db:g})", fontsize=9)
        ax.legend(frameon=False, fontsize=8)
    ax = axes[2]
    for lab, col in (("known", "tab:blue"), ("displacement", "tab:green")):
        for key, ls in (("planted", "-"), ("mismatched", "--")):
            vals = [[res[c][key][f"{q:g}"][lab]["q_hat"] for c in cids] for q in a.q]
            med = np.array([np.median(v_) for v_ in vals])
            lo = np.array([np.quantile(v_, 0.25) for v_ in vals])
            hi = np.array([np.quantile(v_, 0.75) for v_ in vals])
            ax.errorbar(np.array(a.q) + (0.004 if key == "mismatched" else 0), med, yerr=[med - lo, hi - med], fmt="o",
                        ls=ls, color=col, capsize=3,
                        label=f"{'pose known' if lab == 'known' else 'displacement only'}, {key}")
    ax.plot([0, 0.35], [0, 0.35], color="0.6", lw=0.8)
    ax.set_xlabel("planted occupancy q")
    ax.set_ylabel("estimated q (median, IQR)")
    ax.set_title("Occupancy recovery", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Mac1 site detection against the ground-state series: null on {len(cids_all)} held-out ground-state "
                 f"crystals, bound state of {a.hit} planted into {len(cids)}", fontsize=11)
    fig.tight_layout()
    fig.savefig(SOUT / f"detection_{a.hit}_K{a.K}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    (SOUT / f"summary_{a.hit}_K{a.K}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
