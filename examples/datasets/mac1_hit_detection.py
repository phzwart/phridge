"""Partial-occupancy detection for the Mac1 ligand hits against the 34-crystal ground-state series.

Each hit is processed like a ground-state crystal (stage 1 against the ground-state model with a fixed
mask, common Wilson normalisation), then treated as a free crystal of the full K-term series: its own
D, beta and series coefficients at q = 0, then the profile likelihood in q at its own site with its
own refined pose (pose-known test) and with no ligand (displacement-only test). The null at every
hit site is the same pair of statistics for the 34 ground-state crystals, each held out of its fold.

    python -m examples.datasets.mac1_hit_detection --K 3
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

from examples.datasets.mac1_ground_state import DMSO_DIR, OUT, REF, stage1
from examples.datasets.mac1_series_likelihood import _data
from examples.datasets.mac1_site_detection import fold_fit
from examples.datasets.site_tools import SiteTools, ligand_atoms

HITS = Path(__file__).resolve().parent / "data" / "mac1_hits"
SD = OUT / "series" / "site_detection"
HOUT = OUT / "series" / "hit_detection"
Q_GRID = np.array([0, .01, .02, .04, .07, .1, .13, .16, .2, .25, .3, .4, .6, 1.0])


def hit_column(M, hid):
    """The hit's normalised intensities on the series' reflection rows (common Sigma, own stage-1 scale)."""
    z = np.load(OUT / "stage1_hits" / f"{hid}.npz")
    rows = {tuple(h): i for i, h in enumerate(M["hkl"])}
    nr = len(M["hkl"])
    Zo, sZ, obs = np.zeros(nr), np.ones(nr), np.zeros(nr, bool)
    den = M["eps"] * M["Sig"]
    for j, h in enumerate(map(tuple, z["hkl"])):
        i = rows.get(h)
        if i is None:
            continue
        Zo[i] = z["I"][j] / z["G"][j] ** 2 / den[i]
        sZ[i] = z["sI"][j] / z["G"][j] ** 2 / den[i]
        obs[i] = True
    return Zo, sZ, obs, {"k": float(z["k"]), "k_sol": float(z["k_sol"]), "b_sol": float(z["b_sol"]),
                         "sigma_a_last": float(z["sigma_a_shell"][-1])}


def main(argv: list[str] | None = None) -> int:
    from phridge.contrib.intensity_ll.low_rank_series import free_crystal_loglik
    from phridge.contrib.intensity_ll.site_detection import crystal_prior, likelihood_ratio, site_profile

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--n-gh", type=int, default=5)
    p.add_argument("--controls", action="store_true",
                   help="hit crystals at the equivalent pocket of the other chain and with swapped poses")
    a = p.parse_args(argv)
    HOUT.mkdir(parents=True, exist_ok=True)
    ids = json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    hits = sorted(d.name for d in HITS.iterdir() if d.is_dir() and d.name.startswith("UCSF-P"))
    stage1(hits, 2.5, 10, src=HITS, dest_dir=OUT / "stage1_hits")

    M, g = _data(ids)
    nr, nc = M["obs"].shape
    shell, cen = M["shell"], M["cen"]
    root = np.sqrt(M["eps"] * M["Sig"])
    phase = M["phase"]
    ref_h = iotbx.pdb.input(file_name=str(REF)).construct_hierarchy()
    prot = ref_h.select(ref_h.atom_selection_cache().selection("not water and not element H"))
    tools = SiteTools(M["hkl"], g["cell"], float(M["dref"].min()), np.array(prot.atoms().extract_xyz()))

    def psi(fit, Zo, sZ, obs):
        r = free_crystal_loglik(fit, Zo, sZ, obs, cen, shell, obs, obs, use_series=True)
        return np.array(r["D"]), np.array(r["beta"]), np.array(r["a"])

    def tests(fit, Zo, sZ, obs, D, b, av, xh, chi, Lam):
        Psi = tools.synth(xh * root * phase)
        Phi = tools.back(chi * Psi)
        out = {}
        for lab, dl in (("known", (Lam - Phi) * np.conj(phase) / root), ("displacement", -Phi * np.conj(phase) / root)):
            prof = site_profile(fit, Zo, sZ, obs, cen, shell, D, b, av, dl, Q_GRID, n_gh=a.n_gh)
            lr, qh = likelihood_ratio(prof, Q_GRID)
            out[lab] = {"LR": round(lr, 3), "q_hat": qh, "profile": np.round(prof - prof[0], 3).tolist()}
        return out

    # sites
    sites = {}
    for hid in hits:
        model = sorted((HITS / hid).glob("*phenix_refined.pdb"))[0]
        lig = ligand_atoms(model)
        sites[hid] = {"lig": lig, "occ": float(np.median([at["occ"] for at in lig])),
                      "resname": lig[0]["resname"], "chain": lig[0]["chain"],
                      "chi": tools.site_mask(np.array([at["xyz"] for at in lig])), "Lam": tools.ligand_sf(lig)}
    print(f"{len(hits)} hit sites prepared", flush=True)

    res_path = HOUT / f"results_K{a.K}.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else {"hits": {}, "null": {}}
    t0 = time.time()
    if a.controls:
        cpath = HOUT / f"controls_K{a.K}.json"
        cres = json.loads(cpath.read_text()) if cpath.exists() else {}
        controls(a, M, g, hits, sites, tools, ref_h, psi, tests, cres, cpath, res)
        return 0

    # hits against the full series
    full = fold_fit(M, g, np.arange(nc), a.K, SD / f"full_K{a.K}.npz")
    for hid in hits:
        if hid in res["hits"]:
            continue
        Zo, sZ, obs, st1 = hit_column(M, hid)
        D, b, av = psi(full, Zo, sZ, obs)
        xh, _ = crystal_prior(full, av)
        s = sites[hid]
        out = tests(full, Zo, sZ, obs, D, b, av, xh, s["chi"], s["Lam"])
        res["hits"][hid] = {"deposited_occupancy": s["occ"], "ligand": s["resname"], "chain": s["chain"],
                            "n_reflections": int(obs.sum()), "a": np.round(av, 4).tolist(),
                            "D_mean": round(float(np.mean(D)), 4), "beta_median": float(np.median(b)), "stage1": st1,
                            **out}
        res_path.write_text(json.dumps(res, indent=1))
        print(f"[{time.time() - t0:.0f}s] {hid} occ {s['occ']:.2f}: known LR {out['known']['LR']:.1f} "
              f"q {out['known']['q_hat']:.2f} | disp LR {out['displacement']['LR']:.1f} "
              f"q {out['displacement']['q_hat']:.2f}", flush=True)

    # null: every hit site in every held-out ground-state crystal
    perm = np.random.default_rng(7).permutation(nc)
    folds = np.array_split(perm, 6)
    for fi, held in enumerate(folds):
        fit = fold_fit(M, g, np.setdiff1d(np.arange(nc), held), a.K, SD / f"fold{fi}_K{a.K}.npz")
        for n in held:
            cid = ids[n]
            done = res["null"].get(cid, {})
            if all(h in done for h in hits):
                continue
            Zo, sZ, obs = M["Zo"][:, n], M["sZ"][:, n], M["obs"][:, n]
            D, b, av = psi(fit, Zo, sZ, obs)
            xh, _ = crystal_prior(fit, av)
            for hid in hits:
                if hid in done:
                    continue
                o = tests(fit, Zo, sZ, obs, D, b, av, xh, sites[hid]["chi"], sites[hid]["Lam"])
                done[hid] = {k: {"LR": v["LR"], "q_hat": v["q_hat"]} for k, v in o.items()}
            res["null"][cid] = done
            res_path.write_text(json.dumps(res, indent=1))
            print(f"[{time.time() - t0:.0f}s] null {cid} done", flush=True)

    summarise(res, hits)
    return 0


def ncs_operator(ref_h, src_chain, dst_chain):
    """Least-squares rotation and translation taking the CA atoms of ``src_chain`` onto ``dst_chain``."""
    ca = {}
    for ch in ref_h.only_model().chains():
        for rg in ch.residue_groups():
            for at in rg.atoms():
                if at.name.strip() == "CA":
                    ca.setdefault(ch.id, {})[rg.resseq_as_int()] = np.array(at.xyz)
                    break
    common = sorted(set(ca[src_chain]) & set(ca[dst_chain]))
    X = np.array([ca[src_chain][r] for r in common])
    Y = np.array([ca[dst_chain][r] for r in common])
    xc, yc = X.mean(0), Y.mean(0)
    U, _, Vt = np.linalg.svd((X - xc).T @ (Y - yc))
    dd = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, dd]) @ U.T
    rms = float(np.sqrt(np.mean(np.sum(((X - xc) @ R.T + yc - Y) ** 2, 1))))
    return R, xc, yc, rms, len(common)


def controls(a, M, g, hits, sites, tools, ref_h, psi, tests, ctl, ctl_path, res):
    """(1) each hit's own pose moved into the equivalent pocket of the other chain; (2) pose swap at the own site."""
    from phridge.contrib.intensity_ll.site_detection import crystal_prior

    nc = M["obs"].shape[1]
    full = fold_fit(M, g, np.arange(nc), a.K, SD / f"full_K{a.K}.npz")
    ops = {("A", "B"): ncs_operator(ref_h, "A", "B"), ("B", "A"): ncs_operator(ref_h, "B", "A")}
    print(f"NCS A->B: rms {ops[('A', 'B')][3]:.2f} A over {ops[('A', 'B')][4]} CA", flush=True)
    t0 = time.time()
    for hid in hits:
        if hid in ctl:
            continue
        Zo, sZ, obs, _ = hit_column(M, hid)
        D, b, av = psi(full, Zo, sZ, obs)
        xh, _ = crystal_prior(full, av)
        s = sites[hid]
        src = s["chain"]
        dst = "B" if src == "A" else "A"
        R, xc, yc, _, _ = ops[(src, dst)]
        moved = [dict(at, xyz=tuple((np.array(at["xyz"]) - xc) @ R.T + yc)) for at in s["lig"]]
        chi_m = tools.site_mask(np.array([at["xyz"] for at in moved]))
        o = tests(full, Zo, sZ, obs, D, b, av, xh, chi_m, tools.ligand_sf(moved))
        entry = {"other_chain": {k: {"LR": v["LR"], "q_hat": v["q_hat"]} for k, v in o.items()}, "pose_swap": {}}
        for other in hits:
            if other == hid or sites[other]["chain"] != src:
                continue
            o2 = tests(full, Zo, sZ, obs, D, b, av, xh, s["chi"], sites[other]["Lam"])
            entry["pose_swap"][other] = {"LR": o2["known"]["LR"], "q_hat": o2["known"]["q_hat"]}
        ctl[hid] = entry
        ctl_path.write_text(json.dumps(ctl, indent=1))
        sw = [v["LR"] for v in entry["pose_swap"].values()]
        print(f"[{time.time() - t0:.0f}s] {hid}: other chain known {entry['other_chain']['known']['LR']:.1f} "
              f"disp {entry['other_chain']['displacement']['LR']:.1f} | own pose {res['hits'][hid]['known']['LR']:.1f} "
              f"swapped poses median {np.median(sw) if sw else float('nan'):.1f} max {max(sw) if sw else float('nan'):.1f}",
              flush=True)


def summarise(res, hits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for hid in hits:
        h = res["hits"][hid]
        row = {"hit": hid.replace("UCSF-", ""), "deposited_occupancy": h["deposited_occupancy"], "chain": h["chain"]}
        for lab in ("known", "displacement"):
            null = np.array([res["null"][c][hid][lab]["LR"] for c in res["null"]])
            lr = h[lab]["LR"]
            row[lab] = {"LR": lr, "q_hat": h[lab]["q_hat"], "null_max": round(float(null.max()), 2),
                        "null_q95": round(float(np.quantile(null, 0.95)), 2),
                        "p_empirical": round(float((1 + np.sum(null >= lr)) / (1 + len(null))), 4)}
        rows.append(row)
    (HOUT / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    for r in rows:
        print(r)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    order = np.argsort([r["deposited_occupancy"] for r in rows])
    for ax, lab in zip(axes, ("known", "displacement")):
        for j, i in enumerate(order):
            hid = hits[i]
            null = np.array([res["null"][c][hid][lab]["LR"] for c in res["null"]])
            ax.scatter(np.full(len(null), j) + np.random.default_rng(j).uniform(-0.15, 0.15, len(null)),
                       np.maximum(null, 1e-2), s=8, color="0.6")
            lr = rows[i][lab]["LR"]
            ax.scatter([j], [max(lr, 1e-2)], s=70, color="tab:red", zorder=3, edgecolor="k")
            ax.annotate(f"q̂ {rows[i][lab]['q_hat']:.2f}", (j, max(lr, 1e-2)), xytext=(4, 4),
                        textcoords="offset points", fontsize=7)
        ax.set_yscale("log")
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([f"{rows[i]['hit']}\nocc {rows[i]['deposited_occupancy']:.2f}" for i in order], fontsize=7)
        ax.set_ylabel("likelihood ratio 2ΔlogL")
        ax.set_title(f"{'Pose known (own refined pose)' if lab == 'known' else 'Displacement only (no ligand)'}: "
                     "red = hit, grey = 34 held-out ground-state crystals at the same site", fontsize=9)
    fig.suptitle("Mac1 hits against the ground-state series (K = 3): only the occupied fraction of the site's "
                 "ground state is removed", fontsize=11)
    fig.tight_layout()
    fig.savefig(HOUT / "hit_detection.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
