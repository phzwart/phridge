"""Steps 3-4 of docs/ensemble_series_workflow.md on Mac1 (2.5 A, arm A0, K = 3 random effects).

Basis ensemble: the six crystal-fold refits, common-mean spread -> wobble modes W (delete-d jackknife scale),
appended as unit-prior random effects (correlated likelihood across reflections).

Tests, for the 12 hits (against the full fit) and the 34 ground-state crystals (each against the fit of the
fold that left it out):
  coefficient   d^2 = a^T (Psi + V_a)^-1 a on the K series coefficients
  whole crystal split-half predictive log likelihood per observation
  site          pose-known site column at the hit's own site, q fitted jointly with the crystal's
                coefficients and wobble: LR = 2 (max_{q,a,b} - max_{a,b} at q = 0)

    python -m examples.datasets.mac1_ensemble_tests
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import maptbx, miller  # noqa: F401
import iotbx.pdb  # noqa: F401

import argparse
import json
import sys
import time

import numpy as np

from examples.datasets.mac1_ground_state import DMSO_DIR, OUT, REF
from examples.datasets.mac1_hit_detection import HITS, hit_column
from examples.datasets.mac1_re_series import ROUT, _load
from examples.datasets.mac1_series_likelihood import _data
from examples.datasets.site_tools import SiteTools, ligand_atoms

EOUT = OUT / "series" / "ensemble_tests"


def wobble(full, folds, n, energy=0.9):
    """Delete-d jackknife of the common mean over the fold refits -> modes W with b ~ N(0, I)."""
    dz = np.stack([f.z - full.z for f in folds], 1)                    # (nr, B)
    B = dz.shape[1]
    d = n / B
    scale = np.sqrt((n - d) / (d * B))
    U, S, _ = np.linalg.svd(dz - dz.mean(1, keepdims=True), full_matrices=False)
    cum = np.cumsum(S**2) / np.sum(S**2)
    J = int(np.searchsorted(cum, energy) + 1)
    W = U[:, :J] * S[:J] * scale
    return W, {"B": B, "jackknife_scale": round(float(scale), 3), "J": J,
               "energy": np.round(cum[:J], 3).tolist(),
               "wobble_rms_per_reflection": round(float(np.sqrt(np.mean(np.sum(W**2, 1)))), 5),
               "fold_z_rms_dev": np.round(np.sqrt(np.mean(dz**2, 0)), 5).tolist()}


def main(argv: list[str] | None = None) -> int:
    from phridge.contrib.intensity_ll.re_series import augment_with_wobble, crystal_fit_re, free_crystal_re

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--worker", default="", help="second worker: nulls in reverse order, own results file, no hits")
    a_ = p.parse_args(argv)
    EOUT.mkdir(parents=True, exist_ok=True)
    ids = json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    M, g = _data(ids)
    nr, nc = M["obs"].shape
    shell, cen = M["shell"], M["cen"]
    root = np.sqrt(M["eps"] * M["Sig"])
    phase = M["phase"]
    full = _load(ROUT / f"full_K{a_.K}.npz")
    folds = [_load(ROUT / f"fold{i}_K{a_.K}.npz") for i in range(6)]
    W, winfo = wobble(full, folds, nc)
    print("wobble", winfo, flush=True)
    full_aug = augment_with_wobble(full, W)
    folds_aug = [augment_with_wobble(f, W) for f in folds]
    K = a_.K
    perm = np.random.default_rng(7).permutation(nc)
    fold_of = {int(n): i for i, fl in enumerate(np.array_split(perm, 6)) for n in fl}
    half = np.random.default_rng(8).random(nr) < 0.5

    ref_h = iotbx.pdb.input(file_name=str(REF)).construct_hierarchy()
    prot = ref_h.select(ref_h.atom_selection_cache().selection("not water and not element H"))
    tools = SiteTools(M["hkl"], g["cell"], float(M["dref"].min()), np.array(prot.atoms().extract_xyz()))
    hits = sorted(d.name for d in HITS.iterdir() if d.is_dir() and d.name.startswith("UCSF-P"))
    sites = {}
    for hid in hits:
        lig = ligand_atoms(sorted((HITS / hid).glob("*phenix_refined.pdb"))[0])
        sites[hid] = {"chi": tools.site_mask(np.array([at["xyz"] for at in lig])), "Lam": tools.ligand_sf(lig),
                      "occ": float(np.median([at["occ"] for at in lig]))}

    path = EOUT / f"results_K{K}{'_' + a_.worker if a_.worker else ''}.json"
    other = EOUT / f"results_K{K}.json" if a_.worker else EOUT / f"results_K{K}_w2.json"
    res = json.loads(path.read_text()) if path.exists() else {"wobble": winfo, "crystals": {}}
    res["wobble"] = winfo
    t0 = time.time()

    def evaluate(fit, Zo, sZ, obs, site_ids):
        allr = obs.copy()
        f0 = crystal_fit_re(fit, Zo, sZ, obs, cen, shell, allr)
        aK = f0["a"][:K]
        d2 = float(aK @ np.linalg.solve(np.diag(fit.psi[:K]) + f0["Va"][:K, :K], aK))
        halves = [free_crystal_re(fit, Zo, sZ, obs, cen, shell, A_, B_)["eval_mean"] for A_, B_ in
                  ((half, ~half), (~half, half))]
        c = np.concatenate([[1.0], f0["a"]])
        xh = fit.theta() @ c
        Psi = tools.synth(xh * root * phase)
        out = {"d2": round(d2, 3), "a": np.round(f0["a"][:K], 5).tolist(), "wobble_b": np.round(f0["a"][K:], 3).tolist(),
               "split_half": round(float(np.mean(halves)), 5), "sites": {}}
        init = {"D": f0["D"], "beta": f0["beta"], "a": f0["a"]}
        for sid in site_ids:
            s = sites[sid]
            Phi = tools.back(s["chi"] * Psi)
            delta = (s["Lam"] - Phi) * np.conj(phase) / root
            fq = crystal_fit_re(fit, Zo, sZ, obs, cen, shell, allr, delta=delta, init=init)
            out["sites"][sid] = {"LR": round(2 * (fq["objective"] - f0["objective"]), 3), "q": round(fq["q"], 4)}
        return out

    for hid in ([] if a_.worker else hits):
        key = f"hit:{hid}"
        if key in res["crystals"]:
            continue
        Zo, sZ, obs, _ = hit_column(M, hid)
        r = evaluate(full_aug, Zo, sZ, obs, [hid])
        r["deposited_occupancy"] = sites[hid]["occ"]
        res["crystals"][key] = r
        path.write_text(json.dumps(res, indent=1))
        print(f"[{time.time() - t0:.0f}s] {hid}: d2 {r['d2']:.2f}  split-half {r['split_half']:.4f}  "
              f"site LR {r['sites'][hid]['LR']:.1f} q {r['sites'][hid]['q']:.3f} (deposited {sites[hid]['occ']:.2f})",
              flush=True)
    for n in (range(nc - 1, -1, -1) if a_.worker else range(nc)):
        key = f"null:{ids[n]}"
        done_other = json.loads(other.read_text())["crystals"] if other.exists() else {}
        if key in res["crystals"] or key in done_other:
            continue
        fit = folds_aug[fold_of[n]]
        r = evaluate(fit, M["Zo"][:, n], M["sZ"][:, n], M["obs"][:, n], hits)
        res["crystals"][key] = r
        path.write_text(json.dumps(res, indent=1))
        print(f"[{time.time() - t0:.0f}s] null {ids[n]}: d2 {r['d2']:.2f}  split-half {r['split_half']:.4f}  "
              f"max site LR {max(v['LR'] for v in r['sites'].values()):.1f}", flush=True)
    merged = dict(res["crystals"])
    if other.exists():
        merged.update(json.loads(other.read_text())["crystals"])
    if all(f"null:{i}" in merged for i in ids) and all(f"hit:{h}" in merged for h in hits):
        summarise({"wobble": res["wobble"], "crystals": merged}, hits, K)
    return 0


def summarise(res, hits, K):
    cr = res["crystals"]
    nulls = [v for k, v in cr.items() if k.startswith("null:")]
    out = {"wobble": res["wobble"], "n_null": len(nulls), "hits": {}}
    nd2 = np.array([v["d2"] for v in nulls])
    nsh = np.array([v["split_half"] for v in nulls])
    out["null_d2"] = {"median": round(float(np.median(nd2)), 2), "q95": round(float(np.quantile(nd2, 0.95)), 2),
                      "max": round(float(nd2.max()), 2), "chi2_K_q95": {1: 3.84, 2: 5.99, 3: 7.81}.get(K)}
    out["null_split_half"] = {"median": round(float(np.median(nsh)), 4), "min": round(float(nsh.min()), 4)}
    for hid in hits:
        v = cr.get(f"hit:{hid}")
        if v is None:
            continue
        null_site = np.array([w["sites"][hid]["LR"] for w in nulls])
        out["hits"][hid] = {
            "deposited_occupancy": v["deposited_occupancy"],
            "d2": v["d2"], "d2_p": round(float((1 + np.sum(nd2 >= v["d2"])) / (1 + len(nd2))), 3),
            "split_half": v["split_half"],
            "split_half_rank_from_bottom": int(np.sum(nsh < v["split_half"])),
            "site_LR": v["sites"][hid]["LR"], "q": v["sites"][hid]["q"],
            "site_null_max": round(float(null_site.max()), 2), "site_null_q95": round(float(np.quantile(null_site, 0.95)), 2)}
    (EOUT / f"summary_K{K}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
