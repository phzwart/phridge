"""Confirm blind-scan peaks with the joint site fit, using a generic blob instead of a ligand model.

For each crystal: the top distinct peaks of the self-normalised score map (r = 1.6 A; symmetry copies and
peaks within 4 A of a stronger one suppressed). At each peak the site column uses flat density rho_bar in a
1.6 A sphere (protein excluded) in place of the ligand:
    delta = (back(rho_bar chi) - back(chi Psi)) e^{-i phi} / root
q is fitted jointly with D, beta, coefficients and wobble; LR on equal footing (q = 0 refits from every site
fit, best baseline, restarts), as in mac1_ensemble_sites. Hits use the full fit; ground-state crystals the fold
fit that left them out.

    python -m examples.datasets.mac1_site_confirm fit --part 0   (and --part 1)
    python -m examples.datasets.mac1_site_confirm summary
"""

from __future__ import annotations

import cctbx  # noqa: F401
from cctbx import maptbx, miller  # noqa: F401
import iotbx.pdb  # noqa: F401

import argparse
import json
import sys
import time

import numpy as np

from examples.datasets.mac1_hit_detection import hit_column
from examples.datasets.mac1_site_scan import SOUT, setup

COUT = SOUT / "confirm"
KEY = "S1.6"


def top_peaks(Zs, region, tools, n_peaks=3, min_sep=4.0):
    from scipy.ndimage import maximum_filter
    from scipy.spatial import cKDTree

    Zr = np.where(region, Zs, -np.inf)
    idx = np.argwhere((Zr == maximum_filter(Zr, size=3, mode="wrap")) & np.isfinite(Zr))
    vals = Zr[tuple(idx.T)]
    order = np.argsort(vals)[::-1]
    flat = np.ravel_multi_index(idx[order].T, tools.n_grid)
    kept = []
    for f, v in zip(flat, vals[order]):
        x = tools.gcart[f]
        if kept:
            sym = tools._expand(np.array([k[0] for k in kept])) * tools.cellv
            if cKDTree(sym, boxsize=tools.cellv).query(x)[0] < min_sep:
                continue
        kept.append((x, float(v)))
        if len(kept) == n_peaks:
            break
    return kept


def fit(a_):
    from scipy.spatial import cKDTree

    from phridge.contrib.intensity_ll.re_series import crystal_fit_re

    ids, M, tools, full, folds, hits, ligs, pxyz = setup(a_.K)
    region = (np.isfinite(tools._dist(pxyz, upper=6.0)) & (tools.d_pro > 1.8)).reshape(tools.n_grid)
    root = np.sqrt(M["eps"] * M["Sig"])
    phase = M["phase"]
    rho_bar = json.loads((SOUT / "rho_bar.json").read_text())["rho_bar"]
    N = np.stack([np.load(SOUT / f"null_{i}.npz")[KEY] for i in ids]).astype(np.float64)
    n = len(ids)
    sN, s2N = N.sum(0), (N**2).sum(0)

    def zself(S, loo=None):
        m = n if loo is None else n - 1
        mu = (sN - (0 if loo is None else loo)) / m
        var = ((s2N - (0 if loo is None else loo**2)) / m - mu**2) * m / (m - 1)
        Z = (S - mu) / np.sqrt(var)
        zr = Z[region]
        med = np.median(zr)
        return (Z - med) / (1.4826 * np.median(np.abs(zr - med)))

    perm = np.random.default_rng(7).permutation(n)
    fold_of = {int(k): i for i, fl in enumerate(np.array_split(perm, 6)) for k in fl}
    jobs = [(f"hit_{h}", None, h) for h in hits] + [(f"null_{ids[k]}", k, None) for k in range(n)]
    COUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for key, k, h in (jobs[a_.part::2][::-1] if a_.reverse else jobs[a_.part::2]):
        path = COUT / f"{key}.json"
        if path.exists():
            continue
        if h is not None:
            Zo, sZ, obs, _ = hit_column(M, h)
            fitm = full
            Zs = zself(np.load(SOUT / f"hit_{h}.npz")[KEY].astype(np.float64))
            lt = cKDTree(tools._expand(np.array([at["xyz"] for at in ligs[h]])) * tools.cellv, boxsize=tools.cellv)
        else:
            Zo, sZ, obs = M["Zo"][:, k], M["sZ"][:, k], M["obs"][:, k]
            fitm = folds[fold_of[k]]
            Zs = zself(N[k], loo=N[k])
            lt = None
        peaks = top_peaks(Zs, region, tools, a_.n_peaks)
        fx = lambda **kw: crystal_fit_re(fitm, Zo, sZ, obs, M["cen"], M["shell"], obs, **kw)  # noqa: E731
        par = lambda f: {"D": f["D"], "beta": f["beta"], "a": f["a"]}  # noqa: E731
        f0 = fx()
        Psi = tools.synth(fitm.theta() @ np.concatenate([[1.0], f0["a"]]) * root * phase)
        fq, deltas, base = [], [], f0
        for x, _ in peaks:
            chi = tools.site_mask(np.array([x]))
            d = (tools.back(rho_bar * chi) - tools.back(chi * Psi)) * np.conj(phase) / root
            deltas.append(d)
            fq.append(fx(delta=d, init=par(f0)))
            f00 = fx(init=par(fq[-1]))
            if f00["objective"] > base["objective"]:
                base = f00
        for i, d in enumerate(deltas):
            if fq[i]["objective"] < base["objective"]:
                alt = fx(delta=d, init=par(base))
                if alt["objective"] > fq[i]["objective"]:
                    fq[i] = alt
        out = {"baseline_gain": round(2 * (base["objective"] - f0["objective"]), 3), "peaks": []}
        for (x, z), f in zip(peaks, fq):
            rec = {"xyz": np.round(x, 2).tolist(), "z": round(z, 2),
                   "LR": round(2 * (f["objective"] - base["objective"]), 2), "q": round(f["q"], 4)}
            if lt is not None:
                rec["d_ligand"] = round(float(lt.query(x)[0]), 2)
            out["peaks"].append(rec)
        path.write_text(json.dumps(out, indent=1))
        print(f"[{time.time() - t0:.0f}s] {key}: " + "  ".join(
            f"z {p['z']:.1f} LR {p['LR']:.1f} q {p['q']:.3f}" + (f" d {p['d_ligand']:.1f}" if "d_ligand" in p else "")
            for p in out["peaks"]), flush=True)


def summary(a_):
    ids, *_ = setup(a_.K)[:1]
    res = {p.stem: json.loads(p.read_text()) for p in COUT.glob("*.json") if p.stem != "summary"}
    nulls = {k: v for k, v in res.items() if k.startswith("null_")}
    null_max = [max(p["LR"] for p in v["peaks"]) for v in nulls.values()]
    out = {"n_null": len(nulls),
           "null_max_LR": {"median": round(float(np.median(null_max)), 2), "q95": round(float(np.quantile(null_max, .95)), 2),
                           "max": round(float(max(null_max)), 2)},
           "hits": {k[4:]: v["peaks"] for k, v in sorted(res.items()) if k.startswith("hit_")}}
    (COUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["null_max_LR"]), sorted(np.round(null_max, 1)))
    for h, pk in out["hits"].items():
        print(h, "  ".join(f"[z {p['z']:.1f} LR {p['LR']:.1f} q {p['q']:.3f} d {p['d_ligand']:.1f}]" for p in pk))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stage", choices=["fit", "summary"])
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--n-peaks", type=int, default=3)
    p.add_argument("--reverse", action="store_true", help="second worker on the same part")
    a_ = p.parse_args(argv)
    (fit if a_.stage == "fit" else summary)(a_)
    return 0


if __name__ == "__main__":
    sys.exit(main())
