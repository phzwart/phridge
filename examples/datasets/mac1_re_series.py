"""Mac1 ground state, step 1 of docs/ensemble_series_workflow.md: random-effects coefficients with automatic relevance.

34 DMSO ground-state crystals, 2.5 A, the stage-1 normalisation of ``mac1_ground_state`` (arm A0 of the
nuisance ablation: k, anisotropic B and solvent frozen; D, beta per crystal and shell inside the fit).

  --stage full       fit with K_max terms; relevance spectrum, terms against stage-1 nuisance, subspace vs fixed K=3
  --stage heldout    held-out 10 % of cells, two partitions: random effects (K_max) vs fixed effects (K=3)
  --stage free       six crystal folds (same folds and halves as the fixed-K free-crystal run): own D, beta, a
                     under the prior on half the reflections, scored on the other half

    python -m examples.datasets.mac1_re_series --stage full
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
import iotbx.pdb  # noqa: F401

import argparse
import json
import sys
import time

import numpy as np

from examples.datasets.mac1_ground_state import DMSO_DIR, OUT
from examples.datasets.mac1_series_likelihood import _data

ROUT = OUT / "series" / "re"


def _args(M, g, cols=None):
    cols = np.arange(M["obs"].shape[1]) if cols is None else cols
    return dict(Zo=M["Zo"][:, cols], sZ=M["sZ"][:, cols], obs=M["obs"][:, cols], cen=M["cen"], shell=M["shell"],
                ec=M["ec"], sigma_g=g["sigma_g"], rho0=np.minimum(g["rho"], 0.99)[:, cols])


def _save(fit, path):
    np.savez_compressed(path, z=fit.z, T=fit.T, A=fit.A, V=fit.V, psi=fit.psi, D=fit.D, beta=fit.beta, z0=fit.z0,
                        vz=fit.vz, cov=fit.cov, history=np.array(fit.history))


def _load(path):
    from phridge.contrib.intensity_ll.re_series import REFit

    c = np.load(path)
    return REFit(c["z"], c["T"], c["A"], c["V"], c["psi"], c["D"], c["beta"], c["z0"], c["vz"], c["cov"],
                 list(c["history"]))


def stage_full(ids, M, g, K):
    from phridge.contrib.intensity_ll.re_series import REOptions, fit_re_series

    path = ROUT / f"full_K{K}.npz"
    if not path.exists():
        t0 = time.time()
        fit = fit_re_series(**_args(M, g), K=K, options=REOptions(n_outer=8, n_inner=2), verbose=True)
        print(f"fit {time.time() - t0:.0f}s", flush=True)
        _save(fit, path)
    fit = _load(path)
    ex = fit.explained()
    frac = ex / ex.sum()
    summ = json.loads((OUT / "summary.json").read_text())["stage1"]
    cov = {"k": [summ[d]["k"] for d in ids], "aniso_spread": [summ[d]["B_aniso_spread"] for d in ids],
           "k_sol": [summ[d]["k_sol"] for d in ids], "B_sol": [summ[d]["B_sol"] for d in ids],
           "sigma_a_last": [summ[d]["sigma_a"][-1] for d in ids], "D_mean": fit.D.mean(0).tolist(),
           "beta_mean": fit.beta.mean(0).tolist()}
    r_eff = int(np.sum(frac > 0.01))
    corr = {k: [round(float(np.corrcoef(v, fit.A[:, j])[0, 1]), 2) for j in range(r_eff)] for k, v in cov.items()}
    plain = np.load(OUT / "series" / "series_K3_free.npz")
    Qr, _ = np.linalg.qr(fit.T[:, :max(r_eff, 1)])
    Qp, _ = np.linalg.qr(plain["T"])
    cosines = np.linalg.svd(Qr.T @ Qp, compute_uv=False)
    out = {"K_max": K, "psi": np.round(fit.psi, 6).tolist(), "explained_fraction": np.round(frac, 4).tolist(),
           "effective_rank_gt_1pct": r_eff, "history": np.round(fit.history, 1).tolist(),
           "subspace_cosines_vs_fixed_K3": np.round(cosines, 3).tolist(),
           "coefficient_correlations_with_stage1": corr,
           "coefficient_sd": np.round(np.sqrt(np.mean(fit.A**2, 0)), 4).tolist(),
           "posterior_sd_median": np.round(np.median(np.sqrt(np.diagonal(fit.V, axis1=1, axis2=2)), 0), 4).tolist()}
    (ROUT / f"full_K{K}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def stage_heldout(ids, M, g, K, seeds):
    from phridge.contrib.intensity_ll.low_rank_series import SeriesOptions, fit_series, heldout_loglik
    from phridge.contrib.intensity_ll.re_series import REOptions, fit_re_series, heldout_loglik_re

    path = ROUT / f"heldout_K{K}.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for sd in seeds:
        key = str(sd)
        if key in res and all(k in res[key] for k in ("re", "re3", "fixed3", "fixed0")):
            continue
        rng = np.random.default_rng(sd)
        held = (rng.random(M["obs"].shape) < 0.10) & M["obs"]
        held[(M["obs"] & ~held).sum(1) == 0] = False
        r = res.setdefault(key, {})
        t0 = time.time()

        def save():
            path.write_text(json.dumps(res, indent=1))
        if "re" not in r:
            f = fit_re_series(**_args(M, g), K=K, mask=~held, options=REOptions(n_outer=6, n_inner=2))
            r["re"] = float(heldout_loglik_re(f, M["Zo"], M["sZ"], M["obs"], M["cen"], M["shell"], held).mean())
            r["re_explained"] = np.round(f.explained() / f.explained().sum(), 4).tolist()
            save()
        if "re3" not in r:
            f = fit_re_series(**_args(M, g), K=3, mask=~held, options=REOptions(n_outer=6, n_inner=2))
            r["re3"] = float(heldout_loglik_re(f, M["Zo"], M["sZ"], M["obs"], M["cen"], M["shell"], held).mean())
            save()
        for lab, Kf in (("fixed3", 3), ("fixed0", 0)):
            if lab not in r:
                f = fit_series(**_args(M, g), K=Kf, mask=~held, options=SeriesOptions(n_outer=3, n_inner=3,
                                                                                      free_scale=True))
                r[lab] = float(heldout_loglik(f, M["Zo"], M["sZ"], M["obs"], M["cen"], M["shell"], held).mean())
                save()
        res[key] = r
        path.write_text(json.dumps(res, indent=1))
        print(f"seed {sd} ({time.time() - t0:.0f}s): per held-out cell  K0 {r['fixed0']:.5f}  "
              f"fixed K3 +{r['fixed3'] - r['fixed0']:.4f}  random K3 +{r['re3'] - r['fixed0']:.4f}  "
              f"random K{K} +{r['re'] - r['fixed0']:.4f}", flush=True)


def stage_free(ids, M, g, K):
    from phridge.contrib.intensity_ll.re_series import REOptions, fit_re_series, free_crystal_re

    nc = len(ids)
    perm = np.random.default_rng(7).permutation(nc)
    folds = np.array_split(perm, 6)
    half = np.random.default_rng(8).random(len(M["ec"])) < 0.5
    path = ROUT / f"free_K{K}.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for fi, held in enumerate(folds):
        if all(ids[n] in res for n in held):
            continue
        keep = np.setdiff1d(np.arange(nc), held)
        cache = ROUT / f"fold{fi}_K{K}.npz"
        t0 = time.time()
        if cache.exists():
            fit = _load(cache)
        else:
            fit = fit_re_series(**_args(M, g, keep), K=K, options=REOptions(n_outer=6, n_inner=2))
            _save(fit, cache)
        for n in held:
            r = {}
            for use in (True, False):
                vals = [free_crystal_re(fit, M["Zo"][:, n], M["sZ"][:, n], M["obs"][:, n], M["cen"], M["shell"],
                                        A_, B_, use_series=use) for A_, B_ in ((half, ~half), (~half, half))]
                r["series" if use else "mean_only"] = {"eval_mean": float(np.mean([v["eval_mean"] for v in vals])),
                                                       "a": [v["a"] for v in vals], "a_sd": [v["a_sd"] for v in vals]}
            res[ids[n]] = r
            path.write_text(json.dumps(res, indent=1))
        print(f"fold {fi} ({time.time() - t0:.0f}s) done", flush=True)
    # comparison with the fixed-effect K=3 run on the same folds and halves
    old = json.loads((OUT / "series" / "free_crystal_free.json").read_text())
    rows = []
    for f_ in range(6):
        for c, v in old[f"fold{f_}_K3"].items():
            if c in res:
                rows.append((c, old[f"fold{f_}_K0"][c]["mean_only"]["eval_mean"], v["series"]["eval_mean"],
                             res[c]["series"]["eval_mean"], res[c]["mean_only"]["eval_mean"]))
    k0 = np.array([r[1] for r in rows])
    fx = np.array([r[2] for r in rows])
    re_ = np.array([r[3] for r in rows])
    re0 = np.array([r[4] for r in rows])

    def st(v):
        return {"median": round(float(np.median(v)), 4), "mean": round(float(v.mean()), 4),
                "n_positive": int(np.sum(v > 0)), "n": len(v)}

    out = {"re_series_minus_K0": st(re_ - k0), "fixed3_minus_K0": st(fx - k0), "re_minus_fixed3": st(re_ - fx),
           "re_mean_only_minus_K0": st(re0 - k0)}
    (ROUT / f"free_K{K}_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", choices=("full", "heldout", "free"), required=True)
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="+", default=[2000, 2001])
    a = p.parse_args(argv)
    ROUT.mkdir(parents=True, exist_ok=True)
    ids = json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    M, g = _data(ids)
    {"full": lambda: stage_full(ids, M, g, a.K), "heldout": lambda: stage_heldout(ids, M, g, a.K, a.seeds),
     "free": lambda: stage_free(ids, M, g, a.K)}[a.stage]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
