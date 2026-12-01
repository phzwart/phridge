"""Mac1 ground-state crystals: common mean + low-rank orthogonal series, exact intensity likelihood.

Uses the stage-1 normalisation of ``mac1_ground_state`` (per-crystal scale, anisotropic B, flat bulk
solvent; common Wilson normalisation) and its sigma_g. The model per cell is
x_nh = z_h + a_n . t_h with the single-crystal Rice likelihood (``low_rank_series``).

Steps:
  1. rank by held-out cells: two folds of 10 % of the cells, fit on the rest, log predictive
     density of the held-out cells, K = 0 .. K_max.
  2. final fit at the chosen K on all cells; Tweedie (posterior) and Stein (unshrunk) map
     coefficients for the mean and every series term; crystal coefficients against the stage-1
     nuisance parameters; the series coefficient against |E_c| (amplitude bias check).

    python -m examples.datasets.mac1_series_likelihood --stage crossfit
    python -m examples.datasets.mac1_series_likelihood --stage final --K 3
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
import iotbx.pdb  # noqa: F401

import argparse
import json
import sys
import time

import numpy as np

from examples.datasets.mac1_ground_state import DMSO_DIR, OUT, build_matrix

SOUT = OUT / "series"


def _data(ids):
    M = build_matrix(ids, 10, 0.8)
    g = np.load(OUT / "ground_state.npz")
    assert np.array_equal(M["hkl"], g["hkl"])
    return M, g


def crossfit(ids, k_max, folds, free):
    from phridge.contrib.intensity_ll.low_rank_series import SeriesOptions, fit_series, heldout_loglik

    M, g = _data(ids)
    args = dict(Zo=M["Zo"], sZ=M["sZ"], obs=M["obs"], cen=M["cen"], shell=M["shell"], ec=M["ec"],
                sigma_g=g["sigma_g"], rho0=np.minimum(g["rho"], 0.99))
    res = {}
    path = SOUT / f"crossfit{'_free' if free else ''}.json"
    if path.exists():
        res = {int(k): v for k, v in json.loads(path.read_text())["heldout"].items()}
    for K in range(k_max + 1):
        if K in res and len(res[K]) >= folds:
            continue
        vals = []
        for f in range(folds):
            rng = np.random.default_rng(1000 + f)
            held = (rng.random(M["obs"].shape) < 0.10) & M["obs"]
            # keep every reflection observed in training
            nkeep = (M["obs"] & ~held).sum(1)
            held[nkeep == 0] = False
            t0 = time.time()
            fit = fit_series(**args, K=K, mask=~held, options=SeriesOptions(n_outer=3, n_inner=3, free_scale=free))
            ll = heldout_loglik(fit, M["Zo"], M["sZ"], M["obs"], M["cen"], M["shell"], held)
            vals.append(float(ll.mean()))
            print(f"K {K} fold {f}: held-out log L per cell {vals[-1]:.5f}  ({time.time() - t0:.0f}s)", flush=True)
        res[K] = vals
        SOUT.mkdir(parents=True, exist_ok=True)
        base = np.mean(res[0]) if 0 in res else 0.0
        path.write_text(json.dumps({"heldout": res, "gain_vs_K0_per_cell": {k: round(np.mean(v) - base, 5)
                                                                          for k, v in res.items()}}, indent=1))
    return res


def final(ids, K, free):
    from phridge.contrib.intensity_ll.low_rank_series import SeriesOptions, fit_series, tweedie_stein

    M, g = _data(ids)
    args = dict(Zo=M["Zo"], sZ=M["sZ"], obs=M["obs"], cen=M["cen"], shell=M["shell"], ec=M["ec"],
                sigma_g=g["sigma_g"], rho0=np.minimum(g["rho"], 0.99))
    t0 = time.time()
    fit = fit_series(**args, K=K, options=SeriesOptions(n_outer=4, n_inner=3, free_scale=free), verbose=True)
    print(f"fit {time.time() - t0:.0f}s", flush=True)
    tw, st = tweedie_stein(fit, M["Zo"], M["sZ"], M["obs"], M["cen"], M["shell"])
    scale = np.sqrt(M["eps"] * M["Sig"])
    SOUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SOUT / f"series_K{K}{'_free' if free else ''}.npz", hkl=M["hkl"], d=M["dref"], shell=M["shell"], cen=M["cen"],
                        ec=M["ec"], phase=M["phase"], scale=scale, z=fit.z, T=fit.T, A=fit.A, D=fit.D, beta=fit.beta,
                        lam=fit.lam, z0=fit.z0, tweedie=tw, stein=st, cov_diag=np.diagonal(fit.cov, axis1=1, axis2=2),
                        history=np.array(fit.history), cell=g["cell"])
    summ = json.loads((OUT / "summary.json").read_text())["stage1"]
    cov = {"k": [summ[d]["k"] for d in ids], "aniso_spread": [summ[d]["B_aniso_spread"] for d in ids],
           "k_sol": [summ[d]["k_sol"] for d in ids], "B_sol": [summ[d]["B_sol"] for d in ids],
           "sigma_a_last": [summ[d]["sigma_a"][-1] for d in ids], "D_last_shell": fit.D[-1].tolist(),
           "D_mean": fit.D.mean(0).tolist(), "beta_mean": fit.beta.mean(0).tolist()}
    corr = {k: [round(float(np.corrcoef(v, fit.A[:, j])[0, 1]), 2) for j in range(K)] for k, v in cov.items()}
    var_T = (fit.T**2).mean(0)
    # amplitude-bias check: mean series coefficient in bins of |E_c|, per component
    q = np.quantile(M["ec"], np.linspace(0, 1, 9))
    b = np.digitize(M["ec"], q[1:-1])
    trend = {f"comp{j + 1}": [round(float(st[b == i, 1 + j].mean()), 4) for i in range(8)] for j in range(K)}
    out = {"K": K, "lambda_by_shell": np.round(fit.lam, 5).tolist(), "series_variance": np.round(var_T, 5).tolist(),
           "series_variance_fraction": np.round(var_T / var_T.sum(), 3).tolist() if K else [],
           "D_range_by_shell": [[round(float(fit.D[s].min()), 4), round(float(fit.D[s].max()), 4)]
                                for s in range(fit.D.shape[0])],
           "beta_median_by_shell": np.round(np.median(fit.beta, 1), 5).tolist(),
           "objective_history": [round(h, 1) for h in fit.history],
           "loading_correlations_with_stage1": corr,
           "stein_series_vs_ec_octiles": trend,
           "ec_octile_edges": np.round(q, 3).tolist(),
           "A": np.round(fit.A, 4).tolist(), "crystal_ids": ids}
    (SOUT / f"series_K{K}{'_free' if free else ''}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("A", "crystal_ids", "objective_history")}, indent=1))
    return out


def free_crystals(ids, Ks, n_folds, free):
    """Leave-crystals-out: fit on the other crystals, score each held-out crystal on half its reflections
    after fitting its own D, beta (and series coefficients) on the other half; halves swapped."""
    from phridge.contrib.intensity_ll.low_rank_series import SeriesOptions, fit_series, free_crystal_loglik

    M, g = _data(ids)
    nc = len(ids)
    rho0 = np.minimum(g["rho"], 0.99)
    perm = np.random.default_rng(7).permutation(nc)
    folds = np.array_split(perm, n_folds)
    half = np.random.default_rng(8).random(len(M["ec"])) < 0.5
    path = SOUT / f"free_crystal{'_free' if free else ''}.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for fi, held in enumerate(folds):
        keep = np.setdiff1d(np.arange(nc), held)
        for K in Ks:
            key = f"fold{fi}_K{K}"
            if key in res:
                continue
            t0 = time.time()
            fit = fit_series(M["Zo"][:, keep], M["sZ"][:, keep], M["obs"][:, keep], M["cen"], M["shell"], M["ec"],
                             g["sigma_g"], rho0[:, keep], K, options=SeriesOptions(n_outer=3, n_inner=3, free_scale=free))
            out = {}
            for n in held:
                r = {}
                for use in ([True, False] if K else [False]):
                    vals = []
                    for A_, B_ in ((half, ~half), (~half, half)):
                        q = free_crystal_loglik(fit, M["Zo"][:, n], M["sZ"][:, n], M["obs"][:, n], M["cen"], M["shell"],
                                                A_, B_, use_series=use)
                        vals.append(q)
                    r["series" if use else "mean_only"] = {
                        "eval_mean": float(np.mean([v["eval_mean"] for v in vals])),
                        "n_eval": int(sum(v["n_eval"] for v in vals)),
                        "a": [v["a"] for v in vals]}
                out[ids[n]] = r
            res[key] = out
            SOUT.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res, indent=1))
            print(f"fold {fi} K {K}: {time.time() - t0:.0f}s  " +
                  "  ".join(f"{ids[n][-4:]}:{out[ids[n]].get('series', out[ids[n]]['mean_only'])['eval_mean']:.4f}"
                            for n in held), flush=True)
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--stage", choices=("crossfit", "final", "freecrystal"), required=True)
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--k-max", type=int, default=6)
    p.add_argument("--folds", type=int, default=2)
    p.add_argument("--free-scale", action="store_true", help="untie D and beta per crystal and shell")
    a = p.parse_args(argv)
    ids = json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    if a.stage == "crossfit":
        crossfit(ids, a.k_max, a.folds, a.free_scale)
    elif a.stage == "freecrystal":
        free_crystals(ids, [0, a.K], 6, a.free_scale)
    else:
        final(ids, a.K, a.free_scale)
    return 0


if __name__ == "__main__":
    sys.exit(main())
