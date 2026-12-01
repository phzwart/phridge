"""Random components of the Mac1 ground-state crystals, by factor-analysis EM with cross-fitting.

On top of the joint ground state (``mac1_ground_state``): for every crystal, the Tweedie residual
about the shared posterior ground state along the model phase (prior CN(rho_n Z_hat, 1 - rho_n^2)),
centred and whitened per crystal and shell. Those residuals are modelled as

    x_h = L f_h + e_h,   f_h ~ N(0, I_K) random per reflection,   e_h ~ N(0, diag psi),

fitted by EM. K is chosen by cross-fitting over reflections (fit on one random half, Gaussian
log likelihood of the other, both ways; K = 0 is independent noise per crystal). Reproducibility
over crystals: the crystals are split in half several times, each half fits its own components,
and the principal angles between the two halves' reflection-space components (factor scores)
show which directions both halves find.

    python -m examples.datasets.mac1_ground_state_components
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
import iotbx.pdb  # noqa: F401

import argparse
import json
import sys

import numpy as np

from examples.datasets.mac1_ground_state import DMSO_DIR, OUT, build_matrix


def main(argv: list[str] | None = None) -> int:
    from phridge.contrib.intensity_ll.ground_state import (crystal_residuals, factor_analysis_em, fa_heldout_loglik,
                                                         factor_scores)

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--k-max", type=int, default=10)
    p.add_argument("--splits", type=int, default=6)
    p.add_argument("--n-shells", type=int, default=10)
    args = p.parse_args(argv)
    ids = json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    M = build_matrix(ids, args.n_shells, 0.8)
    g = np.load(OUT / "ground_state.npz")
    assert np.array_equal(M["hkl"], g["hkl"])
    rho = g["rho"][g["shell"]]                                   # (n_refl, n_cryst)
    X = crystal_residuals(M["Zo"], M["sZ"], M["obs"], g["z_inphase"], rho, M["cen"])
    full = np.all(np.isfinite(X), 1)
    X, shell = X[full], g["shell"][full]
    raw_rms = np.sqrt(np.nanmean(X**2))
    for s_ in range(int(shell.max()) + 1):           # centre and whiten per crystal and shell
        q = shell == s_
        X[q] = (X[q] - X[q].mean(0)) / X[q].std(0)
    n, pdim = X.shape
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    fa, fb = perm[: n // 2], perm[n // 2:]
    held = []
    for K in range(args.k_max + 1):
        A, B = factor_analysis_em(X[fa], K), factor_analysis_em(X[fb], K)
        held.append(fa_heldout_loglik(X[fb], A) + fa_heldout_loglik(X[fa], B))
        print(f"K {K:2d}: held-out log L {held[-1]:.1f}  (per reflection vs K=0 {(held[-1] - held[0]) / n:+.4f})", flush=True)
    K_best = int(np.argmax(held))
    fit = factor_analysis_em(X, K_best)
    tot = float(np.trace(X.T @ X) / n)
    explained = [float(np.sum(fit.loadings[:, k] ** 2) / tot) for k in range(K_best)]
    # crystal split-halves: principal angles between reflection-space components
    cos = []
    Kc = max(K_best, 1)
    for s in range(args.splits):
        pc = np.random.default_rng(100 + s).permutation(pdim)
        h1, h2 = pc[: pdim // 2], pc[pdim // 2:]
        S1 = factor_scores(X[:, h1], factor_analysis_em(X[:, h1], Kc))
        S2 = factor_scores(X[:, h2], factor_analysis_em(X[:, h2], Kc))
        Q1, _ = np.linalg.qr(S1)
        Q2, _ = np.linalg.qr(S2)
        cos.append(np.linalg.svd(Q1.T @ Q2, compute_uv=False))
    cos = np.array(cos)
    # same split statistic under the null: residuals with crystals' rows permuted independently
    Xn = X.copy()
    for j in range(pdim):
        Xn[:, j] = Xn[rng.permutation(n), j]
    null_cos = []
    for s in range(3):
        pc = np.random.default_rng(200 + s).permutation(pdim)
        h1, h2 = pc[: pdim // 2], pc[pdim // 2:]
        Q1, _ = np.linalg.qr(factor_scores(Xn[:, h1], factor_analysis_em(Xn[:, h1], Kc)))
        Q2, _ = np.linalg.qr(factor_scores(Xn[:, h2], factor_analysis_em(Xn[:, h2], Kc)))
        null_cos.append(np.linalg.svd(Q1.T @ Q2, compute_uv=False))
    out = {"n_reflections_complete": int(n), "n_crystals": int(pdim), "residual_rms_normalised_units": round(float(raw_rms), 4),
           "heldout_loglik_per_refl_vs_K0": [round((h - held[0]) / n, 5) for h in held], "K_best": K_best,
           "variance_explained_by_component": [round(e, 4) for e in explained],
           "psi_median": round(float(np.median(fit.psi)), 4),
           "split_half_cosines_mean": np.round(cos.mean(0), 3).tolist(), "split_half_cosines_sd": np.round(cos.std(0), 3).tolist(),
           "null_split_half_cosines_mean": np.round(np.mean(null_cos, 0), 3).tolist(),
           "loadings": np.round(fit.loadings, 4).tolist(), "crystal_ids": ids}
    np.savez_compressed(OUT / "components.npz", hkl=M["hkl"][full], scores=factor_scores(X, fit), loadings=fit.loadings, psi=fit.psi)
    (OUT / "components.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("loadings", "crystal_ids")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
