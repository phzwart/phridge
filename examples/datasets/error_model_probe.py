"""Intensity-dependent error model, sigma'^2 = k^2 sigma^2 + (b I)^2, fitted on free folds; held-out audit.

Per entry (waters omitted): (k, b) on a grid, jointly with sigma_A per shell, on the training
folds of the free set; either one (k, b) for all shells (``global``) or per shell; each fold
audited (score / curvature, acentric) with the fit from the other folds. ``baseline`` is the
deposited sigma (k = 1, b = 0). Results: data/nuisance_audit/error_model_probe.json.

    python -m examples.datasets.error_model_probe 3ks3 1a6m
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import xray  # noqa: F401
import mmtbx.model  # noqa: F401
import sys, json, numpy as np, torch
from pathlib import Path
from phridge.client.intensity.cli import from_files
from examples.datasets.deposited_intensities import fetch
from examples.datasets.nuisance_audit import _arrays
from phridge.contrib.intensity_ll.nuisance_cv import (NuisanceCVOptions, free_folds, grid_loglik,
    integrated_audit_terms, shell_audit)
KS = [0.4, 0.55, 0.7, 0.85, 1.0, 1.2]
BS = [0.0, 0.03, 0.07, 0.15, 0.3, 0.5]
def sig(sZ, Zo, k, b): return torch.sqrt((k * sZ) ** 2 + (b * Zo.abs()) ** 2)
res = {}
for pid in (sys.argv[1:] or ['3ks3', '3d92', '3hs4', '5eh5', '4hew', '4i8h', '1rqw', '5kxv', '1a6m', '6ekx', '5yrk']):
    m = from_files(f'examples/datasets/data/nuisance_audit/{pid}_water_omit.pdb', str(fetch(pid)[1]),
                   target='intensity', device='cpu', use_bulk_solvent=True)
    m.estimate_sigma_a()
    Ec, Zo, sZ, cen, sa, r_free, shell, d = _arrays(m)
    opts = NuisanceCVOptions(nu_grid=[float('inf')])
    fi = np.nonzero(r_free)[0]
    Ef, Zf, sf, cf, shf = Ec[fi], Zo[fi], sZ[fi], cen[fi], shell[fi]
    fold = free_folds(np.ones(fi.size, bool), shf, cf.numpy(), 5, 0)
    combos = [(k, b) for k in KS for b in BS]
    L = np.stack([grid_loglik(Ef, Zf, sig(sf, Zf, k, b), cf, opts)[:, :, 0] for k, b in combos], axis=2)  # (n, sA, combo)
    shells = np.unique(shf)
    out = {}
    for mode in ("baseline", "global", "per_shell"):
        acc = {"c": np.zeros(fi.size), "a": np.zeros(fi.size), "r_curv": np.zeros(fi.size)}
        picks = []
        for f in range(5):
            tr = fold != f
            S = np.stack([L[tr & (shf == s)].sum(0) for s in shells])  # (n_shell, sA, combo)
            prof = S.max(1)  # profile over sigma_A: (n_shell, combo)
            if mode == "baseline":
                choice = [None] * len(shells)
            elif mode == "global":
                g = int(np.argmax(prof.sum(0))); choice = [g] * len(shells)
            else:
                choice = [int(np.argmax(prof[i])) for i in range(len(shells))]
            if f == 0: picks = [combos[c] if c is not None else (1.0, 0.0) for c in choice]
            for i, s in enumerate(shells):
                held = np.nonzero((fold == f) & (shf == s))[0]
                if held.size == 0: continue
                if choice[i] is None:
                    Sb = np.stack([grid_loglik(Ef[tr & (shf == s)], Zf[tr & (shf == s)], sf[tr & (shf == s)], cf[tr & (shf == s)], opts)[:, :, 0].sum(0)])
                    j = int(np.argmax(Sb[0])); kk, bb = 1.0, 0.0
                else:
                    j = int(np.argmax(S[i, :, choice[i]])); kk, bb = combos[choice[i]]
                sa_node = np.full(len(shells), opts.sigma_a_grid[j])
                t = integrated_audit_terms(Ef[held], Zf[held], sig(sf[held], Zf[held], kk, bb), cf[held], shf[held],
                                           [(1.0, sa_node, float('inf'))], shells, opts)
                for key in acc: acc[key][held] = t[key]
        rows = shell_audit(acc, shf, cf.numpy(), np.ones(fi.size, bool))
        r = [x['R_score'] / x['R_curv'] for x in rows]
        out[mode] = {"inner": round(float(np.mean(r[:5])), 3), "outer": round(float(np.mean(r[-3:])), 3), "picks_fold0": picks}
    res[pid] = out
    g = out['global']['picks_fold0'][0]
    print(pid, f"baseline {out['baseline']['inner']:.2f}/{out['baseline']['outer']:.2f}  global(k={g[0]},b={g[1]}) {out['global']['inner']:.2f}/{out['global']['outer']:.2f}"
          f"  per-shell {out['per_shell']['inner']:.2f}/{out['per_shell']['outer']:.2f}  outer picks {out['per_shell']['picks_fold0'][-3:]}", flush=True)
json.dump(res, open('examples/datasets/data/nuisance_audit/error_model_probe.json', 'w'), indent=1)
