"""Held-out audit of the Stein response under six nuisance treatments, all entries.

Per entry (waters omitted, as in the map screen; no refinement):

* V0 plug-in: the current sigma_A, fitted on work + free; Gaussian noise. Audited on
  the work and on the free reflections separately.
* Cross-fitted on the free set (K folds; each fold audited with a posterior fitted on
  the others): V1 Gaussian point, V2 Gaussian integrated, V3 Student-t point (global
  nu), V4 Student-t integrated (global nu), V5 Student-t point with per-shell nu.

The audit statistic is score / curvature per shell (acentric), which is 1 under a
correct model. Results go to ``data/nuisance_audit/<id>.json``.

    python -m examples.datasets.nuisance_audit            # all entries
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import xray  # noqa: F401
import mmtbx.model  # noqa: F401

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from examples.datasets.deposited_intensities import ENTRIES, fetch
from examples.datasets.map_screen import _prepare

VARIANTS = {
    "V1_gauss_point": ("gaussian", False),
    "V2_gauss_int": ("gaussian", True),
    "V3_t_point": ("global", False),
    "V4_t_int": ("global", True),
    "V5_t_shell_point": ("per_shell", False),
}


def _arrays(m):
    from phridge.contrib.intensity_ll.mli import normalize
    from phridge.contrib.intensity_ll.stein import equal_count_shells

    t = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float64))  # noqa: E731
    i_obs = m.i_obs
    fc = t(np.abs(np.asarray(m.f_model.data())))
    sa = t(m.sigma_a_per_refl)
    Ec, _, Zo, sZ = normalize(fc, t(i_obs.data()), t(i_obs.sigmas()), t(i_obs.epsilons().data().as_double()),
                              t(m.mean_i_per_refl), sa)
    cen = torch.as_tensor(np.asarray(i_obs.centric_flags().data(), dtype=bool))
    d = np.asarray(i_obs.d_spacings().data())
    return Ec, Zo, sZ, cen, sa, np.asarray(m.r_free_flags.data(), dtype=bool), equal_count_shells(1 / d**2, 20), d


def _summ(rows: list[dict]) -> dict:
    r = [x["R_score"] / x["R_curv"] for x in rows]
    return {"inner": round(float(np.mean(r[:5])), 3), "outer": round(float(np.mean(r[-3:])), 3),
            "rows": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()} for x in rows]}


def run(pdb_id: str, out_dir: Path) -> dict:
    from phridge.client.intensity.cli import from_files
    from phridge.contrib.intensity_ll.nuisance_cv import (
        NuisanceCVOptions, free_folds, grid_loglik, grid_posterior, integrated_audit_terms, nodes, shell_audit,
    )

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    *_, stripped, _ = _prepare(pdb_id, "water", out_dir)
    m = from_files(str(stripped), str(fetch(pdb_id)[1]), target="intensity", device="cpu", use_bulk_solvent=True)
    m.estimate_sigma_a()
    Ec, Zo, sZ, cen, sa_plug, r_free, shell, d = _arrays(m)
    opts = NuisanceCVOptions()
    cen_np = cen.numpy()
    out: dict = {"pdb_id": pdb_id, "n": int(Ec.shape[0]), "n_free": int(r_free.sum())}

    # V0: plug-in sigma_A, Gaussian, all reflections
    from phridge.contrib.intensity_ll.nuisance_cv import coefficient_and_curvature

    c0, k0 = coefficient_and_curvature(Ec, sa_plug, Zo, sZ, cen, float("inf"), opts)
    a0 = (1 - sa_plug**2).numpy()
    terms0 = {"c": c0.numpy(), "a": a0,
              "r_curv": np.where(cen_np, a0 * k0.numpy() / sa_plug.numpy()**2, a0 * k0.numpy() / (4 * sa_plug.numpy()**2))}
    out["V0_plugin_work"] = _summ(shell_audit(terms0, shell, cen_np, ~r_free))
    out["V0_plugin_free"] = _summ(shell_audit(terms0, shell, cen_np, r_free))

    # cross-fitted variants on the free set
    fi = np.nonzero(r_free)[0]
    Ef, Zf, sf, cf, shf = Ec[fi], Zo[fi], sZ[fi], cen[fi], shell[fi]
    fold = free_folds(np.ones(fi.size, bool), shf, cf.numpy(), opts.n_folds, opts.seed)
    L = grid_loglik(Ef, Zf, sf, cf, opts)
    shells = np.unique(shell)
    full_post = {}
    for name, (mode, integ) in VARIANTS.items():
        acc = {"c": np.zeros(fi.size), "a": np.zeros(fi.size), "r_curv": np.zeros(fi.size)}
        for k in range(opts.n_folds):
            post = grid_posterior(L, shf, fold != k, opts.sigma_a_grid, opts.nu_grid, mode)
            held = np.nonzero(fold == k)[0]
            terms = integrated_audit_terms(Ef[held], Zf[held], sf[held], cf[held], shf[held],
                                           nodes(post, integ, opts.n_nodes), post.shells, opts)
            for key in acc:
                acc[key][held] = terms[key]
        out[name] = _summ(shell_audit(acc, shf, cf.numpy(), np.ones(fi.size, bool)))
        full_post[mode] = grid_posterior(L, shf, np.ones(fi.size, bool), opts.sigma_a_grid, opts.nu_grid, mode)

    # nuisance summaries from the full free set
    ms, sds = full_post["gaussian"].sigma_a_moments()
    plug = [float(sa_plug.numpy()[shell == s].mean()) for s in shells]
    mn, sdn, pinf = full_post["global"].nu_moments()
    mns, sdns, pinfs = full_post["per_shell"].nu_moments()
    out["sigma_a"] = {"plugin": [round(x, 3) for x in plug],
                      "free_mean": [round(float(1 / (1 + np.exp(-x))), 3) for x in ms],
                      "free_sd_logit": [round(float(x), 3) for x in sds]}
    out["nu_global"] = {"median": round(float(np.exp(mn[0])), 2), "sd_log": round(float(sdn[0]), 2),
                        "p_gaussian": round(float(pinf[0]), 3)}
    out["nu_per_shell"] = {"median": [round(float(np.exp(x)), 1) for x in mns],
                           "p_gaussian": [round(float(x), 2) for x in pinfs]}
    out["d_mid"] = [round(float(np.median(d[shell == s])), 3) for s in shells]
    out["seconds"] = round(time.time() - t0, 1)
    (out_dir / f"{pdb_id}.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Held-out audit of the Stein response under nuisance treatments")
    p.add_argument("ids", nargs="*", default=list(ENTRIES))
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "data" / "nuisance_audit"))
    args = p.parse_args(argv)
    keys = ["V0_plugin_work", "V0_plugin_free", *VARIANTS]
    for pid in args.ids:
        r = run(pid.lower(), Path(args.out))
        print(pid, " ".join(f"{k}={r[k]['inner']:.2f}/{r[k]['outer']:.2f}" for k in keys),
              f"nu={r['nu_global']['median']} pG={r['nu_global']['p_gaussian']} t={r['seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
