"""Converge the q = 0 baselines of mac1_ensemble_tests and correct the site likelihood ratios.

The site fit starts from the q = 0 fit and runs further; where the q = 0 fit had not converged, that extra
optimisation shows up as a gain at every site (same LR for all sites, q ~ 0). Here the q = 0 fit is recomputed
(deterministic), the site-fit objective is recovered from the stored LR, the baseline is continued to
convergence, and LR = 2 (obj_q - obj0_converged), floored at 0 and flagged where the site fit is the worse.

    python -m examples.datasets.mac1_ensemble_baseline --part 0   (and --part 1 on a second core)
"""

from __future__ import annotations

import cctbx  # noqa: F401
import iotbx.pdb  # noqa: F401

import argparse
import json
import sys
import time

import numpy as np

from examples.datasets.mac1_ensemble_tests import EOUT, wobble
from examples.datasets.mac1_ground_state import DMSO_DIR
from examples.datasets.mac1_hit_detection import hit_column
from examples.datasets.mac1_re_series import ROUT, _load
from examples.datasets.mac1_series_likelihood import _data


def main(argv: list[str] | None = None) -> int:
    from phridge.contrib.intensity_ll.re_series import augment_with_wobble, crystal_fit_re

    p = argparse.ArgumentParser()
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--K", type=int, default=3)
    a_ = p.parse_args(argv)
    ids = json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    M, g = _data(ids)
    nc = len(ids)
    full = _load(ROUT / f"full_K{a_.K}.npz")
    folds = [_load(ROUT / f"fold{i}_K{a_.K}.npz") for i in range(6)]
    W, _ = wobble(full, folds, nc)
    full_aug = augment_with_wobble(full, W)
    folds_aug = [augment_with_wobble(f, W) for f in folds]
    perm = np.random.default_rng(7).permutation(nc)
    fold_of = {ids[int(n)]: i for i, fl in enumerate(np.array_split(perm, 6)) for n in fl}
    res = {}
    for f_ in (EOUT / f"results_K{a_.K}.json", EOUT / f"results_K{a_.K}_w2.json"):
        res.update(json.loads(f_.read_text())["crystals"])
    keys = sorted(res)[a_.part::2]
    out_path = EOUT / f"baseline_K{a_.K}_part{a_.part}.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    t0 = time.time()
    for key in keys:
        if key in out:
            continue
        kind, cid = key.split(":", 1)
        if kind == "hit":
            Zo, sZ, obs, _ = hit_column(M, cid)
            fit = full_aug
        else:
            n = ids.index(cid)
            Zo, sZ, obs = M["Zo"][:, n], M["sZ"][:, n], M["obs"][:, n]
            fit = folds_aug[fold_of[cid]]
        f0 = crystal_fit_re(fit, Zo, sZ, obs, M["cen"], M["shell"], obs)
        fc = crystal_fit_re(fit, Zo, sZ, obs, M["cen"], M["shell"], obs, n_rounds=6, max_iter=100,
                            init={"D": f0["D"], "beta": f0["beta"], "a": f0["a"]})
        obj0 = max(f0["objective"], fc["objective"])
        sites = {}
        for sid, v in res[key]["sites"].items():
            obj_q = f0["objective"] + v["LR"] / 2
            lr = 2 * (obj_q - obj0)
            sites[sid] = {"LR_raw": v["LR"], "LR": round(max(lr, 0.0), 3), "q": v["q"], "site_fit_worse": lr < 0}
        out[key] = {"baseline_gain": round(2 * (obj0 - f0["objective"]), 3), "sites": sites}
        out_path.write_text(json.dumps(out, indent=1))
        print(f"[{time.time() - t0:.0f}s] {key}: baseline gain {out[key]['baseline_gain']:.1f}  "
              f"max corrected LR {max(s['LR'] for s in sites.values()):.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
