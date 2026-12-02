"""Site likelihood ratios of mac1_ensemble_tests on equal optimisation footing.

The per-crystal objective (D, beta per shell, coefficients a, wobble b) has more than one local optimum.
A site fit started from the q = 0 fit can land in a better basin of the nuisance parameters, which shows up
as the same large LR at every site with q ~ 0 (seen for ground-state crystals P0099, P0103, P0108, P0070).

Protocol per crystal:
  1. f0: q = 0 fit from the default start.
  2. for each site: fq from f0; then a q = 0 refit started at fq's D, beta, a.
  3. baseline = best q = 0 objective over all starts.
  4. for each site whose fq is below the baseline: refit fq from the baseline parameters; keep the better.
  LR = 2 (obj_q - baseline), so a gain in the nuisance parameters alone cannot count as site signal.

    python -m examples.datasets.mac1_ensemble_sites --part 0   (and --part 1)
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

from examples.datasets.mac1_ensemble_tests import EOUT, wobble
from examples.datasets.mac1_ground_state import DMSO_DIR, REF
from examples.datasets.mac1_hit_detection import HITS, hit_column
from examples.datasets.mac1_re_series import ROUT, _load
from examples.datasets.mac1_series_likelihood import _data
from examples.datasets.site_tools import SiteTools, ligand_atoms


def main(argv: list[str] | None = None) -> int:
    from phridge.contrib.intensity_ll.re_series import augment_with_wobble, crystal_fit_re

    p = argparse.ArgumentParser()
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--only", nargs="*", default=None, help="restrict to these crystal ids")
    a_ = p.parse_args(argv)
    ids = json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    M, g = _data(ids)
    nc = len(ids)
    shell, cen = M["shell"], M["cen"]
    root = np.sqrt(M["eps"] * M["Sig"])
    phase = M["phase"]
    full = _load(ROUT / f"full_K{a_.K}.npz")
    folds = [_load(ROUT / f"fold{i}_K{a_.K}.npz") for i in range(6)]
    W, _ = wobble(full, folds, nc)
    full_aug = augment_with_wobble(full, W)
    folds_aug = [augment_with_wobble(f, W) for f in folds]
    perm = np.random.default_rng(7).permutation(nc)
    fold_of = {int(n): i for i, fl in enumerate(np.array_split(perm, 6)) for n in fl}
    ref_h = iotbx.pdb.input(file_name=str(REF)).construct_hierarchy()
    prot = ref_h.select(ref_h.atom_selection_cache().selection("not water and not element H"))
    tools = SiteTools(M["hkl"], g["cell"], float(M["dref"].min()), np.array(prot.atoms().extract_xyz()))
    hits = sorted(d.name for d in HITS.iterdir() if d.is_dir() and d.name.startswith("UCSF-P"))
    sites = {}
    for hid in hits:
        lig = ligand_atoms(sorted((HITS / hid).glob("*phenix_refined.pdb"))[0])
        sites[hid] = {"chi": tools.site_mask(np.array([at["xyz"] for at in lig])), "Lam": tools.ligand_sf(lig)}

    def par(f):
        return {"D": f["D"], "beta": f["beta"], "a": f["a"]}

    def evaluate(fit, Zo, sZ, obs, site_ids):
        fx = lambda **kw: crystal_fit_re(fit, Zo, sZ, obs, cen, shell, obs, **kw)  # noqa: E731
        f0 = fx()
        Psi = tools.synth(fit.theta() @ np.concatenate([[1.0], f0["a"]]) * root * phase)
        deltas, fq, base = {}, {}, f0
        for sid in site_ids:
            s = sites[sid]
            deltas[sid] = (s["Lam"] - tools.back(s["chi"] * Psi)) * np.conj(phase) / root
            fq[sid] = fx(delta=deltas[sid], init=par(f0))
            f00 = fx(init=par(fq[sid]))
            if f00["objective"] > base["objective"]:
                base = f00
        n_restart = 0
        for sid in site_ids:
            if fq[sid]["objective"] < base["objective"]:
                alt = fx(delta=deltas[sid], init=par(base))
                n_restart += 1
                if alt["objective"] > fq[sid]["objective"]:
                    fq[sid] = alt
        return {"baseline_gain": round(2 * (base["objective"] - f0["objective"]), 3), "n_restart": n_restart,
                "sites": {sid: {"LR": round(2 * (fq[sid]["objective"] - base["objective"]), 3),
                                "q": round(fq[sid]["q"], 4)} for sid in site_ids}}

    jobs = [(f"hit:{h}", None) for h in hits] + [(f"null:{ids[n]}", n) for n in range(nc)]
    if a_.only:
        jobs = [j for j in jobs if j[0].split(":", 1)[1] in a_.only]
    jobs = jobs[a_.part::2]
    path = EOUT / f"sites_K{a_.K}_part{a_.part}.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    t0 = time.time()
    for key, n in jobs:
        if key in out:
            continue
        if n is None:
            hid = key.split(":", 1)[1]
            Zo, sZ, obs, _ = hit_column(M, hid)
            r = evaluate(full_aug, Zo, sZ, obs, [hid])
        else:
            r = evaluate(folds_aug[fold_of[n]], M["Zo"][:, n], M["sZ"][:, n], M["obs"][:, n], hits)
        out[key] = r
        path.write_text(json.dumps(out, indent=1))
        print(f"[{time.time() - t0:.0f}s] {key}: baseline gain {r['baseline_gain']:.1f}, restarts {r['n_restart']}, "
              f"max LR {max(v['LR'] for v in r['sites'].values()):.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
