"""Real-space view of the basis-ensemble wobble on the Mac1 ground-state set.

Wobble modes W (delete-d jackknife of the common mean over the six crystal-fold refits) are synthesised along
the model phase; the per-voxel wobble amplitude is sqrt(sum_j w_j(x)^2). For comparison, the spread between
crystals carried by the series, sqrt(sum_k psi_k t_k(x)^2). Both are sampled at the atoms of the reference
model and averaged per residue. The null crystals' fitted wobble coefficients b (prior N(0, 1)) are shown too.

    python -m examples.datasets.mac1_wobble_views
"""

from __future__ import annotations

import cctbx  # noqa: F401
from cctbx import maptbx, miller  # noqa: F401
import iotbx.pdb  # noqa: F401

import json
import sys

import numpy as np

from examples.datasets.mac1_ensemble_tests import EOUT, wobble
from examples.datasets.mac1_ground_state import DMSO_DIR, OUT, REF
from examples.datasets.mac1_re_series import ROUT, _load
from examples.datasets.mac1_series_likelihood import _data
from examples.datasets.site_tools import SiteTools

VOUT = OUT / "series" / "wobble_views"


def compute(K=3):
    ids = json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    M, g = _data(ids)
    full = _load(ROUT / f"full_K{K}.npz")
    folds = [_load(ROUT / f"fold{i}_K{K}.npz") for i in range(6)]
    W, winfo = wobble(full, folds, len(ids))
    h = iotbx.pdb.input(file_name=str(REF)).construct_hierarchy()
    sel = h.select(h.atom_selection_cache().selection("not water and not element H"))
    atoms = [(a.parent().parent().parent().id, int(a.parent().parent().resseq.strip()), a.parent().resname.strip(),
              float(a.b)) for a in sel.atoms()]
    xyz = np.array(sel.atoms().extract_xyz())
    tools = SiteTools(M["hkl"], g["cell"], float(M["dref"].min()), xyz)
    root = np.sqrt(M["eps"] * M["Sig"])
    phase = M["phase"]
    wmaps = np.stack([tools.synth(W[:, j] * root * phase) for j in range(W.shape[1])])
    smaps = np.stack([tools.synth(np.sqrt(full.psi[k]) * full.T[:, k] * root * phase) for k in range(full.K)])
    mean_map = tools.synth(full.z * root * phase)
    fr = np.array(tools.uc.fractionalize(__import__("cctbx.array_family.flex", fromlist=["flex"]).vec3_double(xyz)))
    gi = np.round(fr * np.array(tools.n_grid)).astype(int) % np.array(tools.n_grid)
    at = lambda m: m[..., gi[:, 0], gi[:, 1], gi[:, 2]]  # noqa: E731
    w_at, s_at, rho_at = at(wmaps), at(smaps), at(mean_map)
    keys = sorted({(c, r) for c, r, _, _ in atoms})
    res = []
    for c, r in keys:
        m = np.array([(a[0], a[1]) == (c, r) for a in atoms])
        res.append({"chain": c, "resseq": r, "resname": next(a[2] for a in atoms if (a[0], a[1]) == (c, r)),
                    "b": float(np.mean([a[3] for a, mm in zip(atoms, m) if mm])),
                    "wobble_rms": float(np.sqrt(np.mean(np.sum(w_at[:, m] ** 2, 0)))),
                    "wobble_modes": np.sqrt(np.mean(w_at[:, m] ** 2, 1)).tolist(),
                    "series_rms": float(np.sqrt(np.mean(np.sum(s_at[:, m] ** 2, 0)))),
                    "density": float(np.mean(rho_at[m]))})
    bvals = {}
    for f in (EOUT / f"results_K{K}.json", EOUT / f"results_K{K}_w2.json"):
        for key, v in json.loads(f.read_text())["crystals"].items():
            if key.startswith("null:"):
                bvals[key[5:]] = v["wobble_b"]
    dp = tools.d_pro.reshape(tools.n_grid)
    vox = {"protein (<1.5 A)": dp <= 1.5, "solvent (>4 A)": ~np.isfinite(dp)}
    region_rms = {name: {"wobble": float(np.sqrt(np.mean(np.sum(wmaps[:, v] ** 2, 0)))),
                         "series": float(np.sqrt(np.mean(np.sum(smaps[:, v] ** 2, 0)))),
                         "mean_map_sd": float(np.std(mean_map[v]))} for name, v in vox.items()}
    VOUT.mkdir(parents=True, exist_ok=True)
    out = {"region_rms": region_rms, "wobble": winfo, "residues": res, "null_wobble_b": bvals}
    (VOUT / "wobble_residues.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    o = compute()
    r = o["residues"]
    from scipy.stats import spearmanr
    w = np.array([x["wobble_rms"] for x in r]); s = np.array([x["series_rms"] for x in r]); b = np.array([x["b"] for x in r])
    print("n residues", len(r), "spearman wobble~B %.2f, series~B %.2f, wobble~series %.2f" % (
        spearmanr(w, b)[0], spearmanr(s, b)[0], spearmanr(w, s)[0]))
    top = sorted(r, key=lambda x: -x["wobble_rms"])[:15]
    print("top wobble:", [(x["chain"] + str(x["resseq"]) + x["resname"], round(x["wobble_rms"], 4)) for x in top])
    top = sorted(r, key=lambda x: -x["series_rms"])[:15]
    print("top series:", [(x["chain"] + str(x["resseq"]) + x["resname"], round(x["series_rms"], 4)) for x in top])
    print("region rms", json.dumps(o["region_rms"]))
    bb = np.array(list(o["null_wobble_b"].values()))
    print("null b: mean", bb.mean(0).round(2), "sd", bb.std(0).round(2), "n", len(bb))
    sys.exit(0)
