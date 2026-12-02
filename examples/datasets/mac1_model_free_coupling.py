"""Model-free check of the coupled 99-101 / Ile131-loop motion, straight from the observed intensities.

No series, no displacement or torsion fit. Per crystal: observed normalised amplitudes E = sqrt(Z), scaled per
resolution shell to the mean over crystals, minus that mean: dE. Maps of dE (model phases, the only model input)
are made from two disjoint random halves of the reflections, so map noise in the two halves is independent.
  region A: chain A 99-101 (voxels within 1.6 A of its atoms, protein-exclusion as for sites)
  region B: chain A 129-132
Score s_A per crystal = first principal component of region A over the 34 crystals, from reflection half 1.
Score s_B the same for region B, from reflection half 2. The statistic is |corr(s_A, s_B)| over crystals.
Null: (i) permutations of crystals; (ii) control pairs: every other pair of 3-residue (A) and 4-residue (B)
stretches of either chain whose centroids lie as close as A and B (+-1.5 A) and that are not sequence
neighbours. Also: correlation of s_A with the series term-1 coefficients (fitted from all reflections).

    python -m examples.datasets.mac1_model_free_coupling
"""

from __future__ import annotations

import cctbx  # noqa: F401
from cctbx import maptbx, miller  # noqa: F401
import iotbx.pdb  # noqa: F401

import json
import sys

import numpy as np
from scipy.spatial import cKDTree

from examples.datasets.mac1_ground_state import DMSO_DIR, OUT, REF
from examples.datasets.mac1_re_series import ROUT, _load
from examples.datasets.mac1_series_likelihood import _data
from examples.datasets.site_tools import SiteTools

MOUT = OUT / "series" / "mode_motion"


def pc1(V):
    """First principal component scores over crystals (rows), sign fixed by the largest loading."""
    Vc = V - V.mean(0)
    U, S, Wt = np.linalg.svd(Vc, full_matrices=False)
    s = U[:, 0] * S[0]
    return s * np.sign(Wt[0, np.argmax(np.abs(Wt[0]))]), float(S[0] ** 2 / np.sum(S**2)), Wt[0]


NG = 0


def main():
    ids = json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    M, g = _data(ids)
    nr, nc = M["obs"].shape
    root, phase, shell = np.sqrt(M["eps"] * M["Sig"]), M["phase"], M["shell"]
    E = np.sqrt(np.maximum(M["Zo"], 0)) * M["obs"]
    obs = M["obs"].astype(float)
    Ebar = E.sum(1) / np.maximum(obs.sum(1), 1)
    dE = np.zeros_like(E)
    for n in range(nc):
        for s in range(int(shell.max()) + 1):
            m = (shell == s) & M["obs"][:, n]
            k = np.sum(E[m, n] * Ebar[m]) / np.sum(Ebar[m] ** 2)
            dE[m, n] = E[m, n] - k * Ebar[m]

    h = iotbx.pdb.input(file_name=str(REF)).construct_hierarchy()
    sel = h.select(h.atom_selection_cache().selection("(chain A or chain B) and not element H and not water"))
    at = [(a.parent().parent().parent().id, int(a.parent().parent().resseq.strip()), a.name.strip(), np.array(a.xyz))
          for a in sel.atoms() if a.parent().altloc in ("", "A")]
    pxyz = np.array([a[3] for a in at])
    tools = SiteTools(M["hkl"], g["cell"], float(M["dref"].min()), pxyz)
    half = np.random.default_rng(11).random(nr) < 0.5

    maps = {}
    for hn, hm in (("h1", half), ("h2", ~half)):
        maps[hn] = np.stack([tools.synth(np.where(hm, dE[:, n], 0) * root * phase) for n in range(nc)])

    # crystal-wide components: leading PCs of the difference maps over the whole protein, per half
    pmask = tools.site_mask(pxyz, lig_radius=1.2, prot_exclude=0.0) > 0.5
    G = {}
    for hn in ("h1", "h2"):
        V = maps[hn][:, pmask]
        U, S, _ = np.linalg.svd(V - V.mean(0), full_matrices=False)
        G[hn] = U[:, :NG] * S[:NG]

    def region(chain, lo, hi):
        xyz = np.array([a[3] for a in at if a[0] == chain and lo <= a[1] <= hi])
        m = tools.site_mask(xyz, lig_radius=1.2, prot_exclude=0.0) > 0.5
        return m, xyz.mean(0)

    def score(mask, hn):
        V = maps[hn][:, mask]
        V = V - V.mean(0)
        if NG:
            Gc = G[hn] - G[hn].mean(0)
            V = V - Gc @ np.linalg.lstsq(Gc, V, rcond=None)[0]
        return pc1(V)

    mA, cA = region("A", 99, 101)
    mB, cB = region("A", 129, 132)
    sA, evA, _ = score(mA, "h1")
    sB, evB, _ = score(mB, "h2")
    r = float(np.corrcoef(sA, sB)[0, 1])
    # the reverse split as a replicate
    sA2, _, _ = score(mA, "h2")
    sB2, _, _ = score(mB, "h1")
    r2 = float(np.corrcoef(sA2, sB2)[0, 1])
    rng = np.random.default_rng(3)
    perm = np.array([abs(np.corrcoef(sA, rng.permutation(sB))[0, 1]) for _ in range(20000)])
    p_perm = float((1 + np.sum(perm >= abs(r))) / (1 + len(perm)))
    full = _load(ROUT / "full_K3.npz")
    r_term = [float(np.corrcoef(sA, full.A[:, k])[0, 1]) for k in range(full.K)]
    # same-region reproducibility across halves (signal vs noise in region A alone)
    r_AA = float(np.corrcoef(sA, sA2)[0, 1])

    # control pairs
    dist_AB = float(np.linalg.norm(cA - cB))
    cents = {}
    for ch in "AB":
        res = sorted({a[1] for a in at if a[0] == ch})
        for lo in res:
            for L in (3, 4):
                hi = lo + L - 1
                xyz = np.array([a[3] for a in at if a[0] == ch and lo <= a[1] <= hi])
                if len({a[1] for a in at if a[0] == ch and lo <= a[1] <= hi}) == L:
                    cents[(ch, lo, hi)] = xyz.mean(0)
    pairs = []
    keys3 = [k for k in cents if k[2] - k[1] == 2]
    keys4 = [k for k in cents if k[2] - k[1] == 3]
    for ka in keys3:
        for kb in keys4:
            if ka[0] == kb[0] and abs(ka[1] - kb[1]) < 8:
                continue
            if ka == ("A", 99, 101) and kb == ("A", 129, 132):
                continue
            if abs(np.linalg.norm(cents[ka] - cents[kb]) - dist_AB) < 1.5:
                pairs.append((ka, kb))
    ctrl = []
    cache = {}
    for ka, kb in pairs:
        if ka not in cache:
            cache[ka] = score(region(*ka)[0], "h1")[0]
        kbk = ("h2",) + kb
        if kbk not in cache:
            cache[kbk] = score(region(*kb)[0], "h2")[0]
        ctrl.append(abs(float(np.corrcoef(cache[ka], cache[kbk])[0, 1])))
    ctrl = np.array(ctrl)
    out = {"r_AB_h1h2": round(r, 3), "r_AB_h2h1": round(r2, 3), "p_permutation": p_perm,
           "r_AA_across_halves": round(r_AA, 3), "pc1_share_A": round(evA, 3), "pc1_share_B": round(evB, 3),
           "corr_sA_with_term_coefficients": np.round(r_term, 3).tolist(), "centroid_distance_AB": round(dist_AB, 2),
           "n_control_pairs": int(len(ctrl)),
           "control_abs_r": {"median": round(float(np.median(ctrl)), 3), "q95": round(float(np.quantile(ctrl, 0.95)), 3),
                             "max": round(float(ctrl.max()), 3),
                             "fraction_ge_observed": round(float(np.mean(ctrl >= abs(r))), 4)},
           "sA": np.round(sA, 4).tolist(), "sA_h2": np.round(sA2, 4).tolist(), "sB": np.round(sB, 4).tolist(), "term1": np.round(full.A[:, 0], 4).tolist(),
           "control_values": np.round(ctrl, 3).tolist()}
    out["n_global_removed"] = NG
    (MOUT / f"model_free_coupling_g{NG}.json").write_text(json.dumps(out, indent=1))
    print("removed global components:", NG)
    print(json.dumps({k: v for k, v in out.items() if k not in ("sA", "sB", "term1", "control_values")}, indent=1))
    return 0


if __name__ == "__main__":
    NG = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    sys.exit(main())
