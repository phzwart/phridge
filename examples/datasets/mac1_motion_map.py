"""Crystal-to-crystal backbone motion along the whole Mac1 chain, from the three series terms.

Per atom and term the term map within 1.2 A is fitted as -u . grad rho + c rho (as in mac1_mode_motion).
Per residue: backbone (N, CA, C, O) mean shift u_rk for each term. Since the coefficients are independent with
unit variance, the rms crystal-to-crystal backbone displacement is sqrt(sum_k |u_rk|^2). Its estimation noise
comes from the same fit on the fold-jackknife noise of the terms; the debiased motion is
sqrt(max(0, sum_k |u_rk|^2 - noise^2)). Burial: number of protein heavy atoms within 10 A of the CA.

    python -m examples.datasets.mac1_motion_map
"""

from __future__ import annotations

import cctbx  # noqa: F401
from cctbx import maptbx, miller  # noqa: F401
import iotbx.pdb  # noqa: F401

import json
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from examples.datasets.mac1_ground_state import DMSO_DIR, OUT, REF
from examples.datasets.mac1_mode_motion import FineMaps
from examples.datasets.mac1_re_series import ROUT, _load
from examples.datasets.mac1_series_likelihood import _data

MOUT = OUT / "series" / "mode_motion"
BB = ("N", "CA", "C", "O")


def main():
    ids = json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    M, g = _data(ids)
    full = _load(ROUT / "full_K3.npz")
    folds = [_load(ROUT / f"fold{i}_K3.npz") for i in range(6)]
    root, phase = np.sqrt(M["eps"] * M["Sig"]), M["phase"]
    F = FineMaps(M, g)
    Tf = full.T * np.sqrt(full.psi)
    devs = []
    for f in folds:
        Tk = f.T * np.sqrt(f.psi)
        U, _, Vt = np.linalg.svd(Tk.T @ Tf)
        devs.append(Tk @ (U @ Vt) - Tf)
    devs = np.stack(devs)
    jk = np.sqrt((len(ids) - len(ids) / 6) / (len(ids) / 6 * 6))
    noise = (devs - devs.mean(0)) * jk
    rho = F.synth(full.z * root * phase)
    grho = F.grad(rho)
    maps = {k: F.synth(Tf[:, k] * root * phase) for k in range(full.K)}
    nmaps = {(k, b): F.synth(noise[b, :, k] * root * phase) for k in range(full.K) for b in range(6)}

    h = iotbx.pdb.input(file_name=str(REF)).construct_hierarchy()
    sel = h.select(h.atom_selection_cache().selection("(chain A or chain B) and not element H"))
    allat = [(a.parent().parent().parent().id, int(a.parent().parent().resseq.strip()), a.parent().resname.strip(),
              a.name.strip(), a.parent().altloc, tuple(a.xyz), float(a.b)) for a in sel.atoms()]
    allat = [a for a in allat if a[4] in ("", "A")]
    prot_xyz = np.array([a[5] for a in allat])
    tree = cKDTree(prot_xyz)
    bb = [a for a in allat if a[3] in BB]
    rng = np.random.default_rng(0)
    offs = rng.normal(size=(150, 3))
    offs = offs / np.linalg.norm(offs, axis=1, keepdims=True) * (rng.random((150, 1)) ** (1 / 3)) * 1.2

    def fit(m, x):
        p = x + offs
        A = np.stack([-F.sample(gr, p) for gr in grho] + [F.sample(rho, p)], 1)
        return np.linalg.lstsq(A, F.sample(m, p), rcond=None)[0][:3]

    res = {}
    for a in bb:
        x = np.array(a[5])
        key = (a[0], a[1])
        r = res.setdefault(key, {"resname": a[2], "u": [], "un": [], "b": [], "ca": None})
        r["u"].append([fit(maps[k], x) for k in range(full.K)])
        r["un"].append([[fit(nmaps[(k, b)], x) for b in range(6)] for k in range(full.K)])
        r["b"].append(a[6])
        if a[3] == "CA":
            r["ca"] = x
    rows = []
    for (ch, rs), r in sorted(res.items()):
        u = np.mean(r["u"], 0)                       # (K, 3)
        un = np.mean(r["un"], 0)                     # (K, 6, 3)
        tot2 = float(np.sum(u**2))
        noise2 = float(np.sum(un**2))                # jackknife variance summed over terms and axes
        rows.append({"chain": ch, "resseq": rs, "resname": r["resname"], "b": float(np.mean(r["b"])),
                     "burial": int(len(tree.query_ball_point(r["ca"], 10.0))) if r["ca"] is not None else None,
                     "u": np.round(u, 5).tolist(), "u_noise": np.round(un, 6).tolist(), "ca": np.round(r["ca"], 3).tolist(),
                     "rms": round(float(np.sqrt(tot2)), 5), "noise": round(float(np.sqrt(noise2)), 5),
                     "debiased": round(float(np.sqrt(max(0.0, tot2 - noise2))), 5),
                     "snr": round(float(np.sqrt(tot2 / noise2)), 2)})
    MOUT.mkdir(parents=True, exist_ok=True)
    (MOUT / "motion_map.json").write_text(json.dumps(rows, indent=1))
    snr = np.array([r["snr"] for r in rows]); deb = np.array([r["debiased"] for r in rows])
    bur = np.array([r["burial"] or 0 for r in rows]); bf = np.array([r["b"] for r in rows])
    print(f"residues {len(rows)}; debiased motion median {np.median(deb):.4f} A, max {deb.max():.4f}; "
          f"SNR<1.5: {np.sum(snr < 1.5)}, SNR>3: {np.sum(snr > 3)}")
    print(f"spearman motion~burial {spearmanr(deb, bur)[0]:.2f}, motion~B {spearmanr(deb, bf)[0]:.2f}, "
          f"B~burial {spearmanr(bf, bur)[0]:.2f}")
    for ch in "AB":
        rr = [r for r in rows if r["chain"] == ch]
        still, run = [], []
        for r in rr:
            if r["snr"] < 1.5:
                run.append(r["resseq"])
            else:
                if len(run) >= 4:
                    still.append(f"{run[0]}-{run[-1]}")
                run = []
        if len(run) >= 4:
            still.append(f"{run[0]}-{run[-1]}")
        print(f"chain {ch}: stretches of >=4 residues with SNR<1.5: {still}")
        top = sorted(rr, key=lambda r: -r["snr"])[:12]
        print(f"  most moving: {[(r['resname'] + str(r['resseq']), r['debiased'], r['snr']) for r in top]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
