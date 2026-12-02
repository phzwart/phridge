"""Data for the 3D view of term 1 on chain A residues 99-101 (with the Ile131 loop it hydrogen-bonds to).

Writes JSON: atoms (context 96-104 and 128-133, focus 99-101) with per-atom displacement u (A per sd of
the term-1 coefficient) and jackknife SNR, a rigid-body fit of the focus displacements, and a small cube of
the term-1 density change around the focus for isosurfaces.

    python -m examples.datasets.mac1_motion_3d_data
"""

from __future__ import annotations

import cctbx  # noqa: F401
from cctbx import maptbx, miller  # noqa: F401
import iotbx.pdb  # noqa: F401

import json
import sys

import numpy as np

from examples.datasets.mac1_ground_state import DMSO_DIR, OUT, REF
from examples.datasets.mac1_mode_motion import FineMaps
from examples.datasets.mac1_re_series import ROUT, _load
from examples.datasets.mac1_series_likelihood import _data

MOUT = OUT / "series" / "mode_motion"
TERM, CHAIN, FOCUS = 0, "A", (99, 101)
CONTEXT = [(96, 104), (128, 133)]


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
    tau = F.synth(Tf[:, TERM] * root * phase)
    nmaps = [F.synth(noise[b, :, TERM] * root * phase) for b in range(6)]

    h = iotbx.pdb.input(file_name=str(REF)).construct_hierarchy()
    atoms = []
    for a in h.atoms():
        rg = a.parent().parent()
        ch, rs = rg.parent().id, int(rg.resseq.strip())
        if ch != CHAIN or a.element.strip() == "H" or a.parent().altloc not in ("", "A"):
            continue
        if not any(lo <= rs <= hi for lo, hi in CONTEXT):
            continue
        atoms.append({"resseq": rs, "resname": a.parent().resname.strip(), "name": a.name.strip(),
                      "element": a.element.strip(), "xyz": list(a.xyz), "b": round(float(a.b), 1)})
    rng = np.random.default_rng(0)
    offs = rng.normal(size=(200, 3))
    offs = offs / np.linalg.norm(offs, axis=1, keepdims=True) * (rng.random((200, 1)) ** (1 / 3)) * 1.2

    def fit(m, x):
        p = x + offs
        A = np.stack([-F.sample(gr, p) for gr in grho] + [F.sample(rho, p)], 1)
        return np.linalg.lstsq(A, F.sample(m, p), rcond=None)[0][:3]

    for a in atoms:
        x = np.array(a["xyz"])
        u = fit(tau, x)
        un = np.array([fit(m, x) for m in nmaps])
        sd = np.sqrt(np.sum(un**2, 0))
        a["u"] = np.round(u, 5).tolist()
        a["snr"] = round(float(np.linalg.norm(u) / np.sqrt(np.sum(sd**2) / 3)), 2)

    foc = [a for a in atoms if FOCUS[0] <= a["resseq"] <= FOCUS[1]]
    X = np.array([a["xyz"] for a in foc]); Uu = np.array([a["u"] for a in foc]); c = X.mean(0)
    A, b = [], []
    for x, u in zip(X - c, Uu):
        sk = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
        A.append(np.hstack([np.eye(3), -sk])); b.append(u)
    A, b = np.vstack(A), np.concatenate(b)
    p, *_ = np.linalg.lstsq(A, b, rcond=None)
    r2 = 1 - np.sum((b - A @ p) ** 2) / np.sum(b**2)
    t, w = p[:3], p[3:]
    ca = {a["resseq"]: np.array(a["xyz"]) for a in foc if a["name"] == "CA"}
    chain_dir = ca[FOCUS[1]] - ca[FOCUS[0]]
    cosax = abs(np.dot(w, chain_dir) / (np.linalg.norm(w) * np.linalg.norm(chain_dir)))
    # point on the rotation axis closest to the centroid: c + (w x t)/|w|^2 (screw decomposition)
    axis_pt = c + np.cross(w, t) / np.dot(w, w)
    t_par = np.dot(t, w) / np.linalg.norm(w)
    rigid = {"r2": round(float(r2), 3), "translation_A": np.round(t, 5).tolist(),
             "rotation_deg_per_sd": round(float(np.degrees(np.linalg.norm(w))), 4),
             "axis_dir": np.round(w / np.linalg.norm(w), 3).tolist(), "axis_point": np.round(axis_pt, 2).tolist(),
             "axis_distance_from_centroid_A": round(float(np.linalg.norm(axis_pt - c)), 2),
             "slide_along_axis_A": round(float(t_par), 5),
             "axis_vs_CA99_CA101_cos": round(float(cosax), 2), "centroid": np.round(c, 2).tolist()}
    # H-bond partners between focus and the 128-133 loop (N/O within 3.4 A)
    hb = []
    for a in foc:
        for o in atoms:
            if 128 <= o["resseq"] <= 133 and a["element"] in "NO" and o["element"] in "NO":
                d = float(np.linalg.norm(np.array(a["xyz"]) - np.array(o["xyz"])))
                if d < 3.4:
                    hb.append({"a": f"{a['resname']}{a['resseq']}:{a['name']}", "b": f"{o['resname']}{o['resseq']}:{o['name']}",
                               "d": round(d, 2), "u_a": a["u"], "u_b": o["u"]})
    # cube around the focus
    lo = X.min(0) - 4.0
    n = np.ceil((X.max(0) + 4.0 - lo) / 0.4).astype(int)
    gx, gy, gz = [lo[i] + 0.4 * np.arange(n[i]) for i in range(3)]
    G = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
    vals = F.sample(tau, G)
    rvals = F.sample(rho, G)
    out = {"term": TERM + 1, "chain": CHAIN, "focus": FOCUS, "atoms": atoms, "rigid": rigid, "hbonds": hb,
           "cube": {"origin": lo.tolist(), "step": 0.4, "n": n.tolist(),
                    "tau": np.round(vals, 6).tolist(), "rho": np.round(rvals, 5).tolist(),
                    "tau_sd": float(np.std(vals)), "rho_sd": float(np.std(rvals))}}
    (MOUT / "motion_3d.json").write_text(json.dumps(out))
    print(json.dumps(rigid, indent=1))
    print("hbonds", [(x["a"], x["b"], x["d"]) for x in hb])
    print("focus atoms", len(foc), "median |u|", np.median(np.linalg.norm(Uu, axis=1)),
          "SNR median", np.median([a["snr"] for a in foc]))
    ctx = [a for a in atoms if 128 <= a["resseq"] <= 133]
    print("ile131 loop median |u|", np.median([np.linalg.norm(a["u"]) for a in ctx]), "snr",
          np.median([a["snr"] for a in ctx]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
