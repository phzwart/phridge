"""Geometry-preserving version of the 3D motion: fit the per-atom shifts with torsion changes plus a rigid body.

The per-atom shifts u (mac1_motion_3d_data) are independent fits, so drawn exaggerated they stretch bonds.
Here each segment (96-104 and 128-133 of chain A) moves by a rigid body (6) plus backbone phi/psi (no phi for
Pro) and side-chain chi1/chi2 changes; the first-order Jacobian is built numerically and the shifts are fitted
by ridge least squares. Frames apply the fitted changes exactly (rotations about bonds), so bond lengths and
angles stay as in the model at any exaggeration.

    python -m examples.datasets.mac1_motion_torsion <data.json>
"""

from __future__ import annotations

import json
import sys

import numpy as np

BB = ("N", "CA", "C", "O")
SEGMENTS = [(96, 104), (128, 133)]


def rot(axis_p, axis_q, theta, X):
    k = (axis_q - axis_p) / np.linalg.norm(axis_q - axis_p)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * K @ K
    return (X - axis_p) @ R.T + axis_p


def dofs(atoms):
    """List of (axis atom i, axis atom j, moving indices) in N-to-C order for one segment."""
    idx = {(a["resseq"], a["name"]): i for i, a in enumerate(atoms)}
    res = sorted({a["resseq"] for a in atoms})
    out = []
    for r in res:
        own = [i for i, a in enumerate(atoms) if a["resseq"] == r]
        down = [i for i, a in enumerate(atoms) if a["resseq"] > r]
        side = [i for i in own if atoms[i]["name"] not in BB]
        if atoms[own[0]]["resname"] != "PRO" and (r, "N") in idx and (r, "CA") in idx:
            mov = [i for i in own if atoms[i]["name"] not in ("N", "CA")] + down
            out.append(("phi", r, idx[(r, "N")], idx[(r, "CA")], mov))
        if (r, "CA") in idx and (r, "C") in idx:
            out.append(("psi", r, idx[(r, "CA")], idx[(r, "C")], [idx[(r, "O")]] + down))
        if (r, "CB") in idx and atoms[own[0]]["resname"] != "PRO":
            X = np.array([atoms[i]["xyz"] for i in side])
            names = [atoms[i]["name"] for i in side]
            beyond_cb = [i for i in side if atoms[i]["name"] != "CB"]
            if beyond_cb:
                out.append(("chi1", r, idx[(r, "CA")], idx[(r, "CB")], beyond_cb))
                cb = np.array(atoms[idx[(r, "CB")]]["xyz"])
                gam = [i for i in beyond_cb if np.linalg.norm(np.array(atoms[i]["xyz"]) - cb) < 1.9]
                g = gam[0] if gam else None
                if g is not None:
                    gx = np.array(atoms[g]["xyz"])
                    rest = [i for i in beyond_cb if i not in gam]
                    if rest:
                        out.append(("chi2", r, idx[(r, "CB")], g, rest))
            del X, names
    return out


def apply(X, D, theta, rigid, c):
    Y = X.copy()
    for (kind, r, i, j, mov), th in zip(D, theta):
        if th != 0.0 and mov:
            Y[mov] = rot(Y[i], Y[j], th, Y[mov])
    t, w = rigid[:3], rigid[3:]
    ang = np.linalg.norm(w)
    if ang > 0:
        Y = rot(c, c + w / ang, ang, Y)
    return Y + t


def fit_segment(atoms, lam=0.05):
    X = np.array([a["xyz"] for a in atoms])
    U = np.array([a["u"] for a in atoms])
    c = X.mean(0)
    D = dofs(atoms)
    eps = 1e-4
    cols = []
    for k in range(len(D)):
        th = np.zeros(len(D)); th[k] = eps
        cols.append(((apply(X, D, th, np.zeros(6), c) - X) / eps).ravel())
    for k in range(6):
        rb = np.zeros(6); rb[k] = eps
        cols.append(((apply(X, D, np.zeros(len(D)), rb, c) - X) / eps).ravel())
    J = np.stack(cols, 1)
    b = U.ravel()
    reg = np.r_[np.full(len(D), lam), np.zeros(6)]
    p = np.linalg.solve(J.T @ J + np.diag(reg), J.T @ b)
    r2 = 1 - np.sum((b - J @ p) ** 2) / np.sum(b**2)
    return X, c, D, p[: len(D)], p[len(D):], float(r2), (J @ p).reshape(-1, 3)


def main(path):
    d = json.loads(open(path).read())
    atoms = d["atoms"]
    exags = [50, 100, 200, 400]
    nfr = 24
    frames = {str(e): [[None] * len(atoms) for _ in range(nfr)] for e in exags}
    fitted = [None] * len(atoms)
    report = {}
    for lo, hi in SEGMENTS:
        ii = [i for i, a in enumerate(atoms) if lo <= a["resseq"] <= hi]
        seg = [atoms[i] for i in ii]
        X, c, D, th, rb, r2, uf = fit_segment(seg)
        report[f"{lo}-{hi}"] = {"r2": round(r2, 3), "n_dof": len(D) + 6,
                                "torsions_deg_per_sd": {f"{k}{r}": round(float(np.degrees(t)), 4)
                                                        for (k, r, *_), t in zip(D, th)},
                                "rigid_translation_A_per_sd": np.round(rb[:3], 5).tolist(),
                                "rigid_rotation_deg_per_sd": round(float(np.degrees(np.linalg.norm(rb[3:]))), 4)}
        for n, i in enumerate(ii):
            fitted[i] = np.round(uf[n], 6).tolist()
        for e in exags:
            for f in range(nfr):
                s = 2 * e * np.sin(2 * np.pi * f / nfr)            # -2 .. +2 sd, exaggerated
                Y = apply(X, D, th * s, rb * s, c)
                for n, i in enumerate(ii):
                    frames[str(e)][f][i] = np.round(Y[n], 3).tolist()
    # geometry check at the largest exaggeration: bonded distances
    X0 = np.array([a["xyz"] for a in atoms])
    dd = np.linalg.norm(X0[:, None] - X0[None], axis=2)
    bonds = np.argwhere((dd < 1.9) & (dd > 0.1))
    worst = 0.0
    for f in range(nfr):
        Y = np.array(frames["400"][f])
        worst = max(worst, float(np.max(np.abs(np.linalg.norm(Y[bonds[:, 0]] - Y[bonds[:, 1]], axis=1) - dd[bonds[:, 0], bonds[:, 1]]))))
    d["torsion_model"] = {"segments": report, "exaggerations": exags, "frames": frames, "u_fitted": fitted,
                          "max_bond_change_at_x400_A": round(worst, 4)}
    open(path, "w").write(json.dumps(d, separators=(",", ":")))
    print(json.dumps({k: {kk: v[kk] for kk in ("r2", "n_dof", "rigid_rotation_deg_per_sd")} for k, v in report.items()}),
          "max bond change at x400:", round(worst, 4))
    big = sorted(((abs(v), k, seg) for seg, rep in report.items() for k, v in rep["torsions_deg_per_sd"].items()),
                 reverse=True)[:10]
    print("largest torsion changes (deg per sd):", [(k, round(v, 3)) for v, k, _ in big])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
