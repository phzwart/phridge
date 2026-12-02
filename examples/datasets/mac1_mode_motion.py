"""Series terms around the 98-109 stretch of Mac1 as maps and as atomic displacements.

Maps (fine grid, ~0.3 A) of the common mean rho and of each term tau_k = synth(sqrt(psi_k) t_k), i.e. the change
in density for a one-sd change of that coefficient. Locally, a rigid shift u of an atom changes density by
-u . grad rho, so per atom the term map within 1.2 A is fitted as
    tau_k(x) ~ -u . grad rho(x) + c rho(x)
(u: displacement in A per sd of the coefficient; c: relative occupancy/scale change). Uncertainty of u from
the fold jackknife of the basis (terms aligned by Procrustes). Also the combination of the three terms with the
most energy in the stretch (leading eigenvector of the window energy matrix).

    python -m examples.datasets.mac1_mode_motion
"""

from __future__ import annotations

import cctbx  # noqa: F401
from cctbx import maptbx, miller  # noqa: F401
from cctbx.array_family import flex
import iotbx.pdb  # noqa: F401

import json
import sys

import numpy as np
from scipy.ndimage import map_coordinates

from examples.datasets.mac1_ground_state import DMSO_DIR, OUT, REF
from examples.datasets.mac1_re_series import ROUT, _load
from examples.datasets.mac1_series_likelihood import _data

MOUT = OUT / "series" / "mode_motion"
WINDOW = (96, 109)


class FineMaps:
    def __init__(self, M, g):
        from cctbx import crystal

        self.cs = crystal.symmetry(unit_cell=tuple(g["cell"]), space_group_symbol="P 43")
        self.uc = self.cs.unit_cell()
        self.ms = miller.set(self.cs, flex.miller_index([tuple(int(v) for v in h) for h in M["hkl"]]),
                             anomalous_flag=False)
        self.grid = maptbx.crystal_gridding(self.uc, d_min=float(M["dref"].min()), resolution_factor=0.125,
                                            space_group_info=self.cs.space_group_info())
        self.n = np.array(self.grid.n_real())
        self.cellv = np.array(self.uc.parameters()[:3])
        self.step = self.cellv / self.n

    def synth(self, coef):
        mp = self.ms.array(data=flex.complex_double(np.ascontiguousarray(coef))).fft_map(crystal_gridding=self.grid)
        mp.apply_volume_scaling()
        return mp.real_map_unpadded().as_numpy_array()

    def sample(self, m, xyz):
        """Trilinear interpolation at Cartesian points (orthogonal cell)."""
        idx = (np.asarray(xyz) / self.step).T
        return map_coordinates(m, idx, order=1, mode="grid-wrap")

    def grad(self, m):
        return [np.gradient(np.concatenate([m.take([-1], a), m, m.take([0], a)], a), axis=a).take(
            np.arange(1, m.shape[a] + 1), a) / self.step[a] for a in range(3)]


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
    noise = (devs - devs.mean(0)) * jk                       # (6, nr, K)

    rho = F.synth(full.z * root * phase)
    grho = F.grad(rho)
    taus = [F.synth(Tf[:, k] * root * phase) for k in range(full.K)]

    h = iotbx.pdb.input(file_name=str(REF)).construct_hierarchy()
    sel = h.select(h.atom_selection_cache().selection(
        f"(chain A or chain B) and resseq {WINDOW[0]}:{WINDOW[1]} and not element H"))
    atoms = [{"chain": a.parent().parent().parent().id, "resseq": int(a.parent().parent().resseq.strip()),
              "resname": a.parent().resname.strip(), "name": a.name.strip(), "altloc": a.parent().altloc,
              "xyz": list(a.xyz), "b": float(a.b)} for a in sel.atoms()]
    atoms = [a for a in atoms if a["altloc"] in ("", "A")]
    xyz = np.array([a["xyz"] for a in atoms])

    # combination of terms with most energy in the window (both chains), on a fine local point cloud
    rng = np.random.default_rng(0)
    pts = (xyz[:, None, :] + rng.normal(scale=0.8, size=(len(xyz), 30, 3))).reshape(-1, 3)
    Tw = np.stack([F.sample(t, pts) for t in taus], 1)
    E = Tw.T @ Tw
    ev, evec = np.linalg.eigh(E)
    w_loop = evec[:, -1] * np.sign(evec[np.argmax(np.abs(evec[:, -1])), -1])
    loop_share = float(ev[-1] / ev.sum())
    terms = {f"t{k + 1}": taus[k] for k in range(full.K)}
    terms["loop"] = sum(w * t for w, t in zip(w_loop, taus))
    noise_maps = {f"t{k + 1}": [F.synth(noise[b, :, k] * root * phase) for b in range(6)] for k in range(full.K)}
    noise_maps["loop"] = [sum(w * nm[b] for w, nm in zip(w_loop, [noise_maps[f"t{k + 1}"] for k in range(full.K)]))
                          for b in range(6)]

    offs = rng.normal(size=(200, 3))
    offs = offs / np.linalg.norm(offs, axis=1, keepdims=True) * (rng.random((200, 1)) ** (1 / 3)) * 1.2

    def fit_atom(tmap, x):
        p = x + offs
        A = np.stack([-F.sample(gr, p) for gr in grho] + [F.sample(rho, p)], 1)
        y = F.sample(tmap, p)
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        r2 = 1 - np.sum((y - A @ beta) ** 2) / np.sum((y - y.mean()) ** 2)
        return beta, r2

    out = {"window": WINDOW, "loop_weights": w_loop.tolist(), "loop_energy_share": loop_share, "terms": {}}
    MOUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MOUT / "local_maps.npz", rho=rho.astype(np.float32),
                        **{k: v.astype(np.float32) for k, v in terms.items()}, step=F.step, n=F.n)
    for name, tmap in terms.items():
        rows = []
        for a, x in zip(atoms, xyz):
            beta, r2 = fit_atom(tmap, x)
            bn = np.array([fit_atom(nm, x)[0] for nm in noise_maps[name]])
            sd_u = np.sqrt(np.sum(bn[:, :3] ** 2, 0))
            rows.append({**{k: a[k] for k in ("chain", "resseq", "resname", "name", "b")}, "xyz": np.round(x, 3).tolist(),
                         "u": np.round(beta[:3], 4).tolist(), "c": round(float(beta[3]), 4),
                         "u_sd": np.round(sd_u, 4).tolist(), "u_noise": np.round(bn[:, :3], 5).tolist(), "r2": round(float(r2), 3),
                         "snr": round(float(np.linalg.norm(beta[:3]) / np.sqrt(np.sum(sd_u**2) / 3 + 1e-12)), 2)})
        out["terms"][name] = rows
        for ch in "AB":
            rr = [r for r in rows if r["chain"] == ch]
            um = np.array([np.linalg.norm(r["u"]) for r in rr])
            sn = np.array([r["snr"] for r in rr])
            top = sorted(rr, key=lambda r: -r["snr"])[:6]
            print(f"{name} chain {ch}: median |u| {np.median(um):.3f} A, max {um.max():.3f}; median R2 "
                  f"{np.median([r['r2'] for r in rr]):.2f}; atoms SNR>2: {int(np.sum(sn > 2))}/{len(rr)}; top "
                  + ", ".join(f"{r['resname']}{r['resseq']}:{r['name']} |u| {np.linalg.norm(r['u']):.3f} snr {r['snr']}"
                              for r in top))
    # coherence: cosine between displacements of bonded atoms (< 1.7 A), term vs jackknife noise replicates
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
    pairs = np.argwhere((d < 1.7) & (d > 0.1))
    pairs = pairs[pairs[:, 0] < pairs[:, 1]]

    def coh(U):
        a, b = U[pairs[:, 0]], U[pairs[:, 1]]
        return float(np.mean(np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)))
    out["coherence"] = {}
    for name, rows in out["terms"].items():
        c_t = coh(np.array([r["u"] for r in rows]))
        c_n = [coh(np.array([r["u_noise"][b] for r in rows])) for b in range(6)]
        out["coherence"][name] = {"term": round(c_t, 3), "noise": np.round(c_n, 3).tolist()}
        print(f"coherence {name}: term {c_t:.2f}  noise replicates {np.round(c_n, 2)}")
    print("loop combination weights", np.round(w_loop, 3), "energy share", round(loop_share, 3))
    (MOUT / "mode_motion.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
