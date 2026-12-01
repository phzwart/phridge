"""Contoured and 3D views of the twinned omit maps saved by ``twin_omit_figure``.

Crystallographic conventions: each map is contoured in units of its own rms over the unit cell
(sigma). Difference maps at +3 sigma (green) and -3 sigma (red); full maps at 1 and 2 sigma
(blue). The omit truth (Fcalc of the ligand) has no noise, so it is contoured at 30% and 60% of
its peak.

* ``*_contours.png``  line contours on the ligand plane (section averaged +-0.5 A), present model
  atoms within 1.2 A of the plane drawn as sticks;
* ``*_3d.png``        isosurfaces (marching cubes) within ``--carve`` A of the ligand atoms (the usual
  ligand-figure zone, applied identically to every map; the 2D panels are not carved), with the
  ligand as sticks, viewed obliquely onto the ligand plane.

    python -m examples.datasets.twin_omit_views          # 8ak5 AR6
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import crystal

import argparse
import sys
from pathlib import Path

import numpy as np

from examples.datasets.maxent_screen import _interp

DIR = Path(__file__).resolve().parent / "data" / "twin_figure"


def _bonds(xyz: np.ndarray) -> list[tuple[int, int]]:
    out = []
    for i in range(len(xyz)):
        d = np.linalg.norm(xyz[i + 1:] - xyz[i], axis=1)
        out += [(i, i + 1 + j) for j in np.flatnonzero(d < 1.75)]
    return out


def main(argv: list[str] | None = None) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from skimage.measure import marching_cubes

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("pdb_id", nargs="?", default="8ak5")
    p.add_argument("--ligand", default="AR6")
    p.add_argument("--floor", default="0.25")
    p.add_argument("--tag", default="", help="suffix of a shaken/debiased run, e.g. _shake0.3_bresidue_s0")
    p.add_argument("--dir", default=None, help="directory holding <pdb_id>_<ligand><tag>_maps.npz (default data/twin_figure)")
    p.add_argument("--stem", default=None, help="file stem instead of <pdb_id>_<ligand><tag>")
    p.add_argument("--carve", type=float, default=2.5, help="isosurface zone around the ligand atoms (A)")
    p.add_argument("--full-sigma", type=float, default=1.5)
    args = p.parse_args(argv)
    import json as _json

    d_ = Path(args.dir) if args.dir else DIR
    stem = args.stem or f"{args.pdb_id}_{args.ligand}{args.tag}"
    z = np.load(d_ / f"{stem}_maps.npz")
    cs = crystal.symmetry(unit_cell=tuple(z["cell"]), space_group_symbol=str(z["space_group"]))
    xyz = z["ligand_xyz"]
    mxyz, mres = z["model_xyz"], z["model_res"]
    fl = args.floor
    diff_keys = [("truth", "Omit truth (Fcalc)"), ("ls", "Least squares Fo−Fc"), ("stein", "Stein c/R"),
                 ("gm", "Gauss–Markov matched filter (Stein, local B)")]
    full_keys = [("truth_full", "Truth (Fcalc model + ligand)"), ("ls_full", "Least squares 2Fo−Fc"),
                 ("stein_full", "Stein full"), ("gm_full", "σ_A model + Gauss–Markov difference")]
    if "labels" in z.files:
        over = _json.loads(str(z["labels"]))
        diff_keys = [(k, over.get(k, t)) for k, t in diff_keys]
        full_keys = [(k, over.get(k, t)) for k, t in full_keys]
    sig = {k: float(np.std(z[k])) for k, _ in diff_keys + full_keys}

    c0 = xyz.mean(axis=0)
    _, _, vt = np.linalg.svd(xyz - c0)
    e1, e2, nrm = vt
    proj = np.stack([(xyz - c0) @ e1, (xyz - c0) @ e2], 1)
    half = float(np.max(np.abs(proj))) + 3.0
    u = np.linspace(-half, half, 181)
    U, W = np.meshgrid(u, u, indexing="xy")
    pts = c0 + U[..., None] * e1 + W[..., None] * e2

    def section(k):
        acc = np.zeros(U.shape)
        for t in (-0.5, -0.25, 0.0, 0.25, 0.5):
            acc += _interp(z[k], cs, (pts + t * nrm).reshape(-1, 3)).reshape(U.shape)
        return acc / 5

    v = mxyz - c0
    ctx = (np.abs(v @ nrm) < 1.2) & (np.abs(v @ e1) < half) & (np.abs(v @ e2) < half)
    cxy = np.stack([v[ctx] @ e1, v[ctx] @ e2], 1)
    cres = mres[ctx]
    is_w = np.array([r.startswith("HOH") for r in cres])
    lb = _bonds(xyz)

    def context(ax):
        P, R = cxy[~is_w], cres[~is_w]
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                if R[i] == R[j] and np.linalg.norm(P[i] - P[j]) < 1.75:
                    ax.plot(P[[i, j], 0], P[[i, j], 1], color="0.45", lw=1.0)
        ax.scatter(cxy[is_w, 0], cxy[is_w, 1], marker="+", s=14, c="tab:green")
        for i, j in lb:
            ax.plot(proj[[i, j], 0], proj[[i, j], 1], color="k", lw=1.2)

    # ---------------- 2D contours
    fig, axes = plt.subplots(2, 4, figsize=(18, 9.2), constrained_layout=True)
    for ax, (k, t) in zip(axes[0], diff_keys):
        s = section(k)
        if k == "truth":
            lv, lab = [0.3 * s.max(), 0.6 * s.max()], "30/60% of peak"
            ax.contour(U, W, s, levels=lv, colors="tab:green", linewidths=1.0)
        else:
            ax.contour(U, W, s, levels=[3 * sig[k]], colors="tab:green", linewidths=1.1)
            ax.contour(U, W, s, levels=[-3 * sig[k]], colors="tab:red", linewidths=1.1)
            lab = f"±3σ (σ = {sig[k]:.3f} e/Å³)"
        context(ax)
        ax.set_title(f"{t}\n{lab}", fontsize=9)
    for ax, (k, t) in zip(axes[1], full_keys):
        s = section(k)
        if k == "truth_full":
            ax.contour(U, W, s, levels=[0.3 * s.max(), 0.6 * s.max()], colors="tab:blue", linewidths=[0.6, 1.1])
            lab = "30/60% of peak"
        else:
            ax.contour(U, W, s, levels=[1 * sig[k], 2 * sig[k]], colors="tab:blue", linewidths=[0.6, 1.1])
            lab = f"1σ, 2σ (σ = {sig[k]:.3f} e/Å³)"
        context(ax)
        ax.set_title(f"{t}\n{lab}", fontsize=9)
    for ax in axes.ravel():
        ax.set_aspect("equal")
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{stem} omitted (black sticks): σ-contoured sections on the ligand plane, "
                 "±0.5 Å slab; grey = present model, green + = waters", fontsize=10)
    fig.savefig(d_ / f"{stem}_contours.png", dpi=140)
    plt.close(fig)

    # ---------------- 3D isosurfaces in a box around the ligand
    lo, hi = xyz.min(0) - 2.0, xyz.max(0) + 2.0
    step = 0.33
    axes_ = [np.arange(lo[i], hi[i] + step, step) for i in range(3)]
    G = np.stack(np.meshgrid(*axes_, indexing="ij"), -1)
    R = np.stack([e1, e2, nrm])             # rotate into the ligand frame for the view

    from scipy.spatial import cKDTree

    zone = cKDTree(xyz).query(G.reshape(-1, 3))[0].reshape(G.shape[:3]) < args.carve

    def box(k):
        return _interp(z[k], cs, G.reshape(-1, 3)).reshape(G.shape[:3])

    def carved(vol, level, sign=1):
        v = vol.copy()
        v[~zone] = level - sign * 1e3   # outside the zone: on the far side of the level
        return v

    def mesh(ax, vol, level, color, alpha):
        if not (vol.min() < level < vol.max()):
            return 0
        verts, faces, _, _ = marching_cubes(vol, level=level, spacing=(step, step, step))
        verts = (verts + lo - c0) @ R.T
        coll = Poly3DCollection(verts[faces], facecolor=color, edgecolor=color, linewidths=0.15, alpha=alpha)
        ax.add_collection3d(coll)
        return len(faces)

    lig = (xyz - c0) @ R.T
    near_m = np.all((mxyz > lo) & (mxyz < hi), 1)
    mloc = (mxyz[near_m] - c0) @ R.T
    mr = mres[near_m]
    fig = plt.figure(figsize=(18, 9.4), constrained_layout=True)
    for r, keys in enumerate((diff_keys, full_keys)):
        for c, (k, t) in enumerate(keys):
            ax = fig.add_subplot(2, 4, r * 4 + c + 1, projection="3d")
            vol = box(k)
            if k.startswith("truth"):
                lv, lab = 0.3 * vol.max(), "30% of peak"
            else:
                lv = (3 if r == 0 else 1.2) * sig[k]
                lab = f"{'+3' if r == 0 else '1.2'}σ"
            if not k.startswith("truth") and r == 1:
                lv = args.full_sigma * sig[k]
                lab = f"{args.full_sigma:g}σ"
            mesh(ax, carved(vol, lv), lv, "tab:green" if r == 0 else "tab:blue", 0.30)
            if r == 0 and not k.startswith("truth"):
                mesh(ax, -carved(-vol, 3 * sig[k]), -3 * sig[k], "tab:red", 0.30)
                lab += " / −3σ"
            lab += f"; within {args.carve:g} Å of ligand"
            for i, j in lb:
                ax.plot(*lig[[i, j]].T, color="k", lw=1.6)
            P, Rr = mloc, mr
            for i in range(len(P)):
                for j in range(i + 1, len(P)):
                    if Rr[i] == Rr[j] and np.linalg.norm(P[i] - P[j]) < 1.75 and not Rr[i].startswith("HOH"):
                        ax.plot(*P[[i, j]].T, color="0.5", lw=0.8)
            ext_ = np.abs(lig).max() + 2.0
            ax.set_xlim(-ext_, ext_)
            ax.set_ylim(-ext_, ext_)
            ax.set_zlim(-ext_ / 2, ext_ / 2)
            ax.set_box_aspect((2, 2, 1))
            ax.view_init(elev=38, azim=-62)
            ax.set_axis_off()
            ax.set_title(f"{t}\n{lab}", fontsize=9)
    fig.suptitle(f"{stem} omitted: isosurfaces within {args.carve:g} Å of the ligand atoms "
                 f"(same zone for every map); difference maps +3σ green / −3σ red, full maps {args.full_sigma:g}σ blue", fontsize=10)
    fig.savefig(d_ / f"{stem}_3d.png", dpi=130)
    return 0


if __name__ == "__main__":
    sys.exit(main())
