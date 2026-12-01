"""Montage of Gauss-Markov difference maps for every Mac1 hit (ground-state median phasing).

Reads ``data/mac1_lowocc/<hit>_median_maps.npz`` written by ``mac1_lowocc_figure`` and draws, per
hit, the GM difference isosurface at +3 sigma (green) and -3 sigma (red) within 2.5 A of the ligand
atoms, with the ligand as sticks, in the ligand's own frame; panels sorted by refined occupancy.

    python -m examples.datasets.mac1_gm_montage
"""

from __future__ import annotations

import cctbx  # noqa: F401
from cctbx import crystal

import json
import sys
from pathlib import Path

import numpy as np

from examples.datasets.maxent_screen import _interp

DIR = Path(__file__).resolve().parent / "data" / "mac1_lowocc"


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes

    hits = []
    for f in sorted(DIR.glob("UCSF-P*_median_summary.json")):
        s = json.loads(f.read_text())
        hits.append((s["ligand_occupancy"], s))
    hits.sort(key=lambda t: t[0])
    ncol = 4
    nrow = int(np.ceil(len(hits) / ncol))
    fig = plt.figure(figsize=(4.4 * ncol, 4.2 * nrow), constrained_layout=True)
    for i, (occ, s) in enumerate(hits):
        z = np.load(DIR / f"{s['hit']}_median_maps.npz")
        cs = crystal.symmetry(unit_cell=tuple(z["cell"]), space_group_symbol=str(z["space_group"]))
        xyz = z["ligand_xyz"]
        gm = z["gm"]
        sig = float(np.std(gm))
        c0 = xyz.mean(0)
        _, _, vt = np.linalg.svd(xyz - c0)
        lo, hi = xyz.min(0) - 2.0, xyz.max(0) + 2.0
        step = 0.3
        ax_ = [np.arange(lo[k], hi[k] + step, step) for k in range(3)]
        G = np.stack(np.meshgrid(*ax_, indexing="ij"), -1)
        vol = _interp(gm, cs, G.reshape(-1, 3)).reshape(G.shape[:3]) / sig
        zone = cKDTree(xyz).query(G.reshape(-1, 3))[0].reshape(G.shape[:3]) < 2.5
        ax = fig.add_subplot(nrow, ncol, i + 1, projection="3d")
        for level, color in ((3.0, "tab:green"), (-3.0, "tab:red")):
            v = np.where(zone, vol, -1e3 if level > 0 else 1e3)
            if v.min() < level < v.max():
                verts, faces, _, _ = marching_cubes(v, level=level, spacing=(step, step, step))
                verts = (verts + lo - c0) @ vt.T
                ax.add_collection3d(Poly3DCollection(verts[faces], facecolor=color, edgecolor=color, linewidths=0.1, alpha=0.3))
        lig = (xyz - c0) @ vt.T
        for a in range(len(lig)):
            for b in range(a + 1, len(lig)):
                if np.linalg.norm(xyz[a] - xyz[b]) < 1.75:
                    ax.plot(*lig[[a, b]].T, color="k", lw=1.4)
        e = np.abs(lig).max() + 1.5
        ax.set_xlim(-e, e)
        ax.set_ylim(-e, e)
        ax.set_zlim(-e / 2, e / 2)
        ax.set_box_aspect((2, 2, 1))
        ax.view_init(elev=40, azim=-60)
        ax.set_axis_off()
        g = s["maps"]["gm"]
        ax.set_title(f"{s['hit']}  occ {occ:.2f}\nGM z {g['ligand_mean_z']:.1f}, {100 * g['ligand_frac_above_3']:.0f}% atoms > 3σ; "
                     f"height {g['height_at_ligand_e_A3']:.2f} / truth {s['maps']['truth_height_at_ligand']:.2f}", fontsize=8)
    fig.suptitle("Mac1 hits: Gauss–Markov difference maps (ground-state median model phasing), +3σ green / −3σ red, "
                 "within 2.5 Å of the ligand; sorted by refined occupancy", fontsize=10)
    fig.savefig(DIR / "mac1_gm_montage.png", dpi=130)
    return 0


if __name__ == "__main__":
    sys.exit(main())
