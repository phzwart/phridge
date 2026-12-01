"""Close-up maps of the Mac1 series components over an interior and an edge stretch.

Stretches: the interior stretch is the 7-residue window of chain B with the most protein atoms
within 10 A (no map information used); the edge stretch is the exposed loop given by ``--edge``
(default B98-106). For each stretch and each map (common-mean full map, common-mean difference,
series terms t_1..t_K, variability) the map is sampled on a 0.5 A box around the stretch, carved
to ``--carve`` A of its atoms, and drawn as isosurfaces with the model in sticks.

    python -m examples.datasets.mac1_series_closeups --K 3 --free-scale
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import maptbx, miller  # noqa: F401
import iotbx.pdb  # noqa: F401

import argparse
import json
import sys

import numpy as np

from examples.datasets.mac1_ground_state import OUT, REF
from examples.datasets.twin_omit_views import _bonds

SOUT = OUT / "series"


def main(argv: list[str] | None = None) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cctbx import crystal
    from cctbx.array_family import flex
    from scipy.spatial import cKDTree
    from skimage.measure import marching_cubes

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--free-scale", action="store_true")
    p.add_argument("--explicit", action="store_true")
    p.add_argument("--edge", default="B:98-106")
    p.add_argument("--control", default="A:98-106", help="same loop in the other chain ('' to skip)")
    p.add_argument("--window", type=int, default=7)
    p.add_argument("--carve", type=float, default=2.6)
    p.add_argument("--level", type=float, default=3.0, help="sigma level for difference and series maps")
    p.add_argument("--full-level", type=float, default=1.2)
    a = p.parse_args(argv)
    tag = f"K{a.K}{'_expl' if a.explicit else ('_free' if a.free_scale else '')}"
    f = np.load(SOUT / f"series_{tag}.npz")
    js = json.loads((SOUT / f"series_{tag}.json").read_text())
    V = SOUT / f"views_{tag}" / "closeups"
    V.mkdir(parents=True, exist_ok=True)
    N, K = f["A"].shape
    d, scale, phase = f["d"], f["scale"], f["phase"]

    cs = crystal.symmetry(unit_cell=tuple(f["cell"]), space_group_symbol="P 43")
    uc = cs.unit_cell()
    ms = miller.set(cs, flex.miller_index([tuple(int(x) for x in h) for h in f["hkl"]]), anomalous_flag=False)
    gridding = maptbx.crystal_gridding(uc, d_min=float(d.min()), resolution_factor=1 / 4,
                                       space_group_info=cs.space_group_info())

    def fft(c):
        m = ms.array(data=flex.complex_double(np.ascontiguousarray(c))).fft_map(crystal_gridding=gridding)
        m.apply_volume_scaling()
        return m.real_map_unpadded()

    st = f["stein"]
    maps = {"common mean (full)": fft((st[:, 0] + f["z0"]) * scale * phase),
            "common mean − model": fft(st[:, 0] * scale * phase)}
    for k in range(K):
        maps[f"term {k + 1}"] = fft(st[:, 1 + k] * scale * phase)
    sig = {k_: float(np.std(m.as_numpy_array())) for k_, m in maps.items()}
    var_arr = np.sqrt(sum(maps[f"term {k + 1}"].as_numpy_array() ** 2 for k in range(K)) / N)
    var_mean = float(var_arr.mean())

    # model
    pdb = iotbx.pdb.input(file_name=str(REF))
    hier = pdb.construct_hierarchy()
    hier.remove_alt_confs(always_keep_one_conformer=True)
    hier = hier.select(hier.atom_selection_cache().selection("not water and not element H"))
    atoms = hier.atoms()
    xyz_all = np.array(atoms.extract_xyz())
    info = []
    for ch in hier.only_model().chains():
        for rg in ch.residue_groups():
            for at in rg.atoms():
                info.append((ch.id, rg.resseq_as_int(), rg.atom_groups()[0].resname))
    chain_of = np.array([i[0] for i in info])
    resseq = np.array([i[1] for i in info])
    tree = cKDTree(xyz_all)
    nbr = np.array([len(x) for x in tree.query_ball_point(xyz_all, 10.0)])

    # interior window: chain B, most neighbours per atom (map-blind)
    bres = sorted(set(resseq[chain_of == "B"]))
    burial = {r: nbr[(chain_of == "B") & (resseq == r)].mean() for r in bres}
    best, best_r = -1, None
    for r0 in bres:
        win = [r for r in range(r0, r0 + a.window) if r in burial]
        if len(win) < a.window:
            continue
        b = np.mean([burial[r] for r in win])
        if b > best:
            best, best_r = b, r0
    ech, erng = a.edge.split(":")
    e0, e1 = (int(x) for x in erng.split("-"))
    stretches = {"interior": ("B", best_r, best_r + a.window - 1), "edge": (ech, e0, e1)}
    if a.control:
        cch, crng = a.control.split(":")
        c0_, c1_ = (int(x) for x in crng.split("-"))
        stretches["edge, other chain"] = (cch, c0_, c1_)
    burial_all = {(c_, r): nbr[(chain_of == c_) & (resseq == r)].mean() for c_, r in set(zip(chain_of, resseq))}
    allb = np.array(list(burial.values()))

    def sample(m, pts):
        fr = uc.fractionalize(flex.vec3_double(pts))
        return np.array([m.eight_point_interpolation(x) for x in fr])

    names = list(maps) + ["variability"]
    out = {"tag": tag, "stretches": {}}
    nrow = len(stretches)
    fig = plt.figure(figsize=(3.9 * len(names), 4.3 * nrow))
    for row, (label, (cid, r0, r1)) in enumerate(stretches.items()):
        sel = (chain_of == cid) & (resseq >= r0) & (resseq <= r1)
        sxyz = xyz_all[sel]
        resn = [f"{info[i][2]}{info[i][1]}" for i in np.nonzero(sel)[0]]
        resn = list(dict.fromkeys(resn))
        ctx = tree.query_ball_point(sxyz.mean(0), np.max(np.linalg.norm(sxyz - sxyz.mean(0), axis=1)) + 4.0)
        cxyz = xyz_all[sorted(set(ctx))]
        lo, hi = sxyz.min(0) - a.carve - 1, sxyz.max(0) + a.carve + 1
        step = 0.5
        ax_ = [np.arange(lo[i], hi[i], step) for i in range(3)]
        G = np.stack(np.meshgrid(*ax_, indexing="ij"), -1).reshape(-1, 3)
        shape = tuple(len(x) for x in ax_)
        dist, _ = cKDTree(sxyz).query(G)
        inside = dist <= a.carve
        vals, stats = {}, {}
        at_vals = {}
        for name in maps:
            v = sample(maps[name], G) / sig[name]
            vals[name] = v
            at_vals[name] = sample(maps[name], sxyz) / sig[name]
        vv = np.sqrt(sum(vals[f"term {k + 1}"] ** 2 * sig[f"term {k + 1}"] ** 2 for k in range(K)) / N) / var_mean
        vals["variability"] = vv
        at_vals["variability"] = np.sqrt(sum((at_vals[f"term {k + 1}"] * sig[f"term {k + 1}"]) ** 2
                                             for k in range(K)) / N) / var_mean
        for name in names:
            stats[name] = {"mean_at_atoms": round(float(at_vals[name].mean()), 2),
                           "rms_at_atoms": round(float(np.sqrt(np.mean(at_vals[name] ** 2))), 2),
                           "max_abs_carved": round(float(np.abs(vals[name][inside]).max()), 2)}
        bur = float(np.mean([burial_all[(cid, r)] for r in range(r0, r1 + 1) if (cid, r) in burial_all]))
        out["stretches"][label] = {"chain": cid, "residues": [int(r0), int(r1)], "names": resn,
                                   "neighbours_within_10A_per_atom": round(bur, 1),
                                   "chain_B_burial_percentile": round(float((allb < bur).mean() * 100), 0),
                                   "maps": stats}
        bonds = _bonds(cxyz)
        for col, name in enumerate(names):
            ax = fig.add_subplot(nrow, len(names), row * len(names) + col + 1, projection="3d")
            vol = np.where(inside, vals[name], 0.0).reshape(shape)
            if name == "common mean (full)":
                levels = [(a.full_level, "0.45", 0.30)]
            elif name == "variability":
                levels = [(1.8, "tab:green", 0.45)]
            else:
                levels = [(a.level, "tab:green", 0.55), (-a.level, "tab:red", 0.55)]
            for lev, colr, alpha in levels:
                vol_s = vol if lev > 0 else -vol
                if vol_s.max() <= abs(lev):
                    continue
                verts, faces, _, _ = marching_cubes(vol_s, level=abs(lev), spacing=(step, step, step))
                verts += lo
                ax.plot_trisurf(verts[:, 0], verts[:, 1], faces, verts[:, 2], color=colr, alpha=alpha, lw=0)
            insel = cKDTree(sxyz).query(cxyz)[0] < 0.01
            for i, j in bonds:
                c = "k" if (insel[i] and insel[j]) else "0.7"
                ax.plot(*zip(cxyz[i], cxyz[j]), color=c, lw=1.2 if c == "k" else 0.6)
            ctr = sxyz.mean(0)
            rad = max(np.ptp(sxyz, 0)) / 2 + 2
            ax.set_xlim(ctr[0] - rad, ctr[0] + rad)
            ax.set_ylim(ctr[1] - rad, ctr[1] + rad)
            ax.set_zlim(ctr[2] - rad, ctr[2] + rad)
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(18, 35)
            ax.set_axis_off()
            if name == "common mean (full)":
                lvl = f"{a.full_level}σ"
            elif name == "variability":
                lvl = "1.8× cell mean"
            else:
                lvl = f"±{a.level:g}σ"
            s_ = stats[name]
            ttl = f"{name}  ({lvl})\nat atoms: mean {s_['mean_at_atoms']:+.2f}, rms {s_['rms_at_atoms']:.2f}"
            if name.startswith("term"):
                k = int(name.split()[1])
                ttl = ttl.replace(name, f"{name} ({js['series_variance_fraction'][k - 1]:.0%})")
            ax.set_title(ttl, fontsize=8.5)
        fig.text(0.005, 1 - (row + 0.5) / nrow, f"{label}\n{cid}{r0}–{r1}\n" + " ".join(resn[:4]) + "\n" +
                 " ".join(resn[4:]) + f"\nburial pct {out['stretches'][label]['chain_B_burial_percentile']:.0f}",
                 fontsize=9, va="center")
    fig.suptitle(f"Mac1 ground-state series ({tag}): Stein maps carved within {a.carve} Å of the stretch; "
                 "green +, red −; grey sticks = context", fontsize=11)
    fig.subplots_adjust(left=0.07, right=0.995, wspace=0.02, hspace=0.12)
    fig.savefig(V / "closeups.png", dpi=125, bbox_inches="tight")
    plt.close(fig)
    (V / "closeups.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
