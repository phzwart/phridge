"""Omit maps of the 6PRY chromophore (VRB, chain B): French-Wilson, Stein, and their scaled difference.

The model is the screen's variant ``a`` (alternate conformers stripped, all hets including both VRB
copies removed, waters kept), fitted with the engine (anisotropic Sigma_W, free beta, k_anisotropic
free). Maps are sampled on the least-squares plane of the chromophore, averaged over +-0.5 A
normal to it, and put on e/A^3 by the F_model-to-Fcalc scale.

Panels: the omit truth (Fcalc of VRB alone, same reflections), FW mFo-DFc, Stein c/R, and
Stein - s FW with s the least-squares scale of FW onto Stein inside 2 A of the chromophore atoms,
which shows what Stein changes beyond an overall rescaling.

    python -m examples.datasets.chromophore_omit_figure
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import maptbx, xray  # noqa: F401
import iotbx.pdb  # noqa: F401

import json
import sys
from pathlib import Path

import numpy as np

from examples.datasets.deposited_intensities import fetch
from examples.datasets.maxent_screen import _grid_map, _interp
from examples.datasets.stein_ligand_benchmark import french_wilson_maps

OUT = Path(__file__).resolve().parent / "data" / "chromophore_figure"


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cctbx.array_family import flex

    from examples.datasets.engine_client import engine_fit

    OUT.mkdir(parents=True, exist_ok=True)
    pdb_path, mtz_path = fetch("6pry")
    model_path = Path(__file__).resolve().parent / "data" / "serial_screen_engine" / "6pry_a.pdb"
    h = iotbx.pdb.input(file_name=str(pdb_path)).construct_hierarchy()
    sel = h.atom_selection_cache().selection("chain B and resname VRB and not element H")
    vrb = h.select(sel)
    xyz = np.asarray(vrb.atoms().extract_xyz())
    names = [a.name.strip() for a in vrb.atoms()]

    m, res = engine_fit(model_path, mtz_path, maps={"gauss_markov": False})
    fw_full, fw_diff, _ = french_wilson_maps(m)
    io = m.i_obs
    cs = io.crystal_symmetry()
    d = np.asarray(io.d_spacings().data(), np.float64)
    n = io.size()
    pr = np.asarray(io.match_indices(fw_diff).pairs())
    fwd = np.zeros(n, complex)
    fwd[pr[:, 0]] = np.asarray(fw_diff.data())[pr[:, 1]]
    stein = np.asarray(res["stein_difference"].data(), np.complex128)
    fm = np.asarray(m.f_model.data(), np.complex128)
    xs_model = iotbx.pdb.input(file_name=str(model_path)).xray_structure_simple(crystal_symmetry=cs)
    fc_model = np.asarray(io.structure_factors_from_scatterers(xs_model, algorithm="fft").f_calc().data(), np.complex128)
    hi = d < 6.0
    k_abs = float(np.real(np.vdot(fc_model[hi], fm[hi])) / np.vdot(fc_model[hi], fc_model[hi]).real)
    truth = np.asarray(io.structure_factors_from_scatterers(vrb.extract_xray_structure(crystal_symmetry=cs),
                                                            algorithm="fft").f_calc().data(), np.complex128)

    g_ = maptbx.crystal_gridding(cs.unit_cell(), d_min=float(d.min()), resolution_factor=1 / 4,
                                 space_group_info=cs.space_group_info())
    n_real = g_.n_real()

    def grid(c):
        a = io.customized_copy(data=flex.complex_double(np.ascontiguousarray(c)), sigmas=None, observation_type=None)
        return _grid_map(a, cs, n_real)

    fwf = np.zeros(n, complex)
    prf = np.asarray(io.match_indices(fw_full).pairs())
    fwf[prf[:, 0]] = np.asarray(fw_full.data())[prf[:, 1]]
    stein_full = np.asarray(res["stein_full"].data(), np.complex128)
    # full-map truth: Fcalc of the model plus the chromophore (what a perfect 2mFo-DFc would show)
    truth_full = fc_model + truth
    maps = {"truth": grid(truth), "fw": grid(fwd) / k_abs, "stein": grid(stein) / k_abs,
            "truth_full": grid(truth_full), "fw_full": grid(fwf) / k_abs, "stein_full": grid(stein_full) / k_abs}

    # least-squares plane of the chromophore
    c0 = xyz.mean(axis=0)
    _, _, vt = np.linalg.svd(xyz - c0)
    e1, e2, nrm = vt[0], vt[1], vt[2]
    half = float(np.max(np.abs((xyz - c0) @ np.stack([e1, e2]).T))) + 3.0
    u = np.linspace(-half, half, 161)
    U, W = np.meshgrid(u, u, indexing="xy")
    pts = c0 + U[..., None] * e1 + W[..., None] * e2
    sections = {}
    for k, mp in maps.items():
        acc = np.zeros(U.shape)
        for t in (-0.5, -0.25, 0.0, 0.25, 0.5):
            acc += _interp(mp, cs, (pts + t * nrm).reshape(-1, 3)).reshape(U.shape)
        sections[k] = acc / 5
    # FW scaled onto Stein inside 2 A of the chromophore atoms (in the section)
    from scipy.spatial import cKDTree

    proj = np.stack([(xyz - c0) @ e1, (xyz - c0) @ e2], axis=1)
    near = cKDTree(proj).query(np.stack([U.ravel(), W.ravel()], 1))[0].reshape(U.shape) < 2.0
    f, s_ = sections["fw"][near], sections["stein"][near]
    scale = float(np.dot(f, s_) / np.dot(f, f))
    sections["scaled_diff"] = sections["stein"] - scale * sections["fw"]

    sections["scaled_diff_full"] = sections["stein_full"] - float(
        np.dot(sections["fw_full"][near], sections["stein_full"][near]) / np.dot(sections["fw_full"][near], sections["fw_full"][near])
    ) * sections["fw_full"]
    # present (modelled) atoms within 1.2 A of the section plane and inside the panel
    mh = iotbx.pdb.input(file_name=str(model_path)).construct_hierarchy()
    ctx, ctx_res = [], []
    for a in mh.atoms():
        if a.element.strip() in ("H", "D"):
            continue
        v = np.asarray(a.xyz) - c0
        if abs(v @ nrm) < 1.2 and abs(v @ e1) < half and abs(v @ e2) < half:
            ag = a.parent()
            ctx.append((v @ e1, v @ e2, a.name.strip(), ag.resname.strip(), ag.parent().resseq.strip(), ag.parent().parent().id,
                        ag.resname.strip() == "HOH"))
    ctx_xy = np.array([[c[0], c[1]] for c in ctx]) if ctx else np.zeros((0, 2))
    at = {k: _interp(mp, cs, xyz) for k, mp in maps.items()}
    # present protein atoms within 6 A of the chromophore: density of what the model already has
    from scipy.spatial import cKDTree as _T

    pa = [a for a in mh.atoms() if a.element.strip() not in ("H", "D") and a.parent().resname.strip() != "HOH"]
    pxyz = np.array([a.xyz for a in pa])
    near_p = pxyz[_T(xyz).query(pxyz)[0] < 6.0]
    at_present = {k: _interp(mp, cs, near_p) for k, mp in maps.items()}
    summary = {"k_abs": round(k_abs, 4), "fw_to_stein_scale": round(scale, 3),
               "mean_height_at_atoms": {k: round(float(v.mean()), 3) for k, v in at.items()},
               "corr_with_truth_in_section": {k: round(float(np.corrcoef(sections[k][near], sections["truth"][near])[0, 1]), 3)
                                               for k in ("fw", "stein", "scaled_diff")},
               "rmse_vs_truth_at_atoms": {k: round(float(np.sqrt(np.mean((at[k] - at["truth"]) ** 2))), 3) for k in ("fw", "stein")},
               "n_atoms": len(xyz),
               "present_atoms_within_6A": int(len(near_p)),
               "mean_height_at_present_atoms": {k: round(float(v.mean()), 3) for k, v in at_present.items()},
               "omitted_over_present_full_maps": {k: round(float(at[k].mean() / at_present[k].mean()), 3)
                                                  for k in ("truth_full", "fw_full", "stein_full")}, "d_min": round(float(d.min()), 2), "engine": m.info}
    (OUT / "6pry_vrb_summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(json.dumps(summary, indent=1, default=str))

    def draw_context(ax, labels=False):
        prot = [i for i, c in enumerate(ctx) if not c[6]]
        wat = [i for i, c in enumerate(ctx) if c[6]]
        if prot:
            P = ctx_xy[prot]
            for i in range(len(P)):
                for j in range(i + 1, len(P)):
                    if np.linalg.norm(P[i] - P[j]) < 1.75 and ctx[prot[i]][4] == ctx[prot[j]][4]:
                        ax.plot(P[[i, j], 0], P[[i, j], 1], color="0.35", lw=1.2, zorder=3)
            ax.scatter(P[:, 0], P[:, 1], s=7, c="0.35", zorder=4)
        if wat:
            ax.scatter(ctx_xy[wat, 0], ctx_xy[wat, 1], s=14, marker="+", c="tab:green", zorder=4)
        for i in range(len(proj)):
            for j in range(i + 1, len(proj)):
                if np.linalg.norm(xyz[i] - xyz[j]) < 1.75:
                    ax.plot(proj[[i, j], 0], proj[[i, j], 1], color="k", lw=0.6, ls=":", zorder=3)
        if labels and prot:
            seen = set()
            for i in prot:
                key = (ctx[i][5], ctx[i][4])
                if key in seen or ctx[i][2] != "CA" and any(ctx[k][2] == "CA" and (ctx[k][5], ctx[k][4]) == key for k in prot):
                    continue
                seen.add(key)
                ax.annotate(f"{ctx[i][3]}{ctx[i][4]}", ctx_xy[i], fontsize=6, color="0.2", zorder=5,
                            xytext=(2, 2), textcoords="offset points")

    def panel(ax, data, title, vmax):
        levels = np.linspace(-vmax, vmax, 25)
        im = ax.contourf(U, W, data, levels=levels, cmap="RdBu_r", extend="both")
        ax.contour(U, W, data, levels=[0.3 * vmax, 0.6 * vmax], colors="k", linewidths=0.4)
        ax.set_title(title, fontsize=9)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        return im

    vmax = float(np.percentile(np.abs(np.concatenate([sections[k].ravel() for k in ("truth", "stein")])), 99.5))
    vfull = float(np.percentile(np.abs(np.concatenate([sections[k].ravel() for k in ("truth_full", "stein_full")])), 99.5))
    fig, axes = plt.subplots(2, 4, figsize=(18, 9.4), constrained_layout=True)
    top = [("truth", "Omit truth: Fcalc of VRB"), ("fw", "FW mFo−DFc"), ("stein", "Stein c/R"),
           ("scaled_diff", f"Stein − {scale:.2f}×FW")]
    for ax, (k, t) in zip(axes[0], top):
        im0 = panel(ax, sections[k], t + (f"\nmean at VRB atoms {at[k].mean():.2f} e/Å³" if k in at else ""), vmax)
        draw_context(ax, labels=(k == "truth"))
    sfull = float(np.dot(sections["fw_full"][near], sections["stein_full"][near]) / np.dot(sections["fw_full"][near], sections["fw_full"][near]))
    bottom = [("truth_full", "Truth: Fcalc of model + VRB"), ("fw_full", "FW 2mFo−DFc"), ("stein_full", "Stein full (D·Fmodel + c/R)"),
              ("scaled_diff_full", f"Stein full − {sfull:.2f}×FW full")]
    for ax, (k, t) in zip(axes[1], bottom):
        im1 = panel(ax, sections[k], t + (f"\nmean at VRB atoms {at[k].mean():.2f} e/Å³" if k in at else ""), vfull)
        draw_context(ax)
    fig.colorbar(im0, ax=axes[0], shrink=0.85, label="difference map, e/Å³")
    fig.colorbar(im1, ax=axes[1], shrink=0.85, label="full map, e/Å³")
    fig.suptitle(f"6PRY chain B chromophore (VRB, dotted) omitted; present model atoms within ±1.2 Å of the plane "
                 f"(grey sticks, green + waters); {float(d.min()):.2f} Å; section averaged ±0.5 Å", fontsize=10)
    fig.savefig(OUT / "6pry_vrb_omit_context.png", dpi=140)
    return 0


if __name__ == "__main__":
    sys.exit(main())
