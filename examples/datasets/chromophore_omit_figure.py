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
    _, fw_diff, _ = french_wilson_maps(m)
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

    maps = {"truth": grid(truth), "fw": grid(fwd) / k_abs, "stein": grid(stein) / k_abs}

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

    at = {k: _interp(mp, cs, xyz) for k, mp in maps.items()}
    summary = {"k_abs": round(k_abs, 4), "fw_to_stein_scale": round(scale, 3),
               "mean_height_at_atoms": {k: round(float(v.mean()), 3) for k, v in at.items()},
               "corr_with_truth_in_section": {k: round(float(np.corrcoef(sections[k][near], sections["truth"][near])[0, 1]), 3)
                                               for k in ("fw", "stein", "scaled_diff")},
               "rmse_vs_truth_at_atoms": {k: round(float(np.sqrt(np.mean((at[k] - at["truth"]) ** 2))), 3) for k in ("fw", "stein")},
               "n_atoms": len(xyz), "d_min": round(float(d.min()), 2), "engine": m.info}
    (OUT / "6pry_vrb_summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(json.dumps(summary, indent=1, default=str))

    vmax = float(np.percentile(np.abs(np.concatenate([sections[k].ravel() for k in ("truth", "stein")])), 99.5))
    titles = {"truth": "Omit truth: Fcalc of VRB", "fw": "FW mFo−DFc", "stein": "Stein c/R",
              "scaled_diff": f"Stein − {scale:.2f}×FW"}
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), constrained_layout=True)
    levels = np.linspace(-vmax, vmax, 25)
    for ax, k in zip(axes, ("truth", "fw", "stein", "scaled_diff")):
        im = ax.contourf(U, W, sections[k], levels=levels, cmap="RdBu_r", extend="both")
        ax.contour(U, W, sections[k], levels=[0.3 * vmax, 0.6 * vmax], colors="k", linewidths=0.5)
        ax.scatter(proj[:, 0], proj[:, 1], s=6, c="k")
        ax.set_title(titles[k] + (f"\nmean at atoms {at[k].mean():.2f} e/Å³" if k in at else ""), fontsize=10)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.85, label="e/Å³ (section averaged ±0.5 Å)")
    fig.suptitle(f"6PRY chain B chromophore (VRB, {len(xyz)} atoms), omit, {float(d.min()):.2f} Å, same colour scale", fontsize=11)
    fig.savefig(OUT / "6pry_vrb_omit.png", dpi=150)
    return 0


if __name__ == "__main__":
    sys.exit(main())
