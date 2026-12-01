"""Low-occupancy Mac1 ligand: maps phased from the hit's own model or from a ground-state median model.

The hit's Dimple model was refined against the hit data (no ligand), so its coordinates and B factors
carry the hit data's noise and partly absorb the ligand. The ground-state median model is built from
the 34 DMSO controls only: per atom, the median fractional coordinate and the median B over their
Dimple models (all share one atom list), placed in the hit's cell. It has never seen the hit data.
In both, waters within 2.0 A of a ligand atom are removed (they occupy the site in the apo state).

Truth: Fcalc of the ligand-bound conformer of the deposited ensemble model at its refined occupancy.
Maps (model phases): French-Wilson mFo-DFc / 2mFo-DFc, Stein c/R, and the Gauss-Markov matched
filter on the Stein coefficients (local-B bank), saved for ``twin_omit_views`` style rendering.

    python -m examples.datasets.mac1_lowocc_figure UCSF-P1913 --phasing median
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import maptbx, xray  # noqa: F401
import iotbx.pdb  # noqa: F401
import mmtbx.model  # noqa: F401

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from examples.datasets.maxent_screen import _grid_map, _interp
from examples.datasets.stein_ligand_benchmark import french_wilson_maps

DATA = Path(__file__).resolve().parent / "data"
HITS, DMSO = DATA / "mac1_hits", DATA / "mac1_dmso"
OUT = DATA / "mac1_lowocc"


def median_model(cs_target, exclude_xyz: np.ndarray, out_path: Path) -> Path:
    """Per-atom median (fractional xyz, B) over the DMSO Dimple models, in the target cell."""
    from cctbx.array_family import flex

    paths = sorted(DMSO.glob("UCSF-P*/UCSF-P*_dimple_refined.pdb"))
    ref_h = iotbx.pdb.input(file_name=str(paths[0])).construct_hierarchy()
    ids = [a.id_str() for a in ref_h.atoms()]
    fr, bs = [], []
    for p in paths:
        inp = iotbx.pdb.input(file_name=str(p))
        h = inp.construct_hierarchy()
        if [a.id_str() for a in h.atoms()] != ids:
            continue
        uc = inp.crystal_symmetry().unit_cell()
        fr.append(np.asarray(uc.fractionalize(h.atoms().extract_xyz())))
        bs.append(np.asarray(h.atoms().extract_b()))
    fr_med, b_med = np.median(fr, axis=0), np.median(bs, axis=0)
    xyz = np.asarray(cs_target.unit_cell().orthogonalize(flex.vec3_double([tuple(r) for r in fr_med])))
    h = ref_h.deep_copy()
    h.atoms().set_xyz(flex.vec3_double([tuple(r) for r in xyz]))
    h.atoms().set_b(flex.double(b_med))
    h = _drop_site_waters(h, exclude_xyz)
    h.write_pdb_file(str(out_path), crystal_symmetry=cs_target)
    return out_path, len(fr)


def _drop_site_waters(h, lig_xyz: np.ndarray, cut: float = 2.0):
    from scipy.spatial import cKDTree

    tree = cKDTree(lig_xyz)
    keep = []
    for a in h.atoms():
        rn = a.parent().resname.strip()
        is_w = rn in ("HOH", "WAT", "WWW")
        keep.append(not (is_w and tree.query(a.xyz)[0] < cut))
    from cctbx.array_family import flex

    return h.select(flex.bool(keep))


def main(argv: list[str] | None = None) -> int:
    from cctbx.array_family import flex
    from scipy.spatial import cKDTree

    from phridge.client.intensity.cli import from_files
    from phridge.contrib.intensity_ll.maxent import _expanded_sites, grid_cart

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("hit", nargs="?", default="UCSF-P1913")
    p.add_argument("--phasing", choices=["own", "median"], default="median")
    p.add_argument("--n-shells", type=int, default=20)
    p.add_argument("--ccp4", action="store_true", help="also write the GM and FW maps as CCP4 files (whole cell)")
    args = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    hd = HITS / args.hit
    mtz = hd / f"{args.hit}_original.mtz"
    if not mtz.exists():
        mtz = hd / f"{args.hit}_dimple_refined.mtz"
    own = hd / f"{args.hit}_dimple_refined.pdb"
    ens = next(iter(sorted(hd.glob("*phenix_refined.pdb"))))
    cs = iotbx.pdb.input(file_name=str(own)).crystal_symmetry()

    eh = iotbx.pdb.input(file_name=str(ens)).construct_hierarchy()
    lig_atoms = [a for a in eh.atoms() if a.parent().resname.strip().startswith("L") and a.parent().altloc.strip()
                 and a.element.strip() not in ("H", "D") and a.parent().resname.strip() not in ("LYS", "LEU")]
    lig_xyz = np.array([a.xyz for a in lig_atoms])
    lig_occ = float(np.mean([a.occ for a in lig_atoms]))
    lig_name = lig_atoms[0].parent().resname.strip()
    xs_lig = xray.structure(crystal_symmetry=cs)
    for a in lig_atoms:
        xs_lig.add_scatterer(xray.scatterer(label=a.name, site=cs.unit_cell().fractionalize(a.xyz), u=a.b / (8 * np.pi**2),
                                            occupancy=a.occ, scattering_type=a.element.strip().capitalize()))

    tag = f"{args.hit}_{args.phasing}"
    if args.phasing == "median":
        model_path, n_ctrl = median_model(cs, lig_xyz, OUT / f"{tag}.pdb")
    else:
        h = _drop_site_waters(iotbx.pdb.input(file_name=str(own)).construct_hierarchy(), lig_xyz)
        model_path, n_ctrl = OUT / f"{tag}.pdb", 0
        h.write_pdb_file(str(model_path), crystal_symmetry=cs)
    model = iotbx.pdb.input(file_name=str(model_path)).construct_hierarchy()

    m = from_files(str(model_path), str(mtz), target="intensity", device="cpu", use_bulk_solvent=True)
    m.estimate_sigma_a()
    res = m.compute_all_map_coefficients(gauss_markov=False)
    fw_full, fw_diff, _ = french_wilson_maps(m)
    io = m.i_obs
    n = io.size()
    d = np.asarray(io.d_spacings().data(), np.float64)
    s2 = 1 / d**2

    def onto(a):
        out = np.zeros(n, complex)
        pr = np.asarray(io.match_indices(a).pairs())
        out[pr[:, 0]] = np.asarray(a.data())[pr[:, 1]]
        return out

    fwd, fwf = onto(fw_diff), onto(fw_full)
    stein = np.asarray(res["stein_difference"].data(), np.complex128)
    stein_full = np.asarray(res["stein_full"].data(), np.complex128)
    fm = np.asarray(m.f_model.data(), np.complex128)
    fc_model = np.asarray(io.structure_factors_from_scatterers(model.extract_xray_structure(crystal_symmetry=cs),
                                                               algorithm="fft").f_calc().data(), np.complex128)
    hi = d < 6.0
    k_abs = float(np.real(np.vdot(fc_model[hi], fm[hi])) / np.vdot(fc_model[hi], fc_model[hi]).real)
    fc_lig = np.asarray(io.structure_factors_from_scatterers(xs_lig, algorithm="fft").f_calc().data(), np.complex128)

    g_ = maptbx.crystal_gridding(cs.unit_cell(), d_min=float(d.min()), resolution_factor=1 / 3,
                                 space_group_info=cs.space_group_info())
    n_real = g_.n_real()

    def grid(c):
        return _grid_map(io.customized_copy(data=flex.complex_double(np.ascontiguousarray(c)), sigmas=None,
                                            observation_type=None), cs, n_real)

    from phridge.contrib.intensity_ll.stein import equal_count_shells

    shell = equal_count_shells(s2, args.n_shells)
    sig2 = np.array([np.mean(np.abs(stein[shell == s_]) ** 2) / 2 for s_ in range(args.n_shells)])
    mxyz = np.asarray(model.atoms().extract_xyz())
    mb = np.asarray(model.atoms().extract_b())
    _, idx = cKDTree(_expanded_sites(mxyz, cs)).query(grid_cart(cs, n_real), k=1)
    b_field = mb[idx % len(mxyz)].reshape(n_real)
    b_bank = np.unique(np.round(np.quantile(mb, np.linspace(0, 1, 7)), 1))
    gm_h = np.zeros(n_real)
    for bi, B in enumerate(b_bank):
        a = np.exp(-(B + 8.0) * s2 / 4)
        wgt = a / sig2[shell]
        gm_h += np.interp(b_field, b_bank, np.eye(len(b_bank))[bi]) * grid(float(a.sum()) / float((a * wgt).sum()) * wgt * stein)
    maps = {"truth": grid(fc_lig), "ls": grid(fwd) / k_abs, "stein": grid(stein) / k_abs, "gm": gm_h / k_abs,
            "truth_full": grid(fc_model + fc_lig), "ls_full": grid(fwf) / k_abs, "stein_full": grid(stein_full) / k_abs}
    maps["gm_full"] = maps["stein_full"] - maps["stein"] + maps["gm"]

    # read-outs: z at the ligand atoms (sigma over the cell), background blobs away from the model
    from scipy import ndimage

    from phridge.contrib.intensity_ll.maxent import distance_to_sites

    bg = distance_to_sites(mxyz, cs, n_real) > 2.5
    bg &= distance_to_sites(lig_xyz, cs, n_real) > 2.5
    stats = {}
    for k in ("ls", "stein", "gm"):
        zz = maps[k] / maps[k].std()
        stats[k] = {"ligand_mean_z": round(float(_interp(zz, cs, lig_xyz).mean()), 2),
                    "ligand_frac_above_3": round(float(np.mean(_interp(zz, cs, lig_xyz) > 3)), 2),
                    "bg_blobs_above_3": int(ndimage.label((zz > 3) & bg, structure=np.ones((3, 3, 3)))[1]),
                    "bg_blobs_below_-3": int(ndimage.label((zz < -3) & bg, structure=np.ones((3, 3, 3)))[1]),
                    "height_at_ligand_e_A3": round(float(_interp(maps[k], cs, lig_xyz).mean()), 3)}
    stats["truth_height_at_ligand"] = round(float(_interp(maps["truth"], cs, lig_xyz).mean()), 3)
    summary = {"hit": args.hit, "phasing": args.phasing, "n_controls_in_median": n_ctrl, "ligand": lig_name,
               "ligand_occupancy": round(lig_occ, 3), "n_ligand_atoms": len(lig_xyz), "d_min": round(float(d.min()), 2),
               "sigma_a_mean": round(float(np.mean(m.sigma_a_per_refl)), 3), "k_abs": round(k_abs, 4), "maps": stats}
    (OUT / f"{tag}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    if args.ccp4:
        from iotbx import ccp4_map as _ccp4

        for k, title in (("gm", "GM matched filter, Stein difference, local-B bank"), ("gm_full", "sigma_A model + GM difference"),
                         ("ls", "French-Wilson mFo-DFc"), ("ls_full", "French-Wilson 2mFo-DFc")):
            fl = flex.double(np.ascontiguousarray(maps[k].astype(np.float64)))
            fl.reshape(flex.grid(tuple(int(x) for x in n_real)))
            _ccp4.write_ccp4_map(file_name=str(OUT / f"{tag}_{k}.ccp4"), unit_cell=cs.unit_cell(),
                                          space_group=cs.space_group(), map_data=fl,
                                          labels=flex.std_string([f"{args.hit} {title} ({args.phasing} phasing)"]))
    labels = {"ls": "French–Wilson mFo−DFc", "ls_full": "French–Wilson 2mFo−DFc",
              "truth": f"Omit truth: Fcalc of {lig_name} at occ {lig_occ:.2f}", "truth_full": "Truth: Fcalc model + ligand"}
    np.savez_compressed(OUT / f"{tag}_maps.npz", cell=np.array(cs.unit_cell().parameters()), space_group=str(cs.space_group_info()),
                        n_real=np.array(n_real), ligand_xyz=lig_xyz, model_xyz=mxyz,
                        model_res=np.array([f"{a.parent().resname.strip()}{a.parent().parent().resseq.strip()}" for a in model.atoms()]),
                        labels=json.dumps(labels), **{k: v.astype(np.float32) for k, v in maps.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
