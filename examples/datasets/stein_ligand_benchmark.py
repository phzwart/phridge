"""Ligand screen: Stein-corrected maps versus French–Wilson 2mFo-DFc on deposited intensities.

Benchmark design: the deposited model is taken as is, ligands are always removed,
waters are either removed or kept, sigma_A is fitted against the intensities and
maps are made with no refinement. Bulk solvent is fitted once per model, with the
mask built from the stripped model, and the same k_sol / B_sol, scale and sigma_A
feed every map, so only the coefficients differ.

Maps (one sigma_A, one F_model):

* ``fw``         classic 2mFo-DFc (centric mFo) and mFo-DFc, Fo from French–Wilson
* ``posterior``  2<Fm> - DFc and <Fm> - DFc from the intensity posterior (Tweedie, no Stein)
* ``stein``      D Fc + c / R_shell and c / R_shell
* ``gm_meas``    Gauss–Markov: template * (D Fc + beta c / (N Lambda)), N = measurement noise
* ``gm_resid``   the same with N the regression residual (noise plus nonlinear response)

The Gauss–Markov coefficients are a matched filter against the average-atom
template sqrt(Sigma). Filtering alone raises peak/rms, so every other family is
also read through the same template (``*_t``), and contrast comparisons are made
between template-filtered maps only.

Density is read at the probe atoms and at protein atoms within 8 A of them. Per map,

    full_ratio  = full(probe) / full(protein)
    diff_ratio  = diff(probe) / full(protein)
    diff_rms    = rms(diff map) / full(protein)     (noise level of the difference map)

For entries with a ligand, ``recovery`` divides by the same probe/protein ratio in an
Fcalc map of the complete deposited model, so 1.0 means the ligand returns at the
height the deposited model gives it. The apo control (3ks3) is probed at the ligand
positions of 3hs4 and 3d92 (same crystal form and frame); its ratios show what the
empty active site looks like in each map.

    python -m examples.datasets.stein_ligand_benchmark            # full screen
    python -m examples.datasets.stein_ligand_benchmark 3hs4 --waters removed
    python -m examples.datasets.stein_ligand_benchmark --client engine   # IntensityFModel nuisance fit

``--client model`` (default) is the isotropic ``IntensityModel`` (per-bin Sigma_W and sigma_A,
overall k plus bulk solvent). ``--client engine`` fits the nuisances with ``IntensityFModel``:
anisotropic Sigma_W, free beta, ``k_anisotropic`` free (``PHRIDGE_MODEL_ANISOTROPY=scale``),
NLL bulk solvent; the maps come from the same ``ml_i_maps`` op.
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import french_wilson, maptbx, miller, xray  # noqa: F401
import iotbx.pdb  # noqa: F401
import mmtbx.model  # noqa: F401
from libtbx.utils import null_out

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from examples.datasets.deposited_intensities import fetch

# entry -> list of (probe label, source entry, residue names)
PROBES = {
    "3hs4": [("AZM", "3hs4", ["AZM"])],
    "3d92": [("CO2", "3d92", ["CO2"])],
    "3ks3": [("AZM site", "3hs4", ["AZM"]), ("CO2 site", "3d92", ["CO2"])],
}
LIGANDS = {"AZM", "CO2", "GOL", "EDO", "SO4", "DMS"}
NOT_H = "not (element H or element D)"


def _sel(h, expr):
    return h.atom_selection_cache().selection(expr)


def _probe_xyz(source: str, resnames: list[str]) -> np.ndarray:
    h = iotbx.pdb.input(file_name=str(fetch(source)[0])).construct_hierarchy()
    s = _sel(h, f"({' or '.join(f'resname {r}' for r in resnames)}) and {NOT_H}")
    return np.asarray(h.select(s).atoms().extract_xyz())


def _strip(pdb_path: Path, keep_waters: bool, out_path: Path):
    pdb_inp = iotbx.pdb.input(file_name=str(pdb_path))
    h = pdb_inp.construct_hierarchy()
    cs = pdb_inp.crystal_symmetry()
    remove = sorted(LIGANDS | (set() if keep_waters else {"HOH"}))
    keep = _sel(h, f"not ({' or '.join(f'resname {r}' for r in remove)}) and {NOT_H}")
    h.select(keep).write_pdb_file(str(out_path), crystal_symmetry=cs)
    prot = np.asarray(h.select(_sel(h, f"protein and {NOT_H}")).atoms().extract_xyz())
    return cs, prot, pdb_inp.xray_structure_simple(crystal_symmetry=cs)


def _near(prot: np.ndarray, probe: np.ndarray, r: float = 8.0) -> np.ndarray:
    d = np.min(np.linalg.norm(prot[:, None, :] - probe[None, :, :], axis=2), axis=1)
    return prot[d < r]


def _map(coeffs):
    fft = coeffs.fft_map(resolution_factor=0.25)
    fft.apply_volume_scaling()
    return fft.real_map_unpadded()


def _at(m, cs, xyz: np.ndarray) -> float:
    uc = cs.unit_cell()
    return float(np.mean([maptbx.eight_point_interpolation(m, uc.fractionalize(tuple(p))) for p in xyz]))


def _rms(m) -> float:
    a = m.as_numpy_array()
    return float(np.sqrt(np.mean((a - a.mean()) ** 2)))


def french_wilson_maps(model) -> tuple:
    """Classic sigma_A-weighted maps from French–Wilson amplitudes on the model's F_model.

    Acentric 2mFo - DFc, centric mFo; difference mFo - DFc. m is the Rice / Woolfson
    figure of merit at the French–Wilson amplitude; D|Fc| = sigma_A |F_model| in the
    normalisation the intensity target uses. Reflections rejected by French–Wilson get
    zero coefficients.
    """
    from cctbx.array_family import flex

    from phridge.client.intensity.math_utils import _fom_rice_woolfson

    i_obs = model.i_obs
    f_fw = french_wilson.french_wilson_scale(miller_array=i_obs, log=null_out())
    match = i_obs.match_indices(f_fw)
    pairs = np.asarray(match.pairs())
    fo = np.zeros(i_obs.size())
    have = np.zeros(i_obs.size(), dtype=bool)
    fo[pairs[:, 0]] = np.asarray(f_fw.data())[pairs[:, 1]]
    have[pairs[:, 0]] = True

    fmod = np.asarray(model.f_model.data(), dtype=np.complex128)
    sa = np.asarray(model.sigma_a_per_refl, dtype=np.float64)
    sw = np.asarray(model.mean_i_per_refl, dtype=np.float64)
    eps = np.asarray(i_obs.epsilons().data().as_double(), dtype=np.float64)
    cen = np.asarray(i_obs.centric_flags().data(), dtype=bool)
    scale = np.sqrt(np.maximum(eps * sw, 1e-12))
    m = _fom_rice_woolfson(np.abs(fmod) / scale, sa, (fo / scale) ** 2, cen)
    ph = fmod / np.maximum(np.abs(fmod), 1e-300)
    dfc = sa * np.abs(fmod)
    full = np.where(cen, m * fo, 2 * m * fo - dfc) * ph
    diff = (m * fo - dfc) * ph
    full[~have] = 0
    diff[~have] = 0

    def _arr(c):
        return i_obs.customized_copy(data=flex.complex_double(np.ascontiguousarray(c)), sigmas=None,
                                     observation_type=None)

    return _arr(full), _arr(diff), int((~have).sum())


class _EngineModel:
    """The attributes :func:`french_wilson_maps` reads, taken from a fitted IntensityFModel."""

    def __init__(self, i_obs, f_model, sigma_a, sigma_w):
        self.i_obs = i_obs
        self.f_model = f_model
        self.sigma_a_per_refl = sigma_a
        self.mean_i_per_refl = sigma_w


def _engine_results(stripped: Path, mtz_path: Path) -> tuple:
    """Nuisance fit and map coefficients from the IntensityFModel engine."""
    from cctbx.array_family import flex
    from iotbx.reflection_file_reader import any_reflection_file
    import mmtbx.bulk_solvent.bulk_solvent_and_scaling as bss

    from phridge.client.intensity.engine import MAPS_OP_NAME, IntensityFModel

    arrays = {a.info().label_string(): a for a in any_reflection_file(str(mtz_path)).as_miller_arrays()}
    i_obs, free = arrays["IOBS,SIGIOBS"].common_sets(arrays["FreeR_flag"])
    flags = free.customized_copy(data=free.data() == 1)
    xrs = iotbx.pdb.input(file_name=str(stripped)).xray_structure_simple(crystal_symmetry=i_obs.crystal_symmetry())
    eng = IntensityFModel(i_obs, xrs, flags, memory=True)
    eng.update_all_scales(params=bss.master_params.extract(), log=null_out())
    nll = eng.nll_point()
    io = eng._i_obs
    fc = eng._likelihood_f_calc()
    kw = eng._common_eval_kwargs()
    kw["target"] = eng.target_spec
    kw["d_spacings"] = np.asarray(io.d_spacings().data(), np.float64)

    def _np_of(v):
        return np.asarray(v.data() if hasattr(v, "data") and callable(v.data) else getattr(v, "data", v))

    def _arr(v, real=False):
        d = _np_of(v)
        data = flex.double(np.ascontiguousarray(d.real.astype(np.float64))) if real else flex.complex_double(np.ascontiguousarray(d.astype(np.complex128)))
        return io.customized_copy(data=data, sigmas=None, observation_type=None)

    out = []
    for noise in ("measurement", "residual"):
        kw["maps"] = {"stein": True, "include_free": True, "gm_noise": noise}
        raw = eng.bridge.call(MAPS_OP_NAME, f_calc=fc, **kw)
        res = {k: _arr(raw[k]) for k in ("model", "difference", "stein_full", "stein_difference", "gm_full", "gm_difference")}
        res["template"] = _arr(raw["template"], real=True)
        res["stats"] = dict(raw.get("stats") or {})
        out.append(res)
    fc_arr = fc if hasattr(fc, "indices") else _arr(fc)
    shim = _EngineModel(io, fc_arr, np.asarray(kw["alpha"], np.float64), np.asarray(kw["beta"], np.float64))
    info = {"nll_work": nll.work, "nll_free": nll.free, "aniso_scale_delta_b": float(getattr(eng.aniso_scale(), "anisotropy", float("nan"))),
            "wilson": {k: v for k, v in dict(getattr(eng, "_sigma_wilson_params", {}) or {}).items() if k in ("wilson_model", "delta_b_aniso", "b_eigenvalues")},
            "model_anisotropy": eng.model_anisotropy}
    return out[0], out[1], shim, info


def run(pdb_id: str, keep_waters: bool, out_dir: Path, client: str = "model") -> dict:
    from phridge.client.intensity.cli import from_files

    pdb_path, mtz_path = fetch(pdb_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "waters_kept" if keep_waters else "waters_removed"
    stripped = out_dir / f"{pdb_id}_{tag}.pdb"
    cs, prot, full_xrs = _strip(pdb_path, keep_waters, stripped)

    info = None
    if client == "engine":
        res, res_r, m, info = _engine_results(stripped, mtz_path)
    else:
        m = from_files(str(stripped), str(mtz_path), target="intensity", device="cpu", use_bulk_solvent=True)
        m.estimate_sigma_a()
        res = m.compute_all_map_coefficients(gm_noise="measurement")
        res_r = m.compute_all_map_coefficients(gm_noise="residual")
    fw_full, fw_diff, n_fw_rejected = french_wilson_maps(m)
    tmpl = np.asarray(res["template"].data(), dtype=np.float64)

    def _t(arr):
        from cctbx.array_family import flex

        d = np.asarray(arr.data(), dtype=np.complex128) * tmpl
        return arr.customized_copy(data=flex.complex_double(np.ascontiguousarray(d)))

    families = {
        "fw": (fw_full, fw_diff),
        "posterior": (res["model"], res["difference"]),
        "stein": (res["stein_full"], res["stein_difference"]),
        "fw_t": (_t(fw_full), _t(fw_diff)),
        "stein_t": (_t(res["stein_full"]), _t(res["stein_difference"])),
        "gm_meas": (res["gm_full"], res["gm_difference"]),
        "gm_resid": (res_r["gm_full"], res_r["gm_difference"]),
    }
    maps = {k: (_map(f), _map(d)) for k, (f, d) in families.items()}
    has_ligand = pdb_id != "3ks3"
    fcalc = m.i_obs.structure_factors_from_scatterers(full_xrs, algorithm="fft").f_calc() if has_ligand else None
    fcalc_maps = {"plain": _map(fcalc), "template": _map(_t(fcalc))} if has_ligand else None

    out: dict = {"pdb_id": pdb_id, "waters": tag, "client": client, "engine": info, "n_fw_rejected": n_fw_rejected, "probes": []}
    for label, source, resnames in PROBES[pdb_id]:
        probe = _probe_xyz(source, resnames)
        near = _near(prot, probe)
        row: dict = {"probe": label, "n_probe_atoms": len(probe), "n_protein_near": len(near)}
        truths = ({k: _at(v, cs, probe) / _at(v, cs, near) for k, v in fcalc_maps.items()} if has_ligand else None)
        row["truth_ratio"] = None if truths is None else {k: round(v, 4) for k, v in truths.items()}
        for name, (mf, md) in maps.items():
            truth = None if truths is None else truths["plain" if name in ("fw", "posterior", "stein") else "template"]
            p = _at(mf, cs, near)
            v = {
                "full_ratio": round(_at(mf, cs, probe) / p, 3),
                "diff_ratio": round(_at(md, cs, probe) / p, 3),
                "diff_rms": round(_rms(md) / p, 3),
            }
            if truth:
                v["full_recovery"] = round(v["full_ratio"] / truth, 3)
                v["diff_recovery"] = round(v["diff_ratio"] / truth, 3)
            row[name] = v
        out["probes"].append(row)
    out["stein_shells"] = res["stats"].get("stein_shells", [])
    out["gm_predicted_contrast_gain"] = {"measurement": res["stats"].get("gm_predicted_contrast_gain"),
                                         "residual": res_r["stats"].get("gm_predicted_contrast_gain")}
    (out_dir / f"{pdb_id}_{tag}_screen.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def _print(r: dict) -> None:
    for row in r["probes"]:
        for name in ("fw", "posterior", "stein", "fw_t", "stein_t", "gm_meas", "gm_resid"):
            v = row[name]
            rec = (f"recovery full {v['full_recovery']:.2f} diff {v['diff_recovery']:.2f}"
                   if "full_recovery" in v else "recovery   n/a")
            print(f"{r['pdb_id']}  {r['waters']:<15} {row['probe']:<9} {name:<10} "
                  f"full {v['full_ratio']:6.3f}  diff {v['diff_ratio']:6.3f}  diff_rms {v['diff_rms']:.3f}  "
                  f"peak/rms {v['diff_ratio'] / v['diff_rms']:5.1f}  {rec}")
    print(f"{r['pdb_id']}  {r['waters']:<15} predicted GM contrast gain over Stein: {r['gm_predicted_contrast_gain']}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Ligand screen: Stein vs French–Wilson maps on deposited intensities")
    p.add_argument("ids", nargs="*", default=list(PROBES))
    p.add_argument("--waters", choices=["removed", "kept", "both"], default="both")
    p.add_argument("--out", default=None, help="default data/stein_screen (model) or data/stein_screen_engine")
    p.add_argument("--client", choices=["model", "engine"], default="model")
    args = p.parse_args(argv)
    if args.out is None:
        args.out = str(Path(__file__).resolve().parent / "data" / ("stein_screen" if args.client == "model" else "stein_screen_engine"))
    modes = {"removed": [False], "kept": [True], "both": [False, True]}[args.waters]
    for pid in args.ids:
        for keep in modes:
            _print(run(pid.lower(), keep, Path(args.out), client=args.client))
    return 0


if __name__ == "__main__":
    sys.exit(main())
