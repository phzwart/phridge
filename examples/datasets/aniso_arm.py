"""Anisotropic arm for one entry of the serial screen.

The serial screen uses ``IntensityModel``, which is isotropic throughout (per-bin Sigma_W, per-bin
sigma_A, overall k plus bulk solvent). This script fits the same stripped model with the
``IntensityFModel`` engine in two settings and recomputes the omit heights on the screen's probes:

``iso_sigma_w``   scalar Sigma_W; the overall anisotropic scale k_anisotropic carries everything
``scale``         default: Sigma_W tensor (data anisotropy) and k_anisotropic free (model side)
``sigma_a``       Sigma_W tensor, k_anisotropic held isotropic, anisotropic-B tensors on sigma_A, beta

Heights are bias/RMSE against the screen's Fcalc truth at the same probe atoms (e/A^3), for the
Tweedie and Stein difference maps.

    python -m examples.datasets.aniso_arm 2g38 --variant b
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import maptbx  # noqa: F401
import iotbx.pdb  # noqa: F401
import mmtbx.model  # noqa: F401

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from examples.datasets.deposited_intensities import fetch
from examples.datasets.maxent_screen import _grid_map, _interp

SCREEN = Path(__file__).resolve().parent / "data" / "serial_screen"
ARMS = {
    "iso_sigma_w": {"PHRIDGE_WILSON_MODEL": "isotropic", "PHRIDGE_MODEL_ANISOTROPY": "scale"},
    "scale": {"PHRIDGE_WILSON_MODEL": "binned", "PHRIDGE_MODEL_ANISOTROPY": "scale"},
    "sigma_a": {"PHRIDGE_WILSON_MODEL": "binned", "PHRIDGE_MODEL_ANISOTROPY": "sigma_a"},
}


def _load(pid: str, variant: str):
    from iotbx.reflection_file_reader import any_reflection_file

    _, mtz_path = fetch(pid)
    arrays = {a.info().label_string(): a for a in any_reflection_file(str(mtz_path)).as_miller_arrays()}
    i_obs = arrays["IOBS,SIGIOBS"]
    free = arrays["FreeR_flag"]
    i_obs, free = i_obs.common_sets(free)
    flags = free.customized_copy(data=free.data() == 1)
    model_path = SCREEN / f"{pid}_{variant}.pdb"
    xrs = iotbx.pdb.input(file_name=str(model_path)).xray_structure_simple(crystal_symmetry=i_obs.crystal_symmetry())
    return i_obs, flags, xrs


def run_arm(pid: str, variant: str, arm: str) -> dict:
    from cctbx.array_family import flex

    from phridge.client.intensity.engine import MAPS_OP_NAME, IntensityFModel

    for k, v in ARMS[arm].items():
        os.environ[k] = v
    i_obs, flags, xrs = _load(pid, variant)
    eng = IntensityFModel(i_obs, xrs, flags, memory=True)
    # Standalone runs have no phenix params object; hand the engine the bulk-solvent scope so it can
    # switch off the model-side anisotropic scale when Sigma_W carries the anisotropy.
    import mmtbx.bulk_solvent.bulk_solvent_and_scaling as bss

    eng.update_all_scales(params=bss.master_params.extract())
    p = dict(eng._sigma_a_params)

    nll = eng.nll_point()
    fc = eng._likelihood_f_calc()
    kw = eng._common_eval_kwargs()
    kw["target"] = eng.target_spec
    kw["d_spacings"] = np.asarray(i_obs.d_spacings().data(), np.float64)
    raws = {}
    for basis in ("snr", "resolution"):
        kw["maps"] = {"stein": True, "include_free": True, "stein_basis": basis}
        raws[basis] = eng.bridge.call(MAPS_OP_NAME, f_calc=fc, **kw)
    raw = raws["snr"]

    def arr(key, raw=raw):
        v = raw[key]
        return np.asarray(v.data() if hasattr(v, "data") and callable(v.data) else getattr(v, "data", v), np.complex128)

    fc_np = np.asarray(fc.data() if hasattr(fc, "data") and callable(fc.data) else fc, np.complex128)
    d = np.asarray(i_obs.d_spacings().data(), np.float64)
    fc_model = np.asarray(i_obs.structure_factors_from_scatterers(xrs, algorithm="fft").f_calc().data(), np.complex128)
    hi = d < 6.0
    k_abs = float(np.real(np.vdot(fc_model[hi], fc_np[hi])) / np.vdot(fc_model[hi], fc_model[hi]).real)

    probes = np.load(SCREEN / f"{pid}_{variant}_probes.npz", allow_pickle=True)
    xyz, cls, truth = probes["xyz"], probes["cls"], probes["truth"]
    cs = i_obs.crystal_symmetry()
    g_ = maptbx.crystal_gridding(cs.unit_cell(), d_min=float(d.min()), resolution_factor=min(0.5, max(1 / 3, 0.4 / float(d.min()))),
                                 space_group_info=cs.space_group_info())
    n_real = g_.n_real()

    def heights(c):
        a = i_obs.customized_copy(data=flex.complex_double(np.ascontiguousarray(c)), sigmas=None, observation_type=None)
        return _interp(_grid_map(a, cs, n_real), cs, xyz) / k_abs

    out = {"pdb_id": pid, "variant": variant, "arm": arm, "r_work": round(float(eng.r_work()), 4), "r_free": round(float(eng.r_free()), 4),
           "k_abs": round(k_abs, 4), "wilson_model": p.get("wilson_model"), "sigma_a_tensor": p.get("sigma_a_tensor"),
           "laue": p.get("laue"), "tensor_fallback": p.get("sigma_a_tensor_fallback"),
           "nll": {k: getattr(nll, k) for k in ("work", "free", "test") if hasattr(nll, k)},
           "dB_A": p.get("dB_A"), "dB_beta": p.get("dB_beta"), "aniso_scale": str(eng.aniso_scale()),
           "wilson": {k: p[k] for k in p if "wilson" in k.lower() or "delta_b" in k.lower() or "b_cart" in k.lower()}}
    sa = np.asarray(kw["alpha"], np.float64)
    shells = np.searchsorted(np.quantile(1 / d**2, np.linspace(0, 1, 11)[1:-1]), 1 / d**2)
    out["sigma_a_shell_mean"] = [round(float(sa[shells == s].mean()), 3) for s in range(10)]
    out["sigma_a_within_shell_sd"] = [round(float(sa[shells == s].std()), 4) for s in range(10)]
    hs = {"tweedie": heights(arr("difference")), "stein_snr": heights(arr("stein_difference")),
          "stein_resolution": heights(arr("stein_difference", raws["resolution"]))}
    hs["stein_screen"] = probes["h_stein"]
    out["heights"] = {}
    for name, h in hs.items():
        out["heights"][name] = {}
        for c in sorted(set(cls.tolist())):
            sel = cls == c
            e = h[sel] - truth[sel]
            out["heights"][name][c] = {"n": int(sel.sum()), "truth": round(float(truth[sel].mean()), 3),
                                       "bias": round(float(e.mean()), 3), "rmse": round(float(np.sqrt(np.mean(e**2))), 3)}
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Anisotropic arm of the serial screen for one entry")
    p.add_argument("pdb_id")
    p.add_argument("--variant", default="b")
    p.add_argument("--arm", choices=list(ARMS), default=None, help="run one arm (each arm runs in its own process)")
    args = p.parse_args(argv)
    if args.arm is None:   # environment switches are read once per engine: one process per arm
        import subprocess

        for arm in ARMS:
            subprocess.run([sys.executable, "-m", "examples.datasets.aniso_arm", args.pdb_id, "--variant", args.variant, "--arm", arm], check=False)
        return 0
    o = run_arm(args.pdb_id, args.variant, args.arm)
    (SCREEN / f"{args.pdb_id}_{args.variant}_{args.arm}.json").write_text(json.dumps(o, indent=1, default=str) + "\n")
    print(json.dumps(o, indent=1, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
