"""Nuisance fit and map coefficients from the ``IntensityFModel`` engine, for the screens.

The screens were written against the isotropic ``IntensityModel`` (``from_files``). This wraps
the engine so a screen can swap clients: anisotropic Sigma_W, free beta, ``k_anisotropic``
free (``PHRIDGE_MODEL_ANISOTROPY=scale``), mmtbx bulk-solvent scaling then the NLL k_mask.

``engine_fit`` returns a shim with the attributes the screens read from ``IntensityModel``
(``i_obs``, ``f_model``, ``sigma_a_per_refl``, ``mean_i_per_refl``) and the map-op results as
miller arrays under the same keys ``compute_all_map_coefficients`` uses.
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
import iotbx.pdb  # noqa: F401

from pathlib import Path
from typing import Any

import numpy as np
from libtbx.utils import null_out


class EngineModel:
    """The attributes the screens read from an ``IntensityModel``, from a fitted engine."""

    def __init__(self, i_obs, f_model, sigma_a, sigma_w, info: dict):
        self.i_obs = i_obs
        self.f_model = f_model
        self.sigma_a_per_refl = sigma_a
        self.mean_i_per_refl = sigma_w
        self.info = info


_COMPLEX = ("model", "difference", "gradient", "newton", "stein_difference", "stein_full", "gm_difference", "gm_full")
_REAL = ("stein_response", "template", "fom", "curvature")


def engine_fit(model_path: Path, mtz_path: Path, maps: dict | None = None, extra_maps: list[dict] | None = None) -> tuple:
    """Fit the nuisances with the engine; return (EngineModel, results[, more results])."""
    from cctbx.array_family import flex
    from iotbx.reflection_file_reader import any_reflection_file
    import mmtbx.bulk_solvent.bulk_solvent_and_scaling as bss

    from phridge.client.intensity.engine import MAPS_OP_NAME, IntensityFModel

    arrays = {a.info().label_string(): a for a in any_reflection_file(str(mtz_path)).as_miller_arrays()}
    i_obs, free = arrays["IOBS,SIGIOBS"].common_sets(arrays["FreeR_flag"])
    flags = free.customized_copy(data=free.data() == 1)
    xrs = iotbx.pdb.input(file_name=str(model_path)).xray_structure_simple(crystal_symmetry=i_obs.crystal_symmetry())
    eng = IntensityFModel(i_obs, xrs, flags, memory=True)
    eng.update_all_scales(params=bss.master_params.extract(), log=null_out())
    nll = eng.nll_point()
    io = eng._i_obs
    fc = eng._likelihood_f_calc()
    kw = eng._common_eval_kwargs()
    kw["target"] = eng.target_spec
    kw["d_spacings"] = np.asarray(io.d_spacings().data(), np.float64)

    def _np_of(v: Any) -> np.ndarray:
        return np.asarray(v.data() if hasattr(v, "data") and callable(v.data) else getattr(v, "data", v))

    def _carr(v: Any):
        return io.customized_copy(data=flex.complex_double(np.ascontiguousarray(_np_of(v).astype(np.complex128))),
                                  sigmas=None, observation_type=None)

    def _rarr(v: Any):
        return io.customized_copy(data=flex.double(np.ascontiguousarray(np.real(_np_of(v)).astype(np.float64))),
                                  sigmas=None, observation_type=None)

    outs = []
    for opts in [maps or {}] + list(extra_maps or []):
        kw["maps"] = {"stein": True, "include_free": True, **opts}
        raw = eng.bridge.call(MAPS_OP_NAME, f_calc=fc, **kw)
        res = {k: _carr(raw[k]) for k in _COMPLEX if raw.get(k) is not None}
        res.update({k: _rarr(raw[k]) for k in _REAL if raw.get(k) is not None})
        res["stats"] = dict(raw.get("stats") or {})
        outs.append(res)
    fc_arr = fc if hasattr(fc, "indices") else _carr(fc)
    p = dict(getattr(eng, "_sigma_a_params", {}) or {})
    w = dict(getattr(eng, "_sigma_wilson_params", {}) or {})
    info = {"nll_work": nll.work, "nll_free": nll.free, "r_work": float(eng.r_work()), "r_free": float(eng.r_free()),
            "model_anisotropy": eng.model_anisotropy, "wilson_model": eng.wilson_model,
            "aniso_scale_delta_b": float(getattr(eng.aniso_scale(), "anisotropy", float("nan"))),
            "wilson_delta_b": w.get("delta_b_aniso"), "beta_mode": eng.beta_mode,
            "sigma_a_tensor": p.get("sigma_a_tensor")}
    shim = EngineModel(io, fc_arr, np.asarray(kw["alpha"], np.float64), np.asarray(kw["beta"], np.float64), info)
    # free beta: the normalized prior variance of the true E about sigma_A E_C (None when tied)
    br = kw.get("beta_residual")
    shim.beta_norm = None if br is None else np.asarray(_np_of(br), np.float64).reshape(-1)
    return (shim, *outs)
