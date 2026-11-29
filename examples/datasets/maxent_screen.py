"""Maximum-entropy unmodelled density on the apo-into-ligand CA II setup; detection and Stein prior.

Uses the placed apo models of ``apo_mr_screen`` (3ks3 into 3hs4, 3d92, 5eh5, 4hew; 3ks3
into itself as control). Per dataset:

1. sigma_A against the intensities (as in the other screens), then the maximum-entropy
   density rho (``phridge.contrib.intensity_ll.maxent``) on the work reflections, alpha
   chosen by the free-set log-likelihood.
2. Detection: for every probe atom (deposited ligand atoms, waters) the value of a map at
   the atom is compared with the background distribution, envelope-shell grid points more
   than 2.5 A from every deposited atom. Reported: the fraction of probe atoms above the
   99th percentile of the background (detection rate at 1% false positives), for rho, the
   Stein difference map and the French–Wilson difference map.
3. Prior: the reflections are split in two halves; rho fitted on one half supplies the
   prior mean mu' = F_model + k F_rho for the Stein coefficients of the other half, and
   vice versa. sigma_A is refitted per shell for mu'. Recovery and detection of the
   resulting full and difference maps are reported next to the plain Stein maps.

    python -m examples.datasets.maxent_screen
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import maptbx, xray  # noqa: F401
import iotbx.pdb  # noqa: F401
import mmtbx.f_model  # noqa: F401
import mmtbx.model  # noqa: F401

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from examples.datasets.apo_mr_screen import TARGETS, wilson_b
from examples.datasets.deposited_intensities import fetch
from examples.datasets.stein_ligand_benchmark import NOT_H, _near, _sel, french_wilson_maps

APO_DIR = Path(__file__).resolve().parent / "data" / "apo_mr"
ALPHAS = [30.0, 10.0, 3.0, 1.0, 0.3]


def _obs_target(m):
    from phridge.contrib.intensity_ll.target import IntensityLogLikelihood
    from phridge.sfcalc.targets import Observations

    i = m.i_obs
    obs = Observations.from_numpy(
        data=np.asarray(i.data()), sigmas=np.asarray(i.sigmas()),
        epsilon=np.asarray(i.epsilons().data().as_double()), centric=np.asarray(i.centric_flags().data(), bool),
        alpha=np.asarray(m.sigma_a_per_refl), beta=np.asarray(m.mean_i_per_refl),
        r_free=np.asarray(m.r_free_flags.data(), bool))
    return obs, IntensityLogLikelihood()


def _grid_map(coeffs, cs, n_real) -> np.ndarray:
    g = maptbx.crystal_gridding(cs.unit_cell(), pre_determined_n_real=n_real, space_group_info=cs.space_group_info())
    fft = coeffs.fft_map(crystal_gridding=g)
    fft.apply_volume_scaling()
    return fft.real_map_unpadded().as_numpy_array()


def _interp(grid: np.ndarray, cs, xyz: np.ndarray) -> np.ndarray:
    from cctbx.array_family import flex

    fl = flex.double(grid.ravel())
    fl.reshape(flex.grid(grid.shape))
    uc = cs.unit_cell()
    return np.array([maptbx.eight_point_interpolation(fl, uc.fractionalize(tuple(p))) for p in xyz])


def _detect(grid: np.ndarray, cs, probe: np.ndarray, bg_mask: np.ndarray, fpr: float = 0.01) -> dict:
    thr = np.quantile(grid[bg_mask], 1 - fpr)
    v = _interp(grid, cs, probe)
    bg = grid[bg_mask]
    return {"rate": round(float(np.mean(v > thr)), 3), "z_median": round(float((np.median(v) - np.median(bg)) / bg.std()), 2)}


def _refit_sigma_a(m, f_prime: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Per-shell sigma_A for a new model amplitude (grid search on the selected reflections)."""
    from phridge.contrib.intensity_ll.mli import log_likelihood_normal, normalize
    from phridge.contrib.intensity_ll.stein import equal_count_shells

    t = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float64))  # noqa: E731
    i = m.i_obs
    d = np.asarray(i.d_spacings().data())
    shell = equal_count_shells(1 / d**2, 20)
    Ec, _, Zo, sZ = normalize(t(np.abs(f_prime)), t(i.data()), t(i.sigmas()), t(i.epsilons().data().as_double()),
                              t(m.mean_i_per_refl), t(m.sigma_a_per_refl))
    cen = torch.as_tensor(np.asarray(i.centric_flags().data(), bool))
    grid = np.linspace(0.3, 0.995, 60)
    out = np.asarray(m.sigma_a_per_refl, dtype=np.float64).copy()
    for s in np.unique(shell):
        idx = np.nonzero((shell == s) & sel)[0]
        it = torch.as_tensor(idx)
        ll = [float(log_likelihood_normal(Ec[it], torch.full((idx.size,), g, dtype=torch.float64), Zo[it], sZ[it], cen[it]).sum())
              for g in grid]
        out[shell == s] = grid[int(np.argmax(ll))]
    return out


def _stein_on(m, f_prime: np.ndarray, sa: np.ndarray, sel: np.ndarray) -> dict:
    """Stein difference and full coefficients around mu' = f_prime, for reflections in ``sel``."""
    from phridge.contrib.intensity_ll.maps import IntensityMapOptions, intensity_map_coefficients
    from phridge.contrib.intensity_ll.target import IntensityLogLikelihood
    from phridge.sfcalc.targets import Observations

    i = m.i_obs
    idx = np.nonzero(sel)[0]
    obs = Observations.from_numpy(
        data=np.asarray(i.data())[idx], sigmas=np.asarray(i.sigmas())[idx],
        epsilon=np.asarray(i.epsilons().data().as_double())[idx],
        centric=np.asarray(i.centric_flags().data(), bool)[idx], alpha=sa[idx],
        beta=np.asarray(m.mean_i_per_refl)[idx], r_free=np.asarray(m.r_free_flags.data(), bool)[idx])
    ms = intensity_map_coefficients(IntensityLogLikelihood(), torch.as_tensor(f_prime[idx]), obs,
                                    IntensityMapOptions(gauss_markov=False),
                                    d_spacings=np.asarray(i.d_spacings().data())[idx])
    return {"idx": idx, "diff": ms.stein_difference, "full": ms.stein_full}


def run(pdb_id: str, out_dir: Path) -> dict:
    from cctbx.array_family import flex

    from phridge.client.intensity.cli import from_files
    from phridge.contrib.intensity_ll.maxent import MaxEntOptions, SymmetrisedSF, build_prejudice, fit, select_alpha

    t0 = time.time()
    pdb_path, mtz_path = fetch(pdb_id)
    placed = APO_DIR / f"apo_into_{pdb_id}.pdb"
    if not placed.exists():
        from examples.datasets.apo_mr_screen import run as apo_run

        apo_run(pdb_id, APO_DIR)
    m = from_files(str(placed), str(mtz_path), target="intensity", device="cpu", use_bulk_solvent=True)
    m.estimate_sigma_a()
    res = m.compute_all_map_coefficients(gauss_markov=False)
    fw_full, fw_diff, _ = french_wilson_maps(m)
    cs = m.i_obs.crystal_symmetry()
    i_obs = m.i_obs
    f_model = np.asarray(m.f_model.data(), dtype=np.complex128)
    k = float(m.k_total)
    free = np.asarray(m.r_free_flags.data(), bool)
    work = ~free
    obs, target = _obs_target(m)
    opts = MaxEntOptions()
    model_sites = np.array(iotbx.pdb.input(file_name=str(placed)).construct_hierarchy().atoms().extract_xyz())
    b = wilson_b(mtz_path)
    prej = build_prejudice(model_sites, cs, i_obs.d_min(), b, opts)
    sf = SymmetrisedSF(np.array(i_obs.indices()), cs, prej.n_real)

    best, trace = select_alpha(sf, prej, f_model, k, target, obs, work, free, ALPHAS, opts)

    # truth and probes from the deposited dataset model
    dep_inp = iotbx.pdb.input(file_name=str(pdb_path))
    dep = dep_inp.construct_hierarchy()
    probes = {}
    if TARGETS[pdb_id]:
        expr = " or ".join(f"resname {r}" for r in TARGETS[pdb_id])
        probes["ligand"] = np.array(dep.select(_sel(dep, f"({expr}) and {NOT_H}")).atoms().extract_xyz())
    probes["waters"] = np.array(dep.select(_sel(dep, "resname HOH")).atoms().extract_xyz())
    from phridge.contrib.intensity_ll.maxent import distance_to_sites

    dist_dep = distance_to_sites(np.array(dep.select(_sel(dep, NOT_H)).atoms().extract_xyz()), cs, prej.n_real)
    bg = prej.shell & (dist_dep > 2.5)

    def arr(c):
        return i_obs.customized_copy(data=flex.complex_double(np.ascontiguousarray(c)), sigmas=None, observation_type=None)

    maps = {
        "fw_diff": _grid_map(fw_diff, cs, prej.n_real),
        "stein_diff": _grid_map(res["stein_difference"], cs, prej.n_real),
        "maxent_rho": best.rho - prej.m,
    }

    # prior route, cross-fitted on two halves of the reflections
    rng = np.random.default_rng(0)
    half = rng.random(i_obs.size()) < 0.5
    diff_x = np.zeros(i_obs.size(), complex)
    full_x = np.zeros(i_obs.size(), complex)
    for fit_half in (half, ~half):
        r, _ = fit(sf, prej, f_model, k, target, obs, work & fit_half, free & fit_half, best.alpha, opts)
        f_prime = f_model + k * r.f_rho
        apply = ~fit_half
        sa = _refit_sigma_a(m, f_prime, apply)
        st = _stein_on(m, f_prime, sa, apply)
        diff_x[st["idx"]] = st["diff"]
        full_x[st["idx"]] = st["full"]
    maps["stein_prior_diff"] = _grid_map(arr(diff_x), cs, prej.n_real)
    full_maps = {"stein": _grid_map(res["stein_full"], cs, prej.n_real),
                 "stein_prior": _grid_map(arr(full_x), cs, prej.n_real),
                 "fw": _grid_map(fw_full, cs, prej.n_real)}
    fcalc = _grid_map(m.sf.f_calc(dep_inp.xray_structure_simple(crystal_symmetry=cs), i_obs, d_min=i_obs.d_min()),
                      cs, prej.n_real)
    prot = np.array(dep.select(_sel(dep, f"protein and {NOT_H}")).atoms().extract_xyz())

    out: dict = {"dataset": pdb_id, "alpha": best.alpha, "alpha_trace": trace,
                 "electrons_added": round(best.electrons_added, 1),
                 "d_nll_free": round(best.nll_free - best.nll_free_start, 1), "detection": {}, "recovery": {}}
    for label, xyz in probes.items():
        out["detection"][label] = {name: _detect(g, cs, xyz, bg) for name, g in maps.items()}
        near = _near(prot, xyz)
        truth = _interp(fcalc, cs, xyz).mean() / _interp(fcalc, cs, near).mean()
        out["recovery"][label] = {name: round(float(_interp(g, cs, xyz).mean() / _interp(g, cs, near).mean() / truth), 3)
                                  for name, g in full_maps.items()}
    out["seconds"] = round(time.time() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{pdb_id}.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Maximum-entropy unmodelled density: detection and Stein prior")
    p.add_argument("ids", nargs="*", default=list(TARGETS))
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "data" / "maxent"))
    args = p.parse_args(argv)
    for pid in args.ids:
        r = run(pid.lower(), Path(args.out))
        print(pid, f"alpha {r['alpha']:g} e+ {r['electrons_added']} dNLL_free {r['d_nll_free']} t {r['seconds']}s", flush=True)
        print("   alpha trace:", [(f"{x['alpha']:g}", round(x['d_nll_free'], 1), round(x['electrons_added'])) for x in r["alpha_trace"]], flush=True)
        for label, d in r["detection"].items():
            print(f"   detect {label:7}", " | ".join(f"{k} {v['rate']:.2f} (z {v['z_median']})" for k, v in d.items()), flush=True)
        for label, d in r["recovery"].items():
            print(f"   recover {label:7}", " | ".join(f"{k} {v:.2f}" for k, v in d.items()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
