"""Joint ground-state likelihood on the Mac1 DMSO controls: one fixed model, N crystals.

Stage 1 (per crystal, cached): the shared Dimple reference model (the one the series used) and
its solvent mask are fixed; k, a Laue-symmetric B tensor, k_sol, B_sol and sigma_A per shell are
fitted to each crystal's intensities. Stage 2: intensities on the model's absolute scale
(I / G_n^2), a common Wilson scale, and the shared-latent model of ``ground_state``: sigma_g per
shell, rho per crystal and shell, by EM; then the multivariate Tweedie coefficient E[Z | all
crystals] - sigma_g e_c along the model phase (the ground-state difference) and E[Z | all] itself.

Outputs in data/mac1_ground_state: per-crystal nuisance table, sigma_g and rho, the ground-state
coefficients (npz), CCP4 maps of the ground-state difference and full map, and a comparison with
the series' mean-of-crystals ground state.

    python -m examples.datasets.mac1_ground_state
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import maptbx, miller  # noqa: F401
import iotbx.pdb  # noqa: F401
import mmtbx.model  # noqa: F401

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from examples.datasets.mac1_series import DMSO_DIR, REF

OUT = Path(__file__).resolve().parent / "data" / "mac1_ground_state"


def stage1(ids: list[str], d_min: float, n_shells: int, src: Path | None = None, dest_dir: Path | None = None) -> None:
    """Per-crystal nuisance fit against the ground-state model (REF, fixed mask). ``src`` holds <id>/<id>_original.mtz."""
    from phridge.client.intensity.cli import from_files
    from phridge.contrib.intensity_ll.ground_state import fit_crystal_nuisance, laue_rotations_cartesian
    from phridge.contrib.intensity_ll.stein import equal_count_shells

    src = DMSO_DIR if src is None else src
    dest_dir = OUT / "stage1" if dest_dir is None else dest_dir
    for d in ids:
        dest = dest_dir / f"{d}.npz"
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        m = from_files(str(REF), str(src / d / f"{d}_original.mtz"), target="intensity", device="cpu",
                       use_bulk_solvent=True, d_min=d_min)
        m.compute_f_calc()
        m.compute_mask()
        io = m.i_obs
        uc = io.unit_cell()
        hkl = np.asarray(io.indices(), np.int32)
        s_cart = np.asarray([uc.reciprocal_space_vector(tuple(int(x) for x in h)) for h in hkl], np.float64)
        dd = np.asarray(io.d_spacings().data(), np.float64)
        shell = equal_count_shells(1 / dd**2, n_shells)
        I, sI = np.asarray(io.data(), np.float64), np.asarray(io.sigmas(), np.float64)
        eps = np.asarray(io.epsilons().data().as_double(), np.float64)
        cen = np.asarray(io.centric_flags().data(), bool)
        fc = np.asarray(m.f_calc.data(), np.complex128)
        fmask = np.asarray(m.f_mask.data(), np.complex128)
        free = np.asarray(m.r_free_flags.data(), bool)
        sw = np.asarray(m.mean_i_per_refl, np.float64)
        r = fit_crystal_nuisance(I, sI, eps, cen, s_cart, fc, fmask, ~free, shell, n_shells,
                                 laue_rotations_cartesian(io.crystal_symmetry()), sw)
        np.savez_compressed(dest, hkl=hkl, d=dd, I=I, sI=sI, eps=eps, cen=cen, s_cart=s_cart, fc=fc, fmask=fmask, free=free,
                            sw=sw, shell=shell, G=r["G"], k=r["k"], b_cart=r["b_cart"], k_sol=r["k_sol"], b_sol=r["b_sol"],
                            sigma_a_shell=r["sigma_a_shell"], D_shell=r["D_shell"], nll=r["nll_work_mean"],
                            cell=np.asarray(uc.parameters()))
        print(f"{d}: n {io.size()}  k {r['k']:.3g}  B_iso {r['b_iso']:.1f}  aniso spread {r['b_aniso_spread']:.1f}  "
              f"k_sol {r['k_sol']:.2f}  B_sol {r['b_sol']:.0f}  sigma_A {np.round(r['sigma_a_shell'], 2).tolist()}  "
              f"{time.time() - t0:.0f}s", flush=True)


def build_matrix(ids: list[str], n_shells: int, min_frac: float) -> dict:
    """Reflections x crystals matrices on the model's absolute scale, common Wilson normalisation."""
    from phridge.contrib.intensity_ll.stein import equal_count_shells

    data = {d: np.load(OUT / "stage1" / f"{d}.npz") for d in ids}
    keys = {}
    for d, z in data.items():
        for h in map(tuple, z["hkl"]):
            keys.setdefault(h, len(keys))
    nr, nc = len(keys), len(ids)
    idx = {d: np.array([keys[tuple(h)] for h in z["hkl"]]) for d, z in data.items()}
    obs = np.zeros((nr, nc), bool)
    A = {k_: np.full((nr, nc), np.nan) for k_ in ("Ia", "sIa", "eps", "d")}
    cen = np.zeros(nr, bool)
    fmod_sum = np.zeros(nr, complex)
    fc_sum = np.zeros(nr, complex)
    fm_sum = np.zeros(nr, complex)
    sc_sum = np.zeros((nr, 3))
    nmod = np.zeros(nr)
    for j, d in enumerate(ids):
        z, ii = data[d], idx[d]
        obs[ii, j] = True
        A["Ia"][ii, j] = z["I"] / z["G"] ** 2                      # absolute (model) scale
        A["sIa"][ii, j] = z["sI"] / z["G"] ** 2
        A["eps"][ii, j] = z["eps"]
        A["d"][ii, j] = z["d"]
        cen[ii] = z["cen"]
        s2 = 1 / z["d"] ** 2
        fmod_sum[ii] += z["fc"] + z["k_sol"] * np.exp(-z["b_sol"] * s2 / 4) * z["fmask"]
        fc_sum[ii] += z["fc"]
        fm_sum[ii] += z["fmask"]
        sc_sum[ii] += z["s_cart"]
        nmod[ii] += 1
    keep = obs.sum(1) >= min_frac * nc
    obs, cen, fmod = obs[keep], cen[keep], fmod_sum[keep] / nmod[keep]
    fc_m, fm_m = fc_sum[keep] / nmod[keep], fm_sum[keep] / nmod[keep]
    s_cart = sc_sum[keep] / nmod[keep][:, None]
    for k_ in A:
        A[k_] = A[k_][keep]
    dref = np.nanmean(A["d"], 1)
    eps = np.nanmean(A["eps"], 1)
    shell = equal_count_shells(1 / dref**2, n_shells)
    # common Wilson scale per shell from the pooled absolute-scale intensities
    Sig = np.array([np.nanmean(A["Ia"][shell == s_] / A["eps"][shell == s_]) for s_ in range(n_shells)])[shell]
    den = (eps * Sig)[:, None]
    Zo = np.where(obs, A["Ia"] / den, 0.0)
    sZ = np.where(obs, A["sIa"] / den, 1.0)
    ec = np.abs(fmod) / np.sqrt(eps * Sig)
    phase = fmod / np.maximum(np.abs(fmod), 1e-300)
    # single-crystal sigma_A per common shell, to start the EM
    sa1 = np.zeros((n_shells, nc))
    for j, d in enumerate(ids):
        z = data[d]
        sa_refl = z["sigma_a_shell"][z["shell"]]
        full = np.full(len(keys), np.nan)
        full[idx[d]] = sa_refl
        full = full[keep]
        for s_ in range(n_shells):
            sa1[s_, j] = np.nanmean(full[shell == s_])
    hkl = np.array(list(keys.keys()), np.int32)[keep]
    return {"data": data, "keys": keys, "idx": idx, "keep": keep, "obs": obs, "cen": cen, "fmod": fmod, "dref": dref,
            "eps": eps, "shell": shell, "Sig": Sig, "Zo": Zo, "sZ": sZ, "ec": ec, "phase": phase, "sa1": sa1, "hkl": hkl,
            "n_refl_all": nr, "n_cryst": nc, "fc": fc_m, "fmask": fm_m, "s_cart": s_cart}


def stage2(ids: list[str], n_shells: int, min_frac: float, em_iterations: int) -> dict:
    from cctbx import crystal
    from cctbx.array_family import flex

    from phridge.contrib.intensity_ll.ground_state import GroundStateOptions, fit_joint
    from phridge.contrib.intensity_ll.stein import equal_count_shells

    M = build_matrix(ids, n_shells, min_frac)
    data, keys, keep, obs, cen, fmod, dref, eps, shell, Sig, Zo, sZ, ec, phase, sa1 = (
        M[k_] for k_ in ("data", "keys", "keep", "obs", "cen", "fmod", "dref", "eps", "shell", "Sig", "Zo", "sZ", "ec", "phase", "sa1"))
    nc = M["n_cryst"]
    print(f"stage 2: {keep.sum()} reflections observed in >= {min_frac:.0%} of {nc} crystals "
          f"({obs.mean():.1%} of the matrix observed)", flush=True)
    t0 = time.time()
    opts = GroundStateOptions(em_iterations=em_iterations, rho_grid=11, sigma_g_grid=13, n_scan=40, n_fine=32)
    fit = fit_joint(Zo, sZ, obs, ec, cen, shell, n_shells, sa1, opts)
    post = fit["posterior"]
    sg = fit["sigma_g"]
    scale = np.sqrt(eps * Sig)
    gs_diff = (post.z_inphase - sg[shell] * ec) * scale * phase           # ground-state difference (F units)
    gs_full = post.z_inphase * scale * phase
    hkl = np.array(list(keys.keys()), np.int32)[keep]
    z0 = data[ids[0]]
    np.savez_compressed(OUT / "ground_state.npz", hkl=hkl, d=dref, centric=cen, gs_diff=gs_diff, gs_full=gs_full,
                        model=fmod, sigma_g=sg, rho=fit["rho"], shell=shell, z_inphase=post.z_inphase,
                        z_inphase_sd=np.sqrt(np.maximum(post.z_inphase_var, 0)), ec=ec, cell=z0["cell"],
                        loglik_history=np.array(fit["loglik_history"]), sigma_a_single=sa1, n_obs=obs.sum(1))
    print(f"stage 2 done in {time.time() - t0:.0f}s", flush=True)
    return {"n_refl": int(keep.sum()), "sigma_g": np.round(sg, 3).tolist(),
            "rho_median_by_shell": np.round(np.median(fit["rho"], 1), 3).tolist(),
            "rho_range_by_shell": [[round(float(fit["rho"][s_].min()), 3), round(float(fit["rho"][s_].max()), 3)] for s_ in range(n_shells)],
            "sigma_a_single_median_by_shell": np.round(np.median(sa1, 1), 3).tolist(),
            "loglik_history": [round(x, 1) for x in fit["loglik_history"]],
            "shell_d": [round(float(np.median(dref[shell == s_])), 2) for s_ in range(n_shells)]}


def compare_and_maps(ids: list[str]) -> dict:
    """Ground-state difference against the series' mean of per-crystal Stein differences; CCP4 maps."""
    from cctbx import crystal
    from cctbx.array_family import flex
    from iotbx import ccp4_map

    g = np.load(OUT / "ground_state.npz")
    cs = crystal.symmetry(unit_cell=tuple(g["cell"]), space_group_symbol="P 43")
    ms = miller.set(cs, flex.miller_index([tuple(int(x) for x in h) for h in g["hkl"]]), anomalous_flag=False)
    out = {}
    # series ground state: mean over crystals of the Stein difference along the model phase
    series_dir = Path(__file__).resolve().parent / "data" / "mac1_series"
    acc, cnt = np.zeros(len(g["hkl"]), complex), np.zeros(len(g["hkl"]))
    look = {tuple(h): i for i, h in enumerate(map(tuple, g["hkl"]))}
    for d in ids:
        f = series_dir / f"{d}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        for h, c in zip(map(tuple, z["hkl"]), z["stein_diff"]):
            i = look.get(h)
            if i is not None:
                acc[i] += c
                cnt[i] += 1
    if cnt.any():
        mean_series = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0)
        ph = g["model"] / np.maximum(np.abs(g["model"]), 1e-300)
        a = np.real(g["gs_diff"] * np.conj(ph))
        b = np.real(mean_series * np.conj(ph))
        ok = cnt > 0
        out["cc_with_series_mean_ground_state"] = round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 3)
        sh = g["shell"]
        out["cc_by_shell"] = [round(float(np.corrcoef(a[ok & (sh == s_)], b[ok & (sh == s_)])[0, 1]), 3) for s_ in range(int(sh.max()) + 1)]
        out["rms_ratio_joint_over_series"] = round(float(np.sqrt(np.mean(a[ok] ** 2) / np.mean(b[ok] ** 2))), 3)
    gridding = maptbx.crystal_gridding(cs.unit_cell(), d_min=float(g["d"].min()), resolution_factor=1 / 3,
                                       space_group_info=cs.space_group_info())
    for k_ in ("gs_diff", "gs_full"):
        fft = ms.array(data=flex.complex_double(np.ascontiguousarray(g[k_]))).fft_map(crystal_gridding=gridding)
        fft.apply_volume_scaling()
        ccp4_map.write_ccp4_map(file_name=str(OUT / f"{k_}.ccp4"), unit_cell=cs.unit_cell(), space_group=cs.space_group(),
                                map_data=fft.real_map_unpadded(), labels=flex.std_string([f"Mac1 ground state {k_}"]))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--d-min", type=float, default=2.5)
    p.add_argument("--n-shells", type=int, default=10)
    p.add_argument("--min-frac", type=float, default=0.8)
    p.add_argument("--em", type=int, default=4)
    p.add_argument("--ids", nargs="*")
    args = p.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    ids = args.ids or json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    stage1(ids, args.d_min, args.n_shells)
    summ = {"stage1": {}}
    for d in ids:
        z = np.load(OUT / "stage1" / f"{d}.npz")
        ev = np.linalg.eigvalsh(z["b_cart"])
        summ["stage1"][d] = {"k": round(float(z["k"]), 4), "B_iso": round(float(np.trace(z["b_cart"]) / 3), 2),
                             "B_aniso_spread": round(float(ev.max() - ev.min()), 2), "k_sol": round(float(z["k_sol"]), 3),
                             "B_sol": round(float(z["b_sol"]), 1), "sigma_a": np.round(z["sigma_a_shell"], 3).tolist(),
                             "D": np.round(z["D_shell"], 3).tolist(), "nll_work_mean": round(float(z["nll"]), 4)}
    summ["stage2"] = stage2(ids, args.n_shells, args.min_frac, args.em)
    summ["comparison"] = compare_and_maps(ids)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summ.items() if k != "stage1"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
