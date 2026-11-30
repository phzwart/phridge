"""Fit the control series to liganded Mac1 crystals: event maps from the perturbative basis.

Hits come from the same deposit as the controls (Zenodo 6974665; modelled ligands). Each hit
is phased with the common model (no ligand, no refinement, 2.5 A) exactly like the controls;
its in-phase difference coefficients get the same nuisance projection, are whitened with the
controls' per-shell scale, and the control ground state and the first r series components
(fitted by least squares on the hit's own reflections) are removed. The residual, times the
model phase, is the event map. The basis never saw a hit.

Per hit and map family, at the modelled ligand atoms (bound-state occupancy):
recovery = mean map value / mean value of an Fcalc map of the ligand alone (same reflections),
z = (mean ligand value - median background) / background sd, detection = fraction of ligand
atoms above the background 99th percentile; background = voxels within 8 A of the protein
and over 3 A from every model atom and every ligand atom. ``clutter`` is the map rms within
2 A of protein atoms over the background sd (what the series is meant to remove).

    python -m examples.datasets.mac1_ligand_fit --n 12
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import maptbx, miller, xray  # noqa: F401
import iotbx.pdb  # noqa: F401
import mmtbx.model  # noqa: F401

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from examples.datasets.mac1_dmso import open_archive
from examples.datasets.mac1_series import REF, WORK, extract
from examples.datasets.mac1_series_analysis import build_basis, hkl_keys, _nuisance, _project_out

HIT_DIR = Path(__file__).resolve().parent / "data" / "mac1_hits"
AMINO = set(iotbx.pdb.common_residue_names_amino_acid)


def fetch_hits(n: int, seed: int = 0) -> list[str]:
    z = open_archive()
    by: dict[str, list[str]] = {}
    for name in z.namelist():
        m = re.match(r"(UCSF-P\d+)/([^/]+)$", name)
        if m:
            by.setdefault(m.group(1), []).append(m.group(2))
    hits = sorted(k for k, v in by.items() if any("ligand-bound_state" in f for f in v))
    pick = sorted(np.random.default_rng(seed).choice(hits, size=min(n, len(hits)), replace=False).tolist())
    for d in pick:
        for f in by[d]:
            if f.endswith("_original.mtz") or f.endswith("ligand-bound_state.pdb") or f.endswith("phenix_refined.pdb"):
                dest = HIT_DIR / d / f
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(z.read(f"{d}/{f}"))
    return pick


def _ligand_xrs(d: str, cs):
    f = next((HIT_DIR / d).glob("*ligand-bound_state.pdb"))
    inp = iotbx.pdb.input(file_name=str(f))
    h = inp.construct_hierarchy()
    sel = h.atom_selection_cache().selection(
        "not (water or element H or element D) and not (" + " or ".join(f"resname {r}" for r in sorted(AMINO)) + ")")
    lig = h.select(sel)
    xrs = lig.extract_xray_structure(crystal_symmetry=cs)
    names = sorted({ag.resname.strip() for ag in lig.atom_groups()})
    return xrs, np.asarray(lig.atoms().extract_xyz()), names


def _target(m, fmod: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Intensity target (work mean of -log L), free value, and d/dF_model, as the model computes it."""
    import torch

    from phridge.contrib.intensity_ll.target import IntensityLogLikelihood
    from phridge.sfcalc.targets import Observations

    io = m.i_obs
    nu_np = None if m.nu is None else np.full(io.size(), m.nu, dtype=np.float64)
    obs = Observations.from_numpy(
        device=m.device, dtype=m.float_dtype, data=np.asarray(io.data(), np.float64),
        sigmas=np.asarray(io.sigmas(), np.float64), epsilon=np.asarray(io.epsilons().data().as_double(), np.float64),
        centric=np.asarray(io.centric_flags().data(), bool), alpha=np.asarray(m.sigma_a_per_refl, np.float64),
        beta=np.asarray(m.mean_i_per_refl, np.float64), r_free=np.asarray(m.r_free_flags.data(), bool), nu=nu_np)
    tgt = IntensityLogLikelihood(**({} if m.nu is None else {"nu": float(m.nu)}))
    ev = tgt.evaluate(torch.as_tensor(fmod, dtype=m.complex_dtype, device=m.torch_device), obs, compute_curvature=False)
    vf = float(ev.value_test) if ev.value_test is not None else float("nan")
    return float(ev.value), vf, np.asarray(ev.d_target_d_f_calc, np.complex128)


def likelihood_fit(d: str, B: dict, r: int, n_rounds: int = 3, atom_shell_scale: bool = False,
                   fixed_d: Optional[float] = None, power_match: bool = False,
                   sz_bins: int = 0, mtz_dir: Path = HIT_DIR) -> dict:
    """Ground state and r components as partial structure factors, fitted in the likelihood.

    F = F_atoms + k_total * D_s * (G_0 + sum_j a_j G_j), with G_0 the control ground state and
    G_j the components (in-phase coefficients on the model scale times the reference phase),
    D_s one weight per resolution shell (damps the basis where it is mostly noise) and a_j the
    crystal's amounts. (a, D) maximise the intensity likelihood on the work set (L-BFGS-B,
    D in [0, 1.5]), alternating with sigma_A refits; Stein coefficients are then taken
    relative to the full F.
    """
    from cctbx.array_family import flex
    from scipy.optimize import minimize

    from phridge.client.intensity.cli import from_files

    m = from_files(str(REF), str(mtz_dir / d / f"{d}_original.mtz"), target="intensity", device="cpu",
                   use_bulk_solvent=True, d_min=2.5)
    m.estimate_sigma_a()
    io = m.i_obs
    n = io.size()
    keys = hkl_keys(np.asarray(io.indices()))
    pos = {k: i for i, k in enumerate(B["keys"])}
    ci = np.array([pos.get(k, -1) for k in keys])
    have = ci >= 0
    cc = np.where(have, ci, 0)
    sigc = B["sig_ctrl"][B["shell"]]
    G = np.zeros((r + 1, n), complex)
    G[0, have] = (B["ground"] * B["ph_ref"])[cc[have]]
    for j in range(r):
        G[j + 1, have] = (B["Vt"][j] * sigc * B["ph_ref"])[cc[have]]
    from phridge.contrib.intensity_ll.stein import equal_count_shells

    d_sp = np.asarray(io.d_spacings().data())
    sh = equal_count_shells(1 / d_sp**2, 10)
    F_atoms = np.asarray(m.f_model.data(), np.complex128)
    kt = float(m.k_total)
    sa0 = float(np.mean(m.sigma_a_per_refl))
    t0_work, t0_free, _ = _target(m, F_atoms)
    na = 10 if atom_shell_scale else 0
    p = np.concatenate([np.zeros(r), np.ones(10), np.ones(na)])

    def fmodel(p):
        a, D = p[:r], p[r:r + 10]
        Sa = p[r + 10:][sh] if na else 1.0
        P = G[0] + (a[:, None] * G[1:]).sum(0) if r else G[0]
        return Sa * F_atoms + kt * D[sh] * P, P

    def fun(p):
        F, P = fmodel(p)
        v, _, g = _target(m, F)
        a, D = p[:r], p[r:r + 10]
        ga = np.array([np.sum(np.real(g * np.conj(kt * D[sh] * G[j + 1]))) for j in range(r)])
        gD = np.bincount(sh, np.real(g * np.conj(kt * P)), 10)
        gS = np.bincount(sh, np.real(g * np.conj(F_atoms)), 10) if na else np.zeros(0)
        return v, np.concatenate([ga, gD, gS])

    hist = []
    for _ in range(n_rounds):
        bounds = [(None, None)] * r + ([(fixed_d, fixed_d)] * 10 if fixed_d is not None else [(0.0, 1.5)] * 10) \
            + [(0.5, 1.5)] * na
        if fixed_d is not None:
            p[r:r + 10] = fixed_d
        if r or na or fixed_d is None:
            res = minimize(fun, p, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200})
            p = res.x
        F, _ = fmodel(p)
        if power_match:
            # the Stein coefficients normalize the model by the data's Wilson scale; keep the
            # augmented model's power per shell equal to the scale-fitted atomic model's
            sh20 = equal_count_shells(1 / d_sp**2, 20)
            pa = np.bincount(sh20, np.abs(F_atoms) ** 2, 20)
            pt = np.bincount(sh20, np.abs(F) ** 2, 20)
            F = F * np.sqrt(pa / pt)[sh20]
        m.f_model = io.customized_copy(data=flex.complex_double(np.ascontiguousarray(F)))
        m.estimate_sigma_a()
        hist.append(round(float(np.mean(m.sigma_a_per_refl)), 4))
    tw, tf, _ = _target(m, np.asarray(m.f_model.data()))
    resd = m.compute_all_map_coefficients(gauss_markov=False)
    stein = np.asarray(resd["stein_difference"].data(), np.complex128)
    if sz_bins:
        # Stein response per (resolution shell x sigma(I) quantile) cell instead of per shell:
        # a reflection's response depends on its own signal-to-noise against the prior
        import torch

        from phridge.contrib.intensity_ll.stein import stein_response

        Fm = np.asarray(m.f_model.data(), np.complex128)
        ph_m = Fm / np.maximum(np.abs(Fm), 1e-300)
        eps = np.asarray(io.epsilons().data().as_double(), np.float64)
        sc = np.sqrt(eps * np.asarray(m.mean_i_per_refl, np.float64))
        c = np.real(np.asarray(resd["difference"].data(), np.complex128) * np.conj(ph_m)) / sc
        sZ = np.asarray(io.sigmas(), np.float64) / sc**2
        Ec = np.abs(Fm) / sc
        sh10 = equal_count_shells(1 / d_sp**2, 10)
        cell = np.zeros(n, np.int64)
        for k in range(10):
            q = sh10 == k
            cell[q] = k * sz_bins + equal_count_shells(sZ[q], sz_bins)
        T = lambda a, dt=torch.float64: torch.as_tensor(a, dtype=dt)  # noqa: E731
        R = stein_response(T(Ec), T(np.asarray(m.sigma_a_per_refl, np.float64)), T(sZ),
                           T(np.asarray(io.centric_flags().data(), bool), torch.bool), cell, None).response.numpy()
        stein = (c / np.maximum(R, 1e-3)) * sc * ph_m
    out_c = np.zeros(B["keys"].size, complex)
    out_c[ci[have]] = stein[have]
    return {"coef_common": out_c, "a": p[:r].round(3).tolist(), "D_shell": p[r:r + 10].round(3).tolist(),
            "atom_shell_scale": p[r + 10:].round(3).tolist(),
            "sigma_a_atoms": round(sa0, 4), "sigma_a_rounds": hist,
            "R_acentric_shells": [round(float(t["R_acentric"]), 3) for t in resd["stats"].get("stein_shells", [])],
            "target_work": [round(t0_work, 5), round(tw, 5)], "target_free": [round(t0_free, 5), round(tf, 5)]}


def run(n: int, ranks: list[int], seed: int = 0, lik_ranks: tuple[int, ...] = (0, 4)) -> dict:
    from cctbx.array_family import flex

    from phridge.contrib.intensity_ll.maxent import distance_to_sites

    ctrl_ids = json.loads((Path(__file__).resolve().parent / "data" / "mac1_dmso" / "controls.json").read_text())["ids"]
    hits = fetch_hits(n, seed)
    extract(hits, 2.5, work=HIT_DIR / "coef", mtz_dir=HIT_DIR)
    B = build_basis(ctrl_ids, "stein_diff")
    Bf = build_basis(ctrl_ids, "fw_diff")
    cs = B["cs"]
    hkl, shell, ph_ref = B["hkl"], B["shell"], B["ph_ref"]
    N = hkl.shape[0]
    g = maptbx.crystal_gridding(cs.unit_cell(), d_min=2.5, resolution_factor=1 / 3, space_group_info=cs.space_group_info())
    n_real = g.n_real()
    mset = miller.set(cs, flex.miller_index([tuple(int(v) for v in r) for r in hkl]), anomalous_flag=False)
    model_sites = np.asarray(iotbx.pdb.input(file_name=str(REF)).construct_hierarchy().atoms().extract_xyz())
    prot_sites = np.asarray(iotbx.pdb.input(file_name=str(REF)).construct_hierarchy().select(
        iotbx.pdb.input(file_name=str(REF)).construct_hierarchy().atom_selection_cache().selection("protein")).atoms()
        .extract_xyz())
    d_model = distance_to_sites(model_sites, cs, n_real)
    d_prot = distance_to_sites(prot_sites, cs, n_real)

    def to_map(c_real: np.ndarray) -> np.ndarray:
        a = mset.array(data=flex.complex_double(np.ascontiguousarray(c_real * ph_ref)))
        f = a.fft_map(crystal_gridding=g)
        f.apply_volume_scaling()
        return f.real_map_unpadded().as_numpy_array()

    from examples.datasets.maxent_screen import _interp

    rows = []
    for d in hits:
        z = np.load(HIT_DIR / "coef" / f"{d}.npz")
        keys = hkl_keys(z["hkl"])
        pos = {k: i for i, k in enumerate(keys)}
        idx = np.array([pos.get(k, -1) for k in B["keys"]])
        have = idx >= 0
        ii = np.where(have, idx, 0)
        f = z["f_model"][ii]
        ph = f / np.maximum(np.abs(f), 1e-300)
        kt = float(z["k_total"])
        a = z["sigma_a"][ii] * np.abs(f) / kt
        U = np.concatenate([_nuisance(hkl, a, cs), B["EXT"]], 1)[have]
        fams: dict[str, np.ndarray] = {}
        for tag, basis, coef in (("stein", B, "stein_diff"), ("fw", Bf, "fw_diff")):
            x = np.where(have, np.real(z[coef][ii] * np.conj(ph)) / kt, 0.0)
            fams[f"{tag}"] = x
            xp = np.zeros(N)
            xp[have] = _project_out(x[have], U)
            sigc = basis["sig_ctrl"][shell]
            y = (xp - basis["ground"]) / sigc - basis["ybar"]
            fams[f"{tag}-ground"] = np.where(have, y * sigc, 0.0)
            for r in ranks:
                V = basis["Vt"][:r][:, have]
                coef_r, *_ = np.linalg.lstsq(V.T, y[have], rcond=None)
                e = np.zeros(N)
                e[have] = y[have] - V.T @ coef_r
                fams[f"{tag}-ground-series{r}"] = e * sigc
        lik_info = {}
        for r in lik_ranks:
            for tag, kw in (("", {}), ("-atomD", {"atom_shell_scale": True})):
                L = likelihood_fit(d, B, r, **kw)
                xl = np.real(L["coef_common"] * np.conj(ph_ref)) / kt
                fams[f"likelihood-r{r}{tag}"] = xl
                xlp = np.zeros(N)
                xlp[have] = _project_out(xl[have], U)
                fams[f"likelihood-r{r}{tag}-proj"] = xlp
                lik_info[f"{r}{tag}"] = {k: v for k, v in L.items() if k != "coef_common"}
        lig_xrs, lig_xyz, lig_names = _ligand_xrs(d, cs)
        truth = to_map(np.real(np.asarray(mset.structure_factors_from_scatterers(lig_xrs, algorithm="direct")
                                          .f_calc().data()) * np.conj(ph_ref)) * 2.0)
        t_lig = float(np.mean(_interp(truth, cs, lig_xyz)))
        d_lig = distance_to_sites(lig_xyz, cs, n_real)
        bg = (d_prot < 8.0) & (d_model > 3.0) & (d_lig > 3.0)
        near = d_prot < 2.0
        row = {"id": d, "ligands": lig_names, "n_ligand_atoms": int(len(lig_xyz)),
               "occupancy": round(float(np.mean(lig_xrs.scatterers().extract_occupancies())), 2),
               "n_common_present": int(have.sum()), "likelihood_fit": lik_info, "families": {}}
        for name, c in fams.items():
            mp = to_map(c)
            b = mp[bg]
            mu, sd = float(np.median(b)), float(b.std())
            v = _interp(mp, cs, lig_xyz)
            row["families"][name] = {"bg_sd": round(sd, 4), "ligand_mean": round(float(np.mean(v)), 4),
                                     "near_rms": round(float(np.sqrt(np.mean((mp[near] - mu) ** 2))), 4),"recovery": round(float(np.mean(v)) / t_lig, 3),
                                     "z": round((float(np.mean(v)) - mu) / sd, 2),
                                     "detect_1pct": round(float(np.mean(v > np.quantile(b, 0.99))), 3),
                                     "clutter": round(float(np.sqrt(np.mean((mp[near] - mu) ** 2))) / sd, 2)}
        rows.append(row)
        print(f"{d} {','.join(lig_names):<8} atoms {row['n_ligand_atoms']:3d} occ {row['occupancy']:.2f}  " + "  ".join(
            f"{k} z {v['z']:5.2f} det {v['detect_1pct']:.2f}" for k, v in row["families"].items()
            if k in ("stein", "stein-ground", "stein-ground-series4") or k.startswith("likelihood")), flush=True)
        for r_, info in lik_info.items():
            print(f"    likelihood r={r_}: sigma_A {info['sigma_a_atoms']} -> {info['sigma_a_rounds']}, "
                  f"work {info['target_work']}, free {info['target_free']}, a {info['a']}, D {info['D_shell']}",
                  flush=True)
    summary = {}
    for name in rows[0]["families"]:
        vals = {m: np.median([r["families"][name][m] for r in rows]) for m in ("recovery", "z", "detect_1pct", "clutter")}
        summary[name] = {k: round(float(v), 3) for k, v in vals.items()}
    out = {"hits": rows, "summary_median": summary, "ranks": ranks,
           "control_eigenvalues": B["lam"][:8].round(3).tolist()}
    (HIT_DIR / "ligand_fit_likelihood.json").write_text(json.dumps(out, indent=1) + "\n")
    print("median over hits:")
    for k, v in summary.items():
        print(f"  {k:<26} recovery {v['recovery']:.2f}  z {v['z']:5.2f}  detect@1% {v['detect_1pct']:.2f}  clutter {v['clutter']:.2f}")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fit the Mac1 control series to liganded crystals")
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--ranks", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    run(args.n, args.ranks, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
