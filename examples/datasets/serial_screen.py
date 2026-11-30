"""Omit and difference-map screen on weak serial datasets, deposited model used as is.

Model preparation (no refinement):
* alternate conformations stripped: per residue the highest-occupancy conformer (A on ties) is kept at
  occupancy 1; deleted-conformer atoms more than 0.7 A from every kept atom are a truth set, and the
  kept atoms that moved are scored for negative density;
* variant ``a``: ligands, chromophores, metals and ions removed, waters kept; ``b``: waters removed too.

Feature classes: ``water``, ``ion`` (single-atom hets), ``ligand`` (multi-atom hets, chromophores),
``alt`` (stripped conformers). Each class's groups (residues) are split at random into fold 1 and
fold 2; background voxels are split by fractional x. Anything fitted on one fold is scored on the other.

Maps: ``fw`` French-Wilson mFo-DFc; ``tweedie``; ``stein``; ``tweedie_phi`` Tweedie / phi(B(x));
``newton`` damped Newton k sA g / ((1-lam) H_obs + lam P) with lam fitted on the other fold;
``gm`` the Gauss-Markov matched filter on the Stein coefficients (B-bank, interpolated per voxel with
the local model B), whose z-map is the detection map; ``bayes_i`` / ``bayes_ii`` Bayes-damped heights
(visible fraction q2 P/(1+q2 P) times the GM height) with noise-only / noise-plus-clutter sigma2 and
q2 set by empirical Bayes on the other fold.

Detection: each map is z-scored on the background (within 8 A of protein, over 2.5 A from every
deposited atom); the threshold is the random-field level where the expected Euler characteristic
over the background equals 0.05, with smoothness from the gradient variance.
Heights: bias and RMSE against the Fcalc map of the omitted atoms (e/A^3 and fractional occupancy).
Effective resolution: per-shell correlation with the in-phase truth over its noise-free ceiling;
resolution where it falls to 0.5 and 0.25 (interpolated in 1/d^2).

    python -m examples.datasets.serial_screen 7bhk 6pry 9sig 9rrl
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

from examples.datasets.deposited_intensities import fetch
from examples.datasets.maxent_screen import _grid_map, _interp
from examples.datasets.stein_ligand_benchmark import french_wilson_maps

OUT = Path(__file__).resolve().parent / "data" / "serial_screen"
LAMS = (0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 1.0)
CLASSES = ("water", "ion", "ligand", "alt")
N_SHELL = 20


def _elem(a) -> str:
    e = a.element.strip().upper() or a.name.strip()[:1].upper()
    return e[:1] + e[1:].lower()


def strip_altlocs(h):
    """Keep the highest-occupancy conformer per residue (A on ties) at occupancy 1."""
    from scipy.spatial import cKDTree

    h = h.deep_copy()
    deleted, kept_moved = [], []
    for rg in h.residue_groups():
        ags = [ag for ag in rg.atom_groups() if ag.altloc.strip()]
        if len(ags) < 2:
            for ag in ags:
                ag.altloc = ""
            continue
        occ = {ag.altloc: float(np.mean([a.occ for a in ag.atoms()])) for ag in ags}
        best = sorted(occ, key=lambda k: (-occ[k], k))[0]
        keep = next(ag for ag in ags if ag.altloc == best)
        tree = cKDTree(np.array([a.xyz for a in keep.atoms()]))
        gid = f"alt:{rg.parent().id}:{rg.resseq.strip()}"
        for ag in ags:
            if ag is keep:
                continue
            for a in ag.atoms():
                if tree.query(a.xyz)[0] > 0.7 and _elem(a) not in ("H", "D"):
                    deleted.append(dict(xyz=a.xyz, b=a.b, occ=a.occ, el=_elem(a), cls="alt", gid=gid))
            dtree = cKDTree(np.array([a.xyz for a in ag.atoms()]))
            for a in keep.atoms():
                if dtree.query(a.xyz)[0] > 0.7 and _elem(a) not in ("H", "D"):
                    kept_moved.append(a.xyz)
            rg.remove_atom_group(ag)
        keep.altloc = ""
        for a in keep.atoms():
            a.occ = 1.0
    return h, deleted, kept_moved


def _xrs(rows, cs):
    xs = xray.structure(crystal_symmetry=cs)
    for r in rows:
        xs.add_scatterer(xray.scatterer(label=r["el"], site=cs.unit_cell().fractionalize(tuple(r["xyz"])),
                                        u=r["b"] / (8 * np.pi**2), occupancy=r["occ"], scattering_type=r["el"]))
    return xs


def rf_threshold(z: np.ndarray, mask: np.ndarray, cs, n_real, expected_ec: float = 0.05) -> tuple[float, float]:
    """Random-field threshold (3D Gaussian EC density) over the masked volume; returns (u, fwhm)."""
    from scipy.optimize import brentq

    abc = np.array(cs.unit_cell().parameters()[:3])
    lam = []
    for ax in range(3):
        dz = (np.roll(z, -1, ax) - z) / (abc[ax] / n_real[ax])
        lam.append(float(np.var(dz[mask])))
    fwhm = np.sqrt(4 * np.log(2) / np.array(lam))
    vol = mask.sum() * cs.unit_cell().volume() / np.prod(n_real)
    resels = vol / np.prod(fwhm)

    def ec(u):
        return resels * (4 * np.log(2)) ** 1.5 / (2 * np.pi) ** 2 * (u**2 - 1) * np.exp(-u**2 / 2) - expected_ec

    return float(brentq(ec, 1.5, 12.0)), float(np.mean(fwhm))


def run_variant(pid: str, variant: str, out_dir: Path, seed: int = 0, client: str = "model") -> dict:
    from cctbx.array_family import flex
    from scipy import ndimage
    from scipy.spatial import cKDTree

    from phridge.client.intensity.cli import from_files
    from phridge.contrib.intensity_ll.maxent import _expanded_sites, distance_to_sites, grid_cart

    rng = np.random.default_rng(seed)
    pdb_path, mtz_path = fetch(pid)
    inp = iotbx.pdb.input(file_name=str(pdb_path))
    cs = inp.crystal_symmetry()
    h0 = inp.construct_hierarchy()
    h0 = h0.select(h0.atom_selection_cache().selection("not (element H or element D)"))
    deposited_xyz = np.asarray(h0.atoms().extract_xyz())
    hs, deleted, kept_moved = strip_altlocs(h0)
    asc = hs.atom_selection_cache()
    is_prot, is_wat = asc.selection("protein"), asc.selection("water")
    model = hs.select(is_prot | is_wat if variant == "a" else is_prot)
    model_path = out_dir / f"{pid}_{variant}.pdb"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.write_pdb_file(str(model_path), crystal_symmetry=cs)

    rows = list(deleted)
    removed = hs.select(~(is_prot | is_wat)) if variant == "a" else hs.select(~is_prot)
    for ch in removed.chains():
        for rg in ch.residue_groups():
            for ag in rg.atom_groups():
                at = [a for a in ag.atoms() if _elem(a) not in ("H", "D")]
                if not at:
                    continue
                wat = ag.resname.strip() in ("HOH", "WAT", "DOD")
                cls = "water" if wat else ("ion" if len(at) == 1 else "ligand")
                for a in at:
                    rows.append(dict(xyz=a.xyz, b=a.b, occ=a.occ, el=_elem(a), cls=cls,
                                     gid=f"{cls}:{ch.id}:{rg.resseq.strip()}:{ag.resname.strip()}"))
    gids = sorted({r["gid"] for r in rows})
    perm = {g: i for i, g in zip(rng.permutation(len(gids)), gids)}
    fold_of_gid = {}
    for cls in CLASSES:   # alternate folds within each class, in random order
        gs = sorted([g for g in gids if g.startswith(cls + ":")], key=lambda g: perm[g])
        for i, g in enumerate(gs):
            fold_of_gid[g] = i % 2
    for r in rows:
        r["fold"] = fold_of_gid[r["gid"]]
    xyz = np.array([r["xyz"] for r in rows])
    cls_arr = np.array([r["cls"] for r in rows])
    fold_arr = np.array([r["fold"] for r in rows])
    occ_arr = np.array([r["occ"] for r in rows])

    if client == "engine":
        from examples.datasets.engine_client import engine_fit

        m, res = engine_fit(model_path, mtz_path, maps={"gauss_markov": False})
    else:
        m = from_files(str(model_path), str(mtz_path), target="intensity", device="cpu", use_bulk_solvent=True)
        m.estimate_sigma_a()
        res = m.compute_all_map_coefficients(gauss_markov=False)
    _, fw_diff, _ = french_wilson_maps(m)
    io = m.i_obs
    n = io.size()
    C = lambda k: np.asarray(res[k].data(), np.complex128)  # noqa: E731
    fm = np.asarray(m.f_model.data(), np.complex128)
    ph = fm / np.maximum(np.abs(fm), 1e-300)
    sa = np.asarray(m.sigma_a_per_refl, np.float64)
    eps = np.asarray(io.epsilons().data().as_double(), np.float64)
    sw = np.asarray(m.mean_i_per_refl, np.float64)
    cen = np.asarray(io.centric_flags().data(), bool)
    d = np.asarray(io.d_spacings().data(), np.float64)
    s2 = 1 / d**2
    edges = np.quantile(s2, np.linspace(0, 1, N_SHELL + 1)[1:-1])
    shell = np.searchsorted(edges, s2)

    pr = np.asarray(io.match_indices(fw_diff).pairs())
    fwd = np.zeros(n, complex)
    fwd[pr[:, 0]] = np.asarray(fw_diff.data())[pr[:, 1]]
    tw, stein, grad = C("difference"), C("stein_difference"), C("gradient")
    g = np.real(grad * np.conj(ph))
    H = np.maximum(np.asarray(res["curvature"].data(), np.float64), 0.0)
    k_ = np.where(cen, 1.0, 2.0)
    # prior precision of the in-phase deviation: beta is 1 - sigma_A^2 when tied, fitted when free
    beta_n = getattr(m, "beta_norm", None)
    beta_n = (1 - sa**2) if beta_n is None else np.asarray(beta_n, np.float64)
    P_prior = np.where(cen, sa**2, 4 * sa**2) / (beta_n * eps * sw)
    R_h = np.asarray(res["stein_response"].data(), np.float64)
    R_inf = np.where(cen, 1.0, 0.5)

    def newton(lam):
        return k_ * sa * g / ((1 - lam) * H + lam * P_prior) * ph

    checks = {"tweedie_equals_scaled_gradient_corr": round(float(np.corrcoef(k_ * sa * g / P_prior, np.real(tw * np.conj(ph)))[0, 1]), 6),
              "newton_lam1_equals_tweedie_max_rel": float(np.max(np.abs(newton(1.0) - tw)) / np.max(np.abs(tw)))}
    # whitening within the groups on which R is constant makes stein and tweedie identical
    wd = 0.0
    Rk = np.round(R_h, 12)
    for r in np.unique(Rk):
        q = Rk == r
        a1, a2 = stein[q] / np.sqrt(np.mean(np.abs(stein[q]) ** 2)), tw[q] / np.sqrt(np.mean(np.abs(tw[q]) ** 2))
        wd = max(wd, float(np.max(np.abs(a1 - a2))))
    checks["whitened_stein_vs_tweedie_max_abs_diff"] = wd

    def fcalc(rows_):
        return np.asarray(io.structure_factors_from_scatterers(_xrs(rows_, cs), algorithm="fft").f_calc().data(), np.complex128)

    truth = fcalc(rows)
    truth_fold = [fcalc([r for r in rows if r["fold"] == f]) for f in (0, 1)]
    # absolute scale of the coefficients: F_model against Fcalc of the model, d < 6 A
    fc_model = np.asarray(io.structure_factors_from_scatterers(model.extract_xray_structure(crystal_symmetry=cs),
                                                               algorithm="fft").f_calc().data(), np.complex128)
    hi = d < 6.0
    k_abs = float(np.real(np.vdot(fc_model[hi], fm[hi])) / np.vdot(fc_model[hi], fc_model[hi]).real)

    g_ = maptbx.crystal_gridding(cs.unit_cell(), d_min=float(d.min()), resolution_factor=min(0.5, max(1 / 3, 0.4 / float(d.min()))),
                                 space_group_info=cs.space_group_info())
    n_real = g_.n_real()
    mxyz = np.asarray(model.atoms().extract_xyz())
    mb = np.asarray(model.atoms().extract_b())
    prot_xyz = np.asarray(model.select(model.atom_selection_cache().selection("protein")).atoms().extract_xyz())
    bg = (distance_to_sites(prot_xyz, cs, n_real) < 8.0) & (distance_to_sites(deposited_xyz, cs, n_real) > 2.5)
    bg_fold = [bg.copy(), bg.copy()]
    half = n_real[0] // 2
    bg_fold[0][half:] = False
    bg_fold[1][:half] = False
    voxel_vol = cs.unit_cell().volume() / np.prod(n_real)
    tree_m = cKDTree(_expanded_sites(mxyz, cs))
    _, idx = tree_m.query(grid_cart(cs, n_real), k=1)
    b_field = mb[idx % len(mxyz)].reshape(n_real)
    _, idx_p = tree_m.query(xyz, k=1)
    b_probe = mb[idx_p % len(mxyz)]

    def to_arr(c):
        return io.customized_copy(data=flex.complex_double(np.ascontiguousarray(c)), sigmas=None, observation_type=None)

    def gm(c):
        return _grid_map(to_arr(c), cs, n_real)

    t_at = _interp(gm(truth), cs, xyz)          # e/A^3, the omit truth at each probe atom

    # ---- B-bank for the Gauss-Markov matched filter and the Bayes-damped heights
    b_bank = np.unique(np.round(np.quantile(mb, np.linspace(0, 1, 7)), 1))
    p1 = io.expand_to_p1()
    d_p1 = np.asarray(p1.d_spacings().data(), np.float64)
    shell_p1 = np.searchsorted(edges, 1 / d_p1**2)
    V = cs.unit_cell().volume()
    tot = np.array([np.mean(np.abs(stein[shell == s]) ** 2) / 2 for s in range(N_SHELL)])
    feat = np.array([np.mean((k_abs * 2 * np.real(truth[shell == s] * np.conj(ph[shell == s]))) ** 2) / 2 for s in range(N_SHELL)])
    noise_frac = np.array([np.clip(1 - np.mean(R_h[shell == s] / R_inf[shell == s]), 0.02, 1.0) for s in range(N_SHELL)])
    sig2 = {"i": tot * noise_frac, "ii": np.maximum(tot - feat, tot * noise_frac)}
    bank = {}
    gm_height = {}
    gm_z = np.zeros(n_real)
    wsum = np.zeros(n_real)
    gm_h_ii = None
    for vv, s2v in sig2.items():
        acc_h = np.zeros(n_real)
        rows_b = []
        for bi, B in enumerate(b_bank):
            a = np.exp(-(B + 8.0) * s2 / 4)
            a_p1 = np.exp(-(B + 8.0) / d_p1**2 / 4)
            A_map = 2 / V * float(a_p1.sum())
            Pv = float(np.sum(a_p1**2 / s2v[shell_p1]))
            mp = gm((float(a_p1.sum()) / Pv) * a / s2v[shell] * stein)
            w = np.interp(b_field, b_bank, np.eye(len(b_bank))[bi]) if len(b_bank) > 1 else np.ones(n_real)
            acc_h += w * mp
            vbg = float(np.var(mp[bg]))
            if vv == "ii":
                gm_z += w * (mp - np.median(mp[bg])) / np.sqrt(vbg)
                wsum += w
            rows_b.append(dict(B=float(B), A_map=A_map, P=Pv, var_bg=vbg, var_model=A_map**2 / Pv))
            del mp
        bank[vv] = rows_b
        gm_height[vv] = _interp(acc_h, cs, xyz)
        if vv == "ii":
            gm_h_ii = acc_h
        del acc_h
    kappa = float(np.median([r["var_bg"] / r["var_model"] for r in bank["ii"]]))

    def bank_at(vv, key, B):
        return np.interp(B, b_bank, [r[key] for r in bank[vv]])

    # ---- maps, detection and heights
    phi_grid = np.linspace(2.0, 150.0, 75)
    phi = np.array([np.sum(R_h * np.exp(-(B + 8.0) * s2 / 4)) / np.sum(np.exp(-(B + 8.0) * s2 / 4)) for B in phi_grid])

    heights: dict[str, np.ndarray] = {}
    detect: dict[str, dict] = {}

    def score_map(name, mp):
        mu = float(np.median(mp[bg]))
        sd = float(np.std(mp[bg]))
        z = (mp - mu) / sd
        u, fwhm = rf_threshold(z, bg, cs, n_real)
        zp = _interp(z, cs, xyz)
        row = {"rf_threshold": round(u, 2), "fwhm": round(fwhm, 2), "folds": []}
        for f in (0, 1):
            _, nl = ndimage.label((z > u) & bg_fold[f], structure=np.ones((3, 3, 3)))
            vol = bg_fold[f].sum() * voxel_vol
            det = {c: [round(float(np.mean(zp[(cls_arr == c) & (fold_arr == f)] > u)), 3), int(np.sum((cls_arr == c) & (fold_arr == f)))]
                   for c in CLASSES if np.any((cls_arr == c) & (fold_arr == f))}
            row["folds"].append({"false_peaks": int(nl), "false_per_1000A3": round(nl / vol * 1000, 3), "detect": det})
        if kept_moved:
            row["kept_moved_z"] = round(float(np.mean(_interp(z, cs, np.array(kept_moved)))), 2)
        detect[name] = row

    for name, c in (("fw", fwd), ("tweedie", tw), ("stein", stein)):
        mp = gm(c)
        score_map(name, mp)
        heights[name] = _interp(mp, cs, xyz) / k_abs
        if name == "tweedie":
            tw_phi = mp / np.interp(b_field, phi_grid, phi)
            score_map("tweedie_phi", tw_phi)
            heights["tweedie_phi"] = _interp(tw_phi, cs, xyz) / k_abs
            del tw_phi
        del mp
    score_map("gm", gm_z / np.maximum(wsum, 1e-12))
    del gm_z, wsum

    newton_h = {}
    for lam in LAMS:
        mp = gm(newton(lam))
        newton_h[lam] = _interp(mp, cs, xyz) / k_abs
        if lam in (0.25, 0.5):
            score_map(f"newton_{lam:g}", mp)
        del mp

    def rmse(est, sel):
        return float(np.sqrt(np.mean((est[sel] - t_at[sel]) ** 2)))

    def level_newton(lam, B):
        """Newton height over the Stein (GM-scale) height for a template feature of B."""
        a = np.exp(-(B + 8.0) * s2 / 4)
        r = R_h * P_prior / ((1 - lam) * H + lam * P_prior)
        r = np.where(np.isfinite(r), r, 0.0)
        return float(np.sum(a * r) / np.sum(a))

    q_table = {}
    est = {k: np.full(len(rows), np.nan) for k in ("newton_trial", "bayes_i", "bayes_ii")}
    for c in CLASSES:
        sel_c = cls_arr == c
        if sel_c.sum() < 2:
            continue
        Bmed = float(np.median(b_probe[sel_c]))
        q_table[c] = {"n_atoms": [int(np.sum(sel_c & (fold_arr == f))) for f in (0, 1)], "B_local_median": round(Bmed, 1)}
        for f in (0, 1):
            fit, aud = sel_c & (fold_arr == f), sel_c & (fold_arr == 1 - f)
            if fit.sum() == 0 or aud.sum() == 0:
                continue
            lam_fit = min(LAMS, key=lambda l_: rmse(newton_h[l_], fit))
            lam_aud = min(LAMS, key=lambda l_: rmse(newton_h[l_], aud))
            est["newton_trial"][aud] = newton_h[lam_fit][aud]
            out_f = {"lam_fit": lam_fit, "lam_audit_best": lam_aud}
            for vv in ("i", "ii"):
                hgm = gm_height[vv] / k_abs
                vbg = bank_at(vv, "var_bg", b_probe) / k_abs**2
                qH2 = max(float(np.mean(hgm[fit] ** 2) - np.mean(vbg[fit])), 1e-8)   # empirical Bayes on the fit fold
                vmod = kappa * bank_at(vv, "var_model", b_probe) / k_abs**2
                est[f"bayes_{vv}"][aud] = (qH2 / (qH2 + vmod) * hgm)[aud]
                grid = np.geomspace(1e-4, 1e2, 121) * qH2
                q_or = float(grid[np.argmin([rmse(qq / (qq + vmod) * hgm, aud) for qq in grid])])
                vB = float(kappa * bank_at(vv, "var_model", Bmed) / k_abs**2)
                out_f[f"q_H_eb_{vv}"] = round(float(np.sqrt(qH2)), 4)
                out_f[f"q_H_audit_best_{vv}"] = round(float(np.sqrt(q_or)), 4)
                out_f[f"visible_fraction_{vv}"] = round(qH2 / (qH2 + vB), 3)
                if vv == "ii":
                    L = level_newton(lam_aud, Bmed)
                    out_f["newton_level_audit_best"] = round(L, 3)
                    out_f["q_H_newton_audit_best"] = round(float(np.sqrt(L / (1 - L) * vB)), 4) if L < 1 else "inf"
                    Lf = level_newton(lam_fit, Bmed)
                    out_f["q_H_newton_fit"] = round(float(np.sqrt(Lf / (1 - Lf) * vB)), 4) if Lf < 1 else "inf"
            q_table[c][f"fit_on_fold{f + 1}"] = out_f
    heights.update(est)
    for lam in (0.25, 0.5):
        heights[f"newton_{lam:g}"] = newton_h[lam]

    height_stats = {}
    for name, h_ in heights.items():
        height_stats[name] = {}
        for c in CLASSES:
            row = {}
            for f in (0, 1):
                sel = (cls_arr == c) & (fold_arr == f) & np.isfinite(h_)
                if sel.sum() == 0:
                    continue
                e_ = h_[sel] - t_at[sel]
                occ_est = occ_arr[sel] * h_[sel] / np.maximum(t_at[sel], 1e-6)
                row[f"fold{f + 1}"] = {"n": int(sel.sum()), "bias": round(float(e_.mean()), 4), "rmse": round(float(np.sqrt(np.mean(e_**2))), 4),
                                       "truth_mean": round(float(t_at[sel].mean()), 4),
                                       "occ_bias": round(float(np.mean(occ_est - occ_arr[sel])), 3),
                                       "occ_rmse": round(float(np.sqrt(np.mean((occ_est - occ_arr[sel]) ** 2))), 3)}
            if row:
                height_stats[name][c] = row

    # effective resolution, per fold truth; per-shell gains (stein, bayes) share tweedie's curve
    sf_from = {}
    tw_phi = gm(tw) / np.interp(b_field, phi_grid, phi)
    for name, mp in (("tweedie_phi", tw_phi), ("gm", gm_h_ii)):
        fl = flex.double(np.ascontiguousarray(mp))
        fl.reshape(flex.grid(mp.shape))
        sf = io.structure_factors_from_map(map=fl, use_scale=True, anomalous_flag=False, use_sg=True)
        sf_from[name] = np.asarray(sf.data(), np.complex128)
        del fl
    del tw_phi, gm_h_ii
    eff = {}
    ds = np.array([float(np.median(d[shell == s])) for s in range(N_SHELL)])
    for name, c in (("fw", fwd), ("tweedie", tw), ("newton_0.25", newton(0.25)), *sf_from.items()):
        eff[name] = {}
        for f in (0, 1):
            tf = truth_fold[f]
            t_in = 2 * np.real(tf * np.conj(ph)) * ph
            r_ = []
            for s in range(N_SHELL):
                q = shell == s

                def cc(a, b_):
                    den = np.sqrt(np.vdot(a[q], a[q]).real * np.vdot(b_[q], b_[q]).real)
                    return float(np.real(np.vdot(a[q], b_[q])) / den) if den > 0 else np.nan
                ceil = cc(t_in, tf)
                r_.append(cc(c, tf) / ceil if ceil > 0 else np.nan)
            r_ = np.array(r_)

            def cross(level):
                # highest-resolution shell still at or above the level, interpolated to the next shell;
                # low-resolution shells can sit below it (bulk solvent, clutter) and are not a cut-off
                above = np.flatnonzero(r_ >= level)
                if not above.size:
                    return None
                i = above[-1]
                if i == N_SHELL - 1 or not np.isfinite(r_[i + 1]):
                    return round(float(ds[i]), 3)
                x0, x1 = 1 / ds[i] ** 2, 1 / ds[i + 1] ** 2
                t = (r_[i] - level) / (r_[i] - r_[i + 1])
                return round(float(1 / np.sqrt(x0 + t * (x1 - x0))), 3)
            eff[name][f"fold{f + 1}"] = {"ratio": [round(float(x), 3) for x in r_], "d_at_0.5": cross(0.5), "d_at_0.25": cross(0.25)}

    out = {"pdb_id": pid, "variant": variant, "client": client, "engine": getattr(m, "info", None), "n_refl": n, "d_min": round(float(d.min()), 3), "sigma_a_mean": round(float(sa.mean()), 3),
           "k_abs": round(k_abs, 4), "kappa": round(kappa, 3), "b_bank": [float(b) for b in b_bank],
           "probes": {c: int(np.sum(cls_arr == c)) for c in CLASSES}, "kept_moved_atoms": len(kept_moved),
           "noise_fraction_by_shell": [round(float(x), 3) for x in noise_frac], "shell_d": [round(float(x), 2) for x in ds],
           "checks": checks, "detection": detect, "heights": height_stats, "q2": q_table, "effective_resolution": eff}
    (out_dir / f"{pid}_{variant}.json").write_text(json.dumps(out, indent=1) + "\n")
    np.savez_compressed(out_dir / f"{pid}_{variant}_probes.npz", xyz=xyz, cls=cls_arr, fold=fold_arr, occ=occ_arr, b_local=b_probe,
                        truth=t_at, **{f"h_{k}": v for k, v in heights.items()}, **{f"gm_{k}": v for k, v in gm_height.items()})
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Omit/difference-map screen on weak serial datasets")
    p.add_argument("ids", nargs="*", default=["7bhk", "6pry", "9sig", "9rrl"])
    p.add_argument("--variants", nargs="*", default=["a", "b"])
    p.add_argument("--client", choices=["model", "engine"], default="model",
                   help="model: isotropic IntensityModel; engine: IntensityFModel nuisance fit (anisotropy, free beta)")
    args = p.parse_args(argv)
    out_root = OUT if args.client == "model" else OUT.parent / "serial_screen_engine"
    out_root.mkdir(parents=True, exist_ok=True)
    for pid in args.ids:
        for v in args.variants:
            try:
                o = run_variant(pid, v, out_root, client=args.client)
            except Exception as e:
                import traceback

                traceback.print_exc()
                print(f"{pid} {v}: failed: {type(e).__name__}: {e}", flush=True)
                continue
            print(f"{pid} {v}: probes {o['probes']} k_abs {o['k_abs']} kappa {o['kappa']} checks {o['checks']}", flush=True)
            for k, r in o["detection"].items():
                print(f"  det {k:<12} u {r['rf_threshold']:.2f} " + " | ".join(
                    f"F{i + 1} false {fr['false_peaks']} det {fr['detect']}" for i, fr in enumerate(r["folds"])), flush=True)
            for k, r in o["heights"].items():
                print(f"  hgt {k:<12} " + " ".join(f"{c}:{','.join(str(v['bias']) + '/' + str(v['rmse']) for v in cr.values())}" for c, cr in r.items()), flush=True)
            print("  q2 " + json.dumps(o["q2"]), flush=True)
            print("  effres " + " ".join(f"{k}:{v['fold1']['d_at_0.25']}/{v['fold2']['d_at_0.25']}" for k, v in o["effective_resolution"].items()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
