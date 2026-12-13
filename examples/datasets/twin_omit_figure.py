"""Omit maps of a ligand in a really twinned crystal: twin Stein against least-squares detwinned maps.

Default entry 8ak5 (Sirt6 + ADP-ribose, P6_3, twin law -k,-h,-l, deposited fraction 0.298, 2.12 A).
Both ADP-ribose copies (AR6) are omitted; everything else in the deposited model is kept, alternate
conformations stripped to the major one.

Model side: the isotropic client fits overall k, k_sol and B_sol against the twinned intensities
as if untwinned (twinning leaves the Wilson scale unchanged); F_model is then evaluated on the
measured set plus the unmeasured twin mates. The twin fraction is the maximum of the twinned pair likelihood
(the data-only H-test estimate is reported alongside).

Maps (model phases throughout):

* ``twin Stein``  pair-likelihood Tweedie coefficients with the 2x2 Stein correction, sigma_A fitted
  against the twinned likelihood on the twin-consistent free set;
* ``least squares``  the classic twin-refinement maps: intensities partitioned by the model's share
  (proportional detwinning, J_h = y_h |Fc_h|^2 / (W|Fc|^2)_h), then unweighted Fo - Fc and 2Fo - Fc.

Figure: sections through the least-squares plane of one ligand copy, averaged over +-0.5 A, on a
shared e/A^3 scale per row (difference maps on top, full maps below), with the present model atoms
near the plane drawn as sticks; the right-hand panel is Stein minus the least-squares map scaled onto it.

    python -m examples.datasets.twin_omit_figure            # 8ak5, chain A AR6
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import maptbx, xray  # noqa: F401
import iotbx.pdb  # noqa: F401
import mmtbx.model  # noqa: F401

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from examples.datasets.deposited_intensities import ENTRIES, fetch
from examples.datasets.maxent_screen import _grid_map, _interp

OUT = Path(__file__).resolve().parent / "data" / "twin_figure"
NOT_H = "not (element H or element D)"


def main(argv: list[str] | None = None) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cctbx.array_family import flex
    from scipy.spatial import cKDTree

    from examples.datasets.serial_screen import strip_altlocs
    from phridge.client.intensity.cli import from_files
    from phridge.contrib.intensity_ll import twin
    from phridge.contrib.intensity_ll.stein import equal_count_shells

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("pdb_id", nargs="?", default="8ak5")
    p.add_argument("--ligand", default="AR6")
    p.add_argument("--chain", default="A", help="ligand copy drawn in the figure")
    p.add_argument("--n-shells", type=int, default=20)
    p.add_argument("--n-free-shells", type=int, default=10)
    p.add_argument("--shake", type=float, default=0.0, help="rms coordinate shake (A) of the omit model, Gaussian, seeded")
    p.add_argument("--b-mode", choices=["as_is", "residue", "flat"], default="as_is",
                   help="B-factor debiasing of the omit model: per-residue mean, or one overall mean")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--floors", type=float, nargs="*", default=[0.25],
                   help="extra Stein response floors (the default 0.05 is always computed); saved for the views script")
    args = p.parse_args(argv)
    pid, lig = args.pdb_id.lower(), args.ligand
    entry = ENTRIES[pid]
    law = entry.twin_law
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    pdb_path, mtz_path = fetch(pid)
    inp = iotbx.pdb.input(file_name=str(pdb_path))
    cs = inp.crystal_symmetry()
    h0 = inp.construct_hierarchy()
    h0 = h0.select(h0.atom_selection_cache().selection(NOT_H))
    hs, _, _ = strip_altlocs(h0)
    asc = hs.atom_selection_cache()
    lig_sel = asc.selection(f"resname {lig}")
    model = hs.select(~lig_sel)
    ligand_all = hs.select(lig_sel)
    drawn = hs.select(asc.selection(f"resname {lig} and chain {args.chain}"))
    # the model the maps are phased from: optionally shaken and with B factors debiased, so it no
    # longer carries the deposited refinement's memory of the ligand and of the data's noise.
    # Truth, present-atom read-outs and the drawn context stay on the deposited coordinates.
    tag = "" if (args.shake == 0 and args.b_mode == "as_is") else f"_shake{args.shake:g}_b{args.b_mode}_s{args.seed}"
    work = model.deep_copy()
    if args.shake > 0:
        from cctbx.array_family import flex as _flex

        rng = np.random.default_rng(args.seed)
        xyz_w = np.asarray(work.atoms().extract_xyz())
        xyz_w = xyz_w + rng.normal(0.0, args.shake / np.sqrt(3.0), xyz_w.shape)
        work.atoms().set_xyz(_flex.vec3_double([tuple(r) for r in xyz_w]))
    if args.b_mode != "as_is":
        from cctbx.array_family import flex as _flex

        b = np.asarray(work.atoms().extract_b())
        if args.b_mode == "flat":
            b[:] = b.mean()
        else:
            keys = np.array([f"{a.parent().parent().parent().id}:{a.parent().parent().resseq}" for a in work.atoms()])
            for k_ in np.unique(keys):
                b[keys == k_] = b[keys == k_].mean()
        work.atoms().set_b(_flex.double(b))
    model_path = OUT / f"{pid}_omit_{lig}{tag}.pdb"
    work.write_pdb_file(str(model_path), crystal_symmetry=cs)
    xyz = np.asarray(drawn.atoms().extract_xyz())

    m = from_files(str(model_path), str(mtz_path), target="intensity", device="cpu", use_bulk_solvent=True)
    m.estimate_sigma_a()
    io = m.i_obs
    n = io.size()
    ext, mate, n_meas = twin.extend_with_mates(io, law)
    n_ext = ext.size()
    f_ext = m.f_model_on(ext)
    d_ext = np.asarray(ext.d_spacings().data(), np.float64)
    s2_ext = 1 / d_ext**2
    eps_ext = np.asarray(ext.epsilons().data().as_double(), np.float64)
    cen_ext = np.asarray(ext.centric_flags().data(), bool)

    # Wilson normalization on the extended set (twinning leaves <I/eps> per shell unchanged)
    sw = np.asarray(m.mean_i_per_refl, np.float64)
    s2 = s2_ext[:n]
    o = np.argsort(s2)
    sw_ext = np.concatenate([sw, np.interp(s2_ext[n:], s2[o], sw[o])])
    scale = eps_ext * sw_ext

    # twin fraction: maximum of the twinned pair likelihood (sigma_A from the untwinned fit, a
    # starting value only); a least-squares fit against an imperfect model is pulled toward 1/2
    # because averaging mates smooths the model's misfit. The data-only H-test is reported too.
    I = np.asarray(io.data(), np.float64)
    sI = np.asarray(io.sigmas(), np.float64)
    ph_ext = f_ext / np.maximum(np.abs(f_ext), 1e-300)
    Ec = np.abs(f_ext) / np.sqrt(scale)
    Z, sZ = I / scale[:n], sI / scale[:n]
    sa0 = np.asarray(m.sigma_a_per_refl, np.float64)
    sa0_ext = np.concatenate([sa0, np.interp(s2_ext[n:], s2[o], sa0[o])])
    q_a = twin.TwinQuadrature(n_theta=24, n_u=16)
    alpha_ll = {}
    for a in (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45):
        ev = twin.evaluate(twin.from_observations(Z, sZ, scale, mate, a, n_meas), Ec, sa0_ext, cen_ext, q_a)
        alpha_ll[a] = float(np.sum(ev.logL_pair) + np.sum(ev.logL_inc) + np.sum(ev.logL_single))
    aa = np.array(sorted(alpha_ll))
    ll = np.array([alpha_ll[a] for a in aa])
    kk = int(np.argmax(ll))
    alpha = float(aa[kk])
    if 0 < kk < aa.size - 1:   # parabola through the maximum
        y0, y1, y2 = ll[kk - 1:kk + 2]
        den = y0 - 2 * y1 + y2
        if den < 0:
            alpha = float(aa[kk] + 0.5 * (y0 - y2) / den * (aa[1] - aa[0]))
    mt = mate[:n]
    okh = (mt >= 0) & (mt < n) & (mt != np.arange(n))
    okh &= (I > 0) & (I[np.where(okh, mt, 0)] > 0)
    h_test = float(0.5 - np.mean(np.abs(I[okh] - I[mt[okh]]) / (I[okh] + I[mt[okh]])))
    td = twin.from_observations(Z, sZ, scale, mate, alpha, n_meas)

    # sigma_A against the twinned likelihood on the twin-consistent free set
    shell = equal_count_shells(s2_ext, args.n_shells)
    r_free = np.zeros(n_ext, bool)
    r_free[:n] = np.asarray(m.r_free_flags.data(), bool)
    pm, kmask, smask = twin.twin_free_masks(td, r_free)
    fsel = np.zeros(n_ext, bool)
    fsel[td.i[pm]] = fsel[td.j[pm]] = True
    fsel[td.k[kmask]] = fsel[td.km[kmask]] = True
    fsel[td.single[smask]] = True
    fshell = np.full(n_ext, -1)
    fshell[fsel] = equal_count_shells(s2_ext[fsel], args.n_free_shells)
    fshell[td.j[pm]] = fshell[td.i[pm]]
    fshell[td.km[kmask]] = fshell[td.k[kmask]]
    q_fit = twin.TwinQuadrature(n_theta=32, n_u=24)
    sa_sh = twin.fit_sigma_a(td, Ec, cen_ext, np.maximum(fshell, 0), args.n_free_shells, q_fit, masks=(pm, kmask, smask))
    sa = twin.sigma_a_curve(sa_sh, fshell[fsel], s2_ext[fsel], s2_ext)
    tc = twin.twin_map_coefficients(td, Ec, cen_ext, shell, args.n_shells, sigma_a_refl=sa)
    extra = {f: twin.twin_map_coefficients(td, Ec, cen_ext, shell, args.n_shells, sigma_a_refl=sa, floor=f) for f in args.floors}
    have = np.isfinite(tc.stein) & td.observed
    stein_diff = np.where(have, tc.stein, 0.0) * np.sqrt(scale) * ph_ext
    stein_full = np.where(have, sa * Ec + tc.stein, 0.0) * np.sqrt(scale) * ph_ext

    # least-squares twin maps: proportional detwinning by the model's share, unweighted coefficients
    Zd, _ = twin.proportional_detwin(td, Ec**2, n_ext)
    ok = np.isfinite(Zd) & td.observed
    Fo = np.sqrt(np.maximum(np.nan_to_num(Zd), 0.0) * scale)
    Fc = np.abs(f_ext)
    ls_diff = np.where(ok, Fo - Fc, 0.0) * ph_ext
    ls_full = np.where(ok, 2 * Fo - Fc, 0.0) * ph_ext
    ls_full = np.where(cen_ext & ok, Fo, 0.0) * ph_ext + np.where(~cen_ext & ok, 2 * Fo - Fc, 0.0) * ph_ext

    # truth and absolute scale (Fcalc of the model, d < 6 A)
    def fcalc(xs):
        return np.asarray(ext.structure_factors_from_scatterers(xs, algorithm="fft").f_calc().data(), np.complex128)

    fc_model = fcalc(model.extract_xray_structure(crystal_symmetry=cs))          # deposited: truth
    fc_work = fcalc(work.extract_xray_structure(crystal_symmetry=cs))            # phasing model: scale
    fc_lig = fcalc(ligand_all.extract_xray_structure(crystal_symmetry=cs))
    hi = (d_ext < 6.0) & td.observed
    k_abs = float(np.real(np.vdot(fc_work[hi], f_ext[hi])) / np.vdot(fc_work[hi], fc_work[hi]).real)
    meas = td.observed

    g_ = maptbx.crystal_gridding(cs.unit_cell(), d_min=float(d_ext[meas].min()), resolution_factor=1 / 4,
                                 space_group_info=cs.space_group_info())
    n_real = g_.n_real()

    def grid(c, sel=meas):
        a = ext.array(data=flex.complex_double(np.ascontiguousarray(np.where(sel, c, 0.0))))
        return _grid_map(a, cs, n_real)

    maps = {"truth": grid(fc_lig), "ls": grid(ls_diff) / k_abs, "stein": grid(stein_diff) / k_abs,
            "truth_full": grid(fc_model + fc_lig), "ls_full": grid(ls_full) / k_abs, "stein_full": grid(stein_full) / k_abs}

    for f, tcf in extra.items():
        hv = np.isfinite(tcf.stein) & td.observed
        maps[f"stein_floor{f:g}"] = grid(np.where(hv, tcf.stein, 0.0) * np.sqrt(scale) * ph_ext) / k_abs
        maps[f"stein_full_floor{f:g}"] = grid(np.where(hv, sa * Ec + tcf.stein, 0.0) * np.sqrt(scale) * ph_ext) / k_abs
    # Gauss-Markov matched filter on the twin Stein coefficients: per shell a_h(B) / sigma_s^2, with
    # a_h(B) = exp(-(B + 8) s^2 / 4) the template of an atom at B and sigma_s^2 the shell variance of
    # the Stein coefficients (noise plus unmodelled density); normalised so a template-shaped
    # feature keeps its height. A bank over the model's B range, interpolated per voxel with the B
    # of the nearest model atom.
    from phridge.contrib.intensity_ll.maxent import _expanded_sites, grid_cart

    obs_sh = shell[have]
    sig2 = np.array([np.mean(np.abs(stein_diff[have][obs_sh == s_]) ** 2) / 2 if np.any(obs_sh == s_) else np.inf
                     for s_ in range(args.n_shells)])
    mb = np.asarray(work.atoms().extract_b())
    mxyz = np.asarray(work.atoms().extract_xyz())
    _, idx = cKDTree(_expanded_sites(mxyz, cs)).query(grid_cart(cs, n_real), k=1)
    b_field = mb[idx % len(mxyz)].reshape(n_real)
    b_bank = np.unique(np.round(np.quantile(mb, np.linspace(0, 1, 7)), 1))
    gm_h = np.zeros(n_real)
    for bi, B in enumerate(b_bank):
        a = np.exp(-(B + 8.0) * s2_ext / 4)
        wgt = np.where(have, a / sig2[shell], 0.0)
        norm = float(np.sum(a[have])) / float(np.sum((a * wgt)[have]))
        mp_b = grid(norm * wgt * stein_diff) / k_abs
        w_b = np.interp(b_field, b_bank, np.eye(len(b_bank))[bi]) if len(b_bank) > 1 else 1.0
        gm_h += w_b * mp_b
    maps["gm"] = gm_h
    maps["gm_full"] = (maps["stein_full"] - maps["stein"]) + gm_h      # sigma_A model term + GM difference
    labels = {"stein": "Twin Stein √(εΣ)·c/γ", "stein_full": "Twin Stein full D·Fc + √(εΣ)·c/γ", "gm": "Gauss–Markov matched filter (twin Stein, local B)"}
    uc = cs.unit_cell().parameters()
    np.savez_compressed(OUT / f"{pid}_{lig}{tag}_maps.npz", cell=np.array(uc), space_group=str(cs.space_group_info()),
                        n_real=np.array(n_real), ligand_xyz=xyz, ligand_names=np.array([a.name.strip() for a in drawn.atoms()]),
                        model_xyz=np.asarray(model.atoms().extract_xyz()),
                        model_res=np.array([f"{a.parent().resname.strip()}{a.parent().parent().resseq.strip()}" for a in model.atoms()]),
                        model_chain=np.array([a.parent().parent().parent().id for a in model.atoms()]),
                        labels=json.dumps(labels),
                        **{k: v.astype(np.float32) for k, v in maps.items()})
    c0 = xyz.mean(axis=0)
    _, _, vt = np.linalg.svd(xyz - c0)
    e1, e2, nrm = vt
    half = float(np.max(np.abs((xyz - c0) @ np.stack([e1, e2]).T))) + 3.0
    u = np.linspace(-half, half, 161)
    U, W = np.meshgrid(u, u, indexing="xy")
    pts = c0 + U[..., None] * e1 + W[..., None] * e2
    sec = {}
    for k, mp in maps.items():
        acc = np.zeros(U.shape)
        for t in (-0.5, -0.25, 0.0, 0.25, 0.5):
            acc += _interp(mp, cs, (pts + t * nrm).reshape(-1, 3)).reshape(U.shape)
        sec[k] = acc / 5
    proj = np.stack([(xyz - c0) @ e1, (xyz - c0) @ e2], 1)
    near = cKDTree(proj).query(np.stack([U.ravel(), W.ravel()], 1))[0].reshape(U.shape) < 2.0

    def ls_scale(a, b):
        return float(np.dot(sec[a][near], sec[b][near]) / np.dot(sec[a][near], sec[a][near]))

    s_d, s_f = ls_scale("ls", "stein"), ls_scale("ls_full", "stein_full")
    sec["resid"] = sec["stein"] - s_d * sec["ls"]
    sec["resid_full"] = sec["stein_full"] - s_f * sec["ls_full"]

    ctx = []
    for a in model.atoms():
        v = np.asarray(a.xyz) - c0
        if abs(v @ nrm) < 1.2 and abs(v @ e1) < half and abs(v @ e2) < half:
            ag = a.parent()
            ctx.append((v @ e1, v @ e2, a.name.strip(), ag.resname.strip(), ag.parent().resseq.strip(), ag.resname.strip() == "HOH"))
    ctx_xy = np.array([[c[0], c[1]] for c in ctx]) if ctx else np.zeros((0, 2))
    pxyz = np.array([a.xyz for a in model.atoms() if a.parent().resname.strip() != "HOH"])
    near_p = pxyz[cKDTree(xyz).query(pxyz)[0] < 6.0]
    at = {k: _interp(mp, cs, xyz) for k, mp in maps.items()}
    at_p = {k: _interp(mp, cs, near_p) for k, mp in maps.items()}
    sm = sec["truth"][near]
    summary = {
        "pdb_id": pid, "ligand": lig, "shake": args.shake, "b_mode": args.b_mode, "seed": args.seed, "chain_drawn": args.chain, "twin_law": law, "alpha_deposited": entry.twin_fraction,
        "alpha_likelihood": round(float(alpha), 3), "alpha_h_test": round(h_test, 3),
        "alpha_loglik": {f"{a:g}": round(v - max(alpha_ll.values()), 1) for a, v in alpha_ll.items()}, "n_measured": n, "n_unmeasured_mates": n_ext - n, **tc.stats,
        "sigma_a_free_shells": np.round(sa_sh, 3).tolist(), "sigma_a_mean": round(float(sa[meas].mean()), 3),
        "k_abs": round(k_abs, 4), "ls_to_stein_scale": {"difference": round(s_d, 3), "full": round(s_f, 3)},
        "mean_at_ligand": {k: round(float(v.mean()), 3) for k, v in at.items()},
        "mean_at_present_within_6A": {k: round(float(v.mean()), 3) for k, v in at_p.items()},
        "omitted_over_present": {k: round(float(at[k].mean() / at_p[k].mean()), 3) for k in ("truth_full", "ls_full", "stein_full")},
        "corr_with_truth_near_ligand": {k: round(float(np.corrcoef(sec[k][near], sm if "full" not in k else sec["truth_full"][near])[0, 1]), 3)
                                        for k in ("ls", "stein", "resid", "ls_full", "stein_full", "resid_full")},
        "seconds": round(time.time() - t0, 1)}
    (OUT / f"{pid}_{lig}{tag}_summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(json.dumps({k: summary[k] for k in ("alpha_deposited", "alpha_likelihood", "alpha_h_test", "alpha_loglik", "sigma_a_mean", "ls_to_stein_scale", "mean_at_ligand",
                                              "omitted_over_present", "corr_with_truth_near_ligand", "seconds")}, indent=1))

    def draw_context(ax, labels=False):
        prot = [i for i, c in enumerate(ctx) if not c[5]]
        wat = [i for i, c in enumerate(ctx) if c[5]]
        if prot:
            P = ctx_xy[prot]
            for i in range(len(P)):
                for j in range(i + 1, len(P)):
                    if np.linalg.norm(P[i] - P[j]) < 1.75 and ctx[prot[i]][4] == ctx[prot[j]][4]:
                        ax.plot(P[[i, j], 0], P[[i, j], 1], color="0.35", lw=1.1, zorder=3)
            ax.scatter(P[:, 0], P[:, 1], s=6, c="0.35", zorder=4)
            if labels:
                seen = set()
                for i in prot:
                    key = ctx[i][4]
                    if key not in seen:
                        seen.add(key)
                        ax.annotate(f"{ctx[i][3]}{key}", ctx_xy[i], fontsize=6, color="0.2", xytext=(2, 2), textcoords="offset points")
        if wat:
            ax.scatter(ctx_xy[wat, 0], ctx_xy[wat, 1], s=14, marker="+", c="tab:green", zorder=4)
        for i in range(len(proj)):
            for j in range(i + 1, len(proj)):
                if np.linalg.norm(xyz[i] - xyz[j]) < 1.75:
                    ax.plot(proj[[i, j], 0], proj[[i, j], 1], color="k", lw=0.6, ls=":", zorder=3)

    def panel(ax, data, title, vmax):
        im = ax.contourf(U, W, data, levels=np.linspace(-vmax, vmax, 25), cmap="RdBu_r", extend="both")
        ax.contour(U, W, data, levels=[0.3 * vmax, 0.6 * vmax], colors="k", linewidths=0.4)
        ax.set_title(title, fontsize=9)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        return im

    vd = float(np.percentile(np.abs(np.concatenate([sec[k].ravel() for k in ("truth", "stein")])), 99.5))
    vf = float(np.percentile(np.abs(np.concatenate([sec[k].ravel() for k in ("truth_full", "stein_full")])), 99.5))
    fig, axes = plt.subplots(2, 4, figsize=(18, 9.4), constrained_layout=True)
    rows = [
        [("truth", f"Omit truth: Fcalc of {lig}"), ("ls", "Least squares Fo−Fc (detwinned)"), ("stein", "Twin Stein √(εΣ)·c/γ"),
         ("resid", f"Stein − {s_d:.2f}×LS")],
        [("truth_full", f"Truth: Fcalc of model + {lig}"), ("ls_full", "Least squares 2Fo−Fc (detwinned)"),
         ("stein_full", "Twin Stein full D·Fc + √(εΣ)·c/γ"), ("resid_full", f"Stein full − {s_f:.2f}×LS full")],
    ]
    for r, (row, vmax) in enumerate(zip(rows, (vd, vf))):
        for ax, (k, t) in zip(axes[r], row):
            im = panel(ax, sec[k], t + (f"\nmean at {lig} atoms {at[k].mean():.2f} e/Å³" if k in at else ""), vmax)
            draw_context(ax, labels=(k == "truth"))
        fig.colorbar(im, ax=axes[r], shrink=0.85, label=("difference" if r == 0 else "full") + " map, e/Å³")
    fig.suptitle(f"{pid.upper()} chain {args.chain} {lig} omitted (dotted); twin law {law}, fraction {alpha:.2f} "
                 f"(likelihood; deposited {entry.twin_fraction}, H-test {h_test:.2f}); σ_A from the twinned likelihood, free set; "
                 f"{float(d_ext[meas].min()):.2f} Å; section ±0.5 Å", fontsize=10)
    fig.savefig(OUT / f"{pid}_{lig}{tag}_twin_omit.png", dpi=140)
    return 0


if __name__ == "__main__":
    sys.exit(main())
