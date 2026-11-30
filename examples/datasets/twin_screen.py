"""Synthetic twinning screen: twinned Stein coefficients against detwinning + French–Wilson.

A host entry in a point group below its lattice symmetry (6ql8, P4_3; 3r04, P6_5), not
refined as twinned, is twinned in index space at fraction alpha:

    y_h = (1 - alpha) I_h + alpha I_h',     h' = twin law applied to h,

with the measured errors propagated (correlated between mates, and modelled as such).
The ligand is omitted from the model; waters are kept. Bulk solvent and overall scale
come from the untwinned data (twinning leaves the Wilson scale unchanged). sigma_A is
fitted against the twinned pair likelihood on the twin-consistent free set (a pair is
free if either mate is), in 10 shells, as a curve in logit sigma_A over d*^2; every twinned
family uses that same sigma_A, so only the coefficients differ. The all-pairs fit, which
the work-set refinement of the deposited model biases upward, is reported alongside
(``--sigma-a all`` uses it for the maps).

Maps:

* ``untwinned_stein``  Stein maps on the original data (the target)
* ``untwinned_fw``     French–Wilson 2mFo-DFc on the original data
* ``twin_stein``       pair-likelihood Tweedie coefficients with the 2x2 Stein correction
* ``algebraic_fw``     J = W^-1 y, then French–Wilson 2mFo-DFc (diverges as alpha -> 1/2)
* ``proportional_fw``  J_h = y_h D^2Fc_h^2 / (W D^2Fc^2)_h, then French–Wilson
                       (the model-partition rule of SHELX / phenix twin maps)
* ``naive_fw``         twinned intensities treated as untwinned

Read-outs at the ligand atoms, as in the ligand screen: full/diff ratio to protein atoms
within 8 A, recovery against an Fcalc map of the complete deposited model, diff-map rms,
and the correlation of the full map with the untwinned Stein map over the cell.

    python -m examples.datasets.twin_screen 6ql8
    python -m examples.datasets.twin_screen 3r04 --alphas 0.1 0.3
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import french_wilson, maptbx, miller, xray  # noqa: F401
import iotbx.pdb  # noqa: F401
import mmtbx.model  # noqa: F401

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from examples.datasets.deposited_intensities import fetch
from examples.datasets.stein_ligand_benchmark import _at, _map, _near, _rms, french_wilson_maps

HOSTS = {
    "6ql8": {"law": "k,h,-l", "ligand": ["J5N"]},
    "3r04": {"law": "h,-h-k,-l", "ligand": ["UNQ"]},
}
NOT_H = "not (element H or element D)"
DEFAULT_ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.45]


def _strip(pdb_path: Path, ligand: list[str], out_path: Path):
    pdb_inp = iotbx.pdb.input(file_name=str(pdb_path))
    h = pdb_inp.construct_hierarchy()
    cs = pdb_inp.crystal_symmetry()
    sel = h.atom_selection_cache().selection
    lig = " or ".join(f"resname {r}" for r in ligand)
    h.select(sel(f"not ({lig}) and {NOT_H}")).write_pdb_file(str(out_path), crystal_symmetry=cs)
    probe = np.asarray(h.select(sel(f"({lig}) and {NOT_H}")).atoms().extract_xyz())
    prot = np.asarray(h.select(sel(f"protein and {NOT_H}")).atoms().extract_xyz())
    return cs, prot, probe, pdb_inp.xray_structure_simple(crystal_symmetry=cs)


def _cc(a, b) -> float:
    x, y = a.as_numpy_array().ravel(), b.as_numpy_array().ravel()
    x, y = x - x.mean(), y - y.mean()
    return float(x @ y / np.sqrt((x @ x) * (y @ y)))


def run(pdb_id: str, alphas: list[float], out_dir: Path, n_shells: int = 20, n_draws: int = 4,
        sigma_a_mode: str = "free", n_free_shells: int = 10, drop: float = 0.0,
        incomplete: str = "marginal") -> dict:
    from cctbx.array_family import flex

    from phridge.client.intensity.cli import from_files
    from phridge.contrib.intensity_ll import twin
    from phridge.contrib.intensity_ll.stein import equal_count_shells

    host = HOSTS[pdb_id]
    pdb_path, mtz_path = fetch(pdb_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    stripped = out_dir / f"{pdb_id}_omit.pdb"
    cs, prot, probe, full_xrs = _strip(pdb_path, host["ligand"], stripped)
    near = _near(prot, probe)

    m = from_files(str(stripped), str(mtz_path), target="intensity", device="cpu", use_bulk_solvent=True)
    m.estimate_sigma_a()
    ref = m.compute_all_map_coefficients(gauss_markov=False)
    io = m.i_obs
    n = io.size()
    assert ref["stein_full"].size() == n

    I = np.asarray(io.data(), np.float64)
    sI = np.asarray(io.sigmas(), np.float64)
    eps = np.asarray(io.epsilons().data().as_double(), np.float64)
    sw = np.asarray(m.mean_i_per_refl, np.float64)
    scale = eps * sw
    fmod = np.asarray(m.f_model.data(), np.complex128)
    ph = fmod / np.maximum(np.abs(fmod), 1e-300)
    Ec = np.abs(fmod) / np.sqrt(scale)
    cen = np.asarray(io.centric_flags().data(), bool)
    d = np.asarray(io.d_spacings().data(), np.float64)
    s2 = 1 / d**2
    shell = equal_count_shells(s2, n_shells)
    r_free = np.asarray(m.r_free_flags.data(), bool)
    Z, sZ = I / scale, sI / scale
    mate = twin.twin_mates(io, host["law"])

    def arr(c: np.ndarray, sel: np.ndarray | None = None):
        a = io.customized_copy(data=flex.complex_double(np.ascontiguousarray(np.nan_to_num(c))), sigmas=None,
                               observation_type=None)
        return a if sel is None else a.select(flex.bool(sel))

    def fw_from(Zd: np.ndarray, Sd: np.ndarray, sa_refl: np.ndarray):
        ok = np.isfinite(Zd) & np.isfinite(Sd) & (Sd > 0)
        sel = flex.bool(ok)
        i_arr = io.customized_copy(data=flex.double(np.ascontiguousarray(np.nan_to_num(Zd * scale))),
                                   sigmas=flex.double(np.ascontiguousarray(np.nan_to_num(Sd * scale, nan=1.0))))
        shim = SimpleNamespace(i_obs=i_arr.select(sel), f_model=m.f_model.select(sel),
                               sigma_a_per_refl=sa_refl[ok], mean_i_per_refl=sw[ok])
        f, dd, _ = french_wilson_maps(shim)
        return f, dd

    fcalc = io.structure_factors_from_scatterers(full_xrs, algorithm="fft").f_calc()
    truth = _at(_map(fcalc), cs, probe) / _at(_map(fcalc), cs, near)
    ref_full_map = _map(ref["stein_full"])

    def readout(full, diff) -> dict:
        mf, md = _map(full), _map(diff)
        p = _at(mf, cs, near)
        fr, dr = _at(mf, cs, probe) / p, _at(md, cs, probe) / p
        rms = _rms(md) / p
        return {"full_recovery": round(fr / truth, 3), "diff_recovery": round(dr / truth, 3),
                "diff_rms": round(rms, 4), "peak_rms": round(dr / rms, 2), "cc_untwinned_stein": round(_cc(mf, ref_full_map), 4)}

    sa_ref = np.asarray(m.sigma_a_per_refl, np.float64)
    out: dict = {"pdb_id": pdb_id, "twin_law": host["law"], "n_refl": n, "n_probe_atoms": int(len(probe)),
                 "truth_ratio": round(truth, 4), "untwinned": {
                     "stein": readout(ref["stein_full"], ref["stein_difference"]),
                     "fw": readout(*french_wilson_maps(m)[:2])}, "alphas": []}
    print(f"{pdb_id} untwinned  stein {out['untwinned']['stein']}  fw {out['untwinned']['fw']}", flush=True)

    q_fit = twin.TwinQuadrature(n_theta=32, n_u=24)
    for alpha in alphas:
        t0 = time.time()
        td = twin.simulate_twinned(Z, sZ, scale, mate, alpha, drop_fraction=drop)
        obs = td.observed
        sa_all_sh = twin.fit_sigma_a(td, Ec, cen, shell, n_shells, q_fit)
        pm, kmask, smask = twin.twin_free_masks(td, r_free)
        fsel = np.zeros(n, bool)
        fsel[td.i[pm]] = fsel[td.j[pm]] = True
        fsel[td.k[kmask]] = fsel[td.km[kmask]] = True
        fsel[td.single[smask]] = True
        fshell = np.full(n, -1)
        fshell[fsel] = equal_count_shells(s2[fsel], n_free_shells)
        fshell[td.j[pm]] = fshell[td.i[pm]]                       # mates share the shell of the first member
        fshell[td.km[kmask]] = fshell[td.k[kmask]]
        sa_free_sh = twin.fit_sigma_a(td, Ec, cen, np.maximum(fshell, 0), n_free_shells, q_fit,
                                      masks=(pm, kmask, smask))
        sa_free = twin.sigma_a_curve(sa_free_sh, fshell[fsel], s2[fsel], s2)
        sa = sa_free if sigma_a_mode == "free" else sa_all_sh[shell]
        tc = twin.twin_map_coefficients(td, Ec, cen, shell, n_shells, n_draws=n_draws, sigma_a_refl=sa,
                                        incomplete=incomplete)
        have = np.isfinite(tc.stein) & obs                         # maps over observed reflections only
        full = np.where(have, (sa * Ec + tc.stein), 0.0) * np.sqrt(scale) * ph
        diff = np.where(have, tc.stein, 0.0) * np.sqrt(scale) * ph
        row = {"alpha": alpha, "stats": tc.stats, "sigma_a_mode": sigma_a_mode,
               "sigma_a_free_shells": sa_free_sh.round(4).tolist(), "sigma_a_all_shells": sa_all_sh.round(4).tolist(),
               "n_free_pairs": int(pm.sum()), "n_free_single": int(smask.sum()), "drop_fraction": drop, "incomplete": incomplete,
               "sigma_a_mean": {"free": round(float(sa_free.mean()), 4), "all": round(float(sa_all_sh[shell].mean()), 4),
                                "untwinned_plugin": round(float(np.mean(sa_ref)), 4)},
               "twin_stein": readout(arr(full, have), arr(diff, have))}
        if alpha < 0.5:
            row["algebraic_fw"] = readout(*fw_from(*twin.algebraic_detwin(td, n), sa))
        Jc = (sa * Ec) ** 2
        row["proportional_fw"] = readout(*fw_from(*twin.proportional_detwin(td, Jc, n), sa))
        Zn, Sn = np.full(n, np.nan), np.full(n, np.nan)
        Zn[td.i], Zn[td.j], Zn[td.single], Zn[td.k] = td.y[:, 0], td.y[:, 1], td.y_s, td.y_k
        Sn[td.i], Sn[td.j], Sn[td.single], Sn[td.k] = np.sqrt(td.C[:, 0, 0]), np.sqrt(td.C[:, 1, 1]), td.s_s, td.s_k
        row["naive_fw"] = readout(*fw_from(Zn, Sn, sa))
        row["seconds"] = round(time.time() - t0, 1)
        out["alphas"].append(row)
        print(f"{pdb_id} alpha {alpha:.2f}  " + "  ".join(
            f"{k} full {row[k]['full_recovery']:.2f} diff {row[k]['diff_recovery']:.2f} p/rms {row[k]['peak_rms']:.1f} "
            f"cc {row[k]['cc_untwinned_stein']:.3f}"
            for k in ("twin_stein", "algebraic_fw", "proportional_fw", "naive_fw") if k in row)
            + f"  R_diff(min) {min(tc.stats['R_diff']):.3f}  sA free/all {row['sigma_a_mean']['free']:.3f}/"
            f"{row['sigma_a_mean']['all']:.3f}  {row['seconds']}s", flush=True)
        (out_dir / f"{pdb_id}_twin_screen_{sigma_a_mode}{f'_drop{drop:g}_{incomplete}' if drop else ''}.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Synthetic twinning: twinned Stein maps vs detwinning + French–Wilson")
    p.add_argument("ids", nargs="*", default=["6ql8"])
    p.add_argument("--alphas", nargs="*", type=float, default=DEFAULT_ALPHAS)
    p.add_argument("--draws", type=int, default=4)
    p.add_argument("--sigma-a", choices=["free", "all"], default="free", dest="sigma_a")
    p.add_argument("--incomplete", choices=["marginal", "joint"], default="marginal")
    p.add_argument("--drop", type=float, default=0.0, help="fraction of pairs that lose one observation")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "data" / "twin_screen"))
    args = p.parse_args(argv)
    for pid in args.ids:
        run(pid.lower(), args.alphas, Path(args.out), n_draws=args.draws, sigma_a_mode=args.sigma_a, drop=args.drop, incomplete=args.incomplete)
    return 0


if __name__ == "__main__":
    sys.exit(main())
