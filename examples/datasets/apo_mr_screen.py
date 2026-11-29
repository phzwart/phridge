"""Post-molecular-replacement simulation: the apo CA II model into ligand-bound CA II data.

The apo model 3ks3 (protein and Zn; waters and glycerol removed) is used as is, in each
dataset's cell (same crystal form and frame, no placement or refinement; 5eh5 is deposited at an
equivalent origin and gets the (1/2, 0, 0) origin shift), with every atom
isotropic at that dataset's Wilson B. sigma_A is fitted against the intensities; bulk
solvent once per dataset. 3ks3 against its own data is the control.

Probes, read in French–Wilson, posterior and Stein maps:

* ``ligand``  the dataset's deposited ligand atoms (absent from the apo model)
* ``waters``  the dataset's deposited waters
* ``movers``  side-chain atoms whose deposited position in the dataset differs from the
  apo model by more than 1 A (read at the deposited position)

Recovery is (probe / nearby protein) in each map over the same ratio in an Fcalc map of
the dataset's complete deposited model; 1.0 is full height. Contrast is the difference map
at the probe over its rms. Because the apo model was never refined against these data, the
per-shell score / curvature audit of the Stein response is free of work-set overfitting and
of the refinement-target mismatch.

    python -m examples.datasets.apo_mr_screen
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import adptbx, xray  # noqa: F401
import iotbx.pdb  # noqa: F401
import mmtbx.model  # noqa: F401
from libtbx.utils import null_out

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from examples.datasets.deposited_intensities import fetch
from examples.datasets.map_screen import _shell_table
from examples.datasets.stein_ligand_benchmark import NOT_H, _at, _map, _near, _rms, _sel, french_wilson_maps

APO = "3ks3"
TARGETS = {"3hs4": ["AZM"], "3d92": ["CO2"], "5eh5": ["XCZ"], "4hew": ["2MZ"], "3ks3": []}
# 5eh5 is deposited at an equivalent origin of P2_1 (CA rmsd 21 A as is, 0.9 A after the shift);
# the shift is an origin convention, not a placement.
ORIGIN_SHIFT = {"5eh5": (0.5, 0.0, 0.0)}


def wilson_b(mtz_path: Path) -> float:
    from cctbx import french_wilson
    from iotbx.reflection_file_reader import any_reflection_file
    from mmtbx.scaling import absolute_scaling

    i_obs = {a.info().label_string(): a for a in any_reflection_file(str(mtz_path)).as_miller_arrays()}["IOBS,SIGIOBS"]
    f_obs = french_wilson.french_wilson_scale(miller_array=i_obs, log=null_out())
    return float(absolute_scaling.ml_iso_absolute_scaling(miller_array=f_obs, n_residues=260).b_wilson)


def _named_xyz(h, expr: str) -> dict:
    """(resname, atom name) -> xyz array, first alternate conformation (blank or 'A') only."""
    out: dict = {}
    for a in h.select(_sel(h, expr)).atoms():
        if a.parent().altloc not in ("", "A"):
            continue
        out.setdefault((a.parent().resname, a.name.strip()), []).append(a.xyz)
    return {k: np.array(v) for k, v in out.items()}


def movers(apo_h, dep_h, expr: str, cut: float = 1.0, max_match: float = 6.0) -> np.ndarray:
    """Deposited atoms whose nearest same-named apo atom is farther than ``cut`` (numbering-free)."""
    xa, xd = _named_xyz(apo_h, expr), _named_xyz(dep_h, expr)
    out = []
    for k, d in xd.items():
        if k not in xa:
            continue
        dist = np.min(np.linalg.norm(d[:, None, :] - xa[k][None, :, :], axis=2), axis=1)
        out.extend(d[(dist > cut) & (dist < max_match)])
    return np.array(out)


def build_apo_model(target_cs, b_iso: float, out_path: Path, origin_shift=(0.0, 0.0, 0.0)) -> None:
    pdb_inp = iotbx.pdb.input(file_name=str(fetch(APO)[0]))
    h = pdb_inp.construct_hierarchy()
    h = h.select(_sel(h, f"(protein or resname ZN) and {NOT_H}"))
    uc = target_cs.unit_cell()
    for a in h.atoms():
        a.set_b(b_iso)
        a.set_uij((-1, -1, -1, -1, -1, -1))  # isotropic
        if any(origin_shift):
            f = np.array(uc.fractionalize(a.xyz)) + np.array(origin_shift)
            a.set_xyz(uc.orthogonalize(tuple(f)))
    h.write_pdb_file(str(out_path), crystal_symmetry=target_cs)


def run(pdb_id: str, out_dir: Path) -> dict:
    from phridge.client.intensity.cli import from_files

    out_dir.mkdir(parents=True, exist_ok=True)
    pdb_path, mtz_path = fetch(pdb_id)
    dep_inp = iotbx.pdb.input(file_name=str(pdb_path))
    dep = dep_inp.construct_hierarchy()
    cs = dep_inp.crystal_symmetry()
    b = wilson_b(mtz_path)
    model_path = out_dir / f"apo_into_{pdb_id}.pdb"
    build_apo_model(cs, b, model_path, ORIGIN_SHIFT.get(pdb_id, (0.0, 0.0, 0.0)))

    m = from_files(str(model_path), str(mtz_path), target="intensity", device="cpu", use_bulk_solvent=True)
    m.estimate_sigma_a()
    res = m.compute_all_map_coefficients(gauss_markov=False)
    fw_full, fw_diff, _ = french_wilson_maps(m)
    families = {"fw": (fw_full, fw_diff), "posterior": (res["model"], res["difference"]),
                "stein": (res["stein_full"], res["stein_difference"])}
    maps = {k: (_map(f), _map(d)) for k, (f, d) in families.items()}
    fcalc = _map(m.i_obs.structure_factors_from_scatterers(dep_inp.xray_structure_simple(crystal_symmetry=cs),
                                                            algorithm="fft").f_calc())
    prot = np.asarray(dep.select(_sel(dep, f"protein and {NOT_H}")).atoms().extract_xyz())

    probes: dict[str, np.ndarray] = {}
    if TARGETS[pdb_id]:
        expr = " or ".join(f"resname {r}" for r in TARGETS[pdb_id])
        probes["ligand"] = np.asarray(dep.select(_sel(dep, f"({expr}) and {NOT_H}")).atoms().extract_xyz())
    probes["waters"] = np.asarray(dep.select(_sel(dep, "resname HOH")).atoms().extract_xyz())
    apo_h = iotbx.pdb.input(file_name=str(model_path)).construct_hierarchy()
    side = f"protein and {NOT_H} and not (name N or name CA or name C or name O)"
    moved = movers(apo_h, dep, side)
    if len(moved):
        probes["movers"] = moved

    out: dict = {"dataset": pdb_id, "model": APO, "wilson_b": round(b, 2),
                 "sigma_a_mean": round(float(np.mean(np.asarray(m.sigma_a_per_refl))), 3), "probes": {}}
    for label, xyz in probes.items():
        near = _near(prot, xyz)
        truth = _at(fcalc, cs, xyz) / _at(fcalc, cs, near)
        row: dict = {"n_atoms": int(len(xyz)), "truth_ratio": round(truth, 4)}
        for name, (mf, md) in maps.items():
            p = _at(mf, cs, near)
            dv = _at(md, cs, xyz)
            row[name] = {"full_recovery": round(_at(mf, cs, xyz) / p / truth, 3),
                         "diff_recovery": round(dv / p / truth, 3), "contrast": round(dv / _rms(md), 2)}
        out["probes"][label] = row
    out["shells"] = _shell_table(m, res)
    (out_dir / f"apo_into_{pdb_id}.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Apo CA II model into ligand-bound CA II data (post-MR simulation)")
    p.add_argument("ids", nargs="*", default=list(TARGETS))
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "data" / "apo_mr"))
    args = p.parse_args(argv)
    for pid in args.ids:
        r = run(pid.lower(), Path(args.out))
        sh = r["shells"]
        ratio = lambda s: np.mean([x["R_score_acentric"] / x["R_curv_acentric"] for x in s])  # noqa: E731
        print(f"{pid} B_wilson {r['wilson_b']} <sigma_A> {r['sigma_a_mean']}  score/curv inner {ratio(sh[:5]):.2f} "
              f"outer {ratio(sh[-3:]):.2f}  R_sim inner {np.mean([x['R_acentric'] for x in sh[:5]]):.3f} "
              f"outer {np.mean([x['R_acentric'] for x in sh[-3:]]):.3f}", flush=True)
        for label, row in r["probes"].items():
            print(f"   {label:<7} n={row['n_atoms']:<4} " + " | ".join(
                f"{k} full {row[k]['full_recovery']:.2f} diff {row[k]['diff_recovery']:.2f} con {row[k]['contrast']:.1f}"
                for k in ("fw", "posterior", "stein")), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
