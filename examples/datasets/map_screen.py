"""Omit screen over all deposited-intensity datasets: Stein vs French–Wilson maps.

For every entry the waters are omitted and used as probes; entries with a ligand get
a second run with the ligand (and additives and waters) omitted. Nothing is
refined: sigma_A is fitted against the intensities, bulk solvent once per stripped
model, and every map shares that F_model and sigma_A.

Per run and map family (``fw``: French–Wilson 2mFo-DFc / mFo-DFc; ``posterior``:
2<Fm>-DFc / <Fm>-DFc; ``stein``: D Fc + c/R and c/R), the screen reports at the
probe atoms

    full_recovery = [full(probe)/full(protein)] / [Fcalc(probe)/Fcalc(protein)]
    diff_recovery = [diff(probe)/full(protein)] / [Fcalc(probe)/Fcalc(protein)]
    contrast      = diff(probe) / rms(diff map)

with protein atoms within 8 A of the probes and Fcalc from the complete deposited
model. It also records, per resolution shell, the negative-intensity fraction and the
Stein response three ways: simulated, from the observed scores E[c^2]/a, and from the
observed curvature.

    python -m examples.datasets.map_screen                  # all entries, both modes
    python -m examples.datasets.map_screen 3hs4 --mode water
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import xray  # noqa: F401
import iotbx.pdb  # noqa: F401
import mmtbx.model  # noqa: F401

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from examples.datasets.deposited_intensities import ENTRIES, fetch
from examples.datasets.stein_ligand_benchmark import NOT_H, _at, _map, _near, _rms, _sel, french_wilson_maps

ADDITIVES = {"GOL", "SO4", "FMT", "NO3", "MOH", "PO4", "CL", "EDO", "DMS"}
# entry -> (probe residue names, extra residues removed in the ligand run besides additives and waters)
LIGAND = {
    "3hs4": ["AZM"],
    "3d92": ["CO2"],
    "5eh5": ["XCZ"],
    "4hew": ["2MZ"],
    "4i8h": ["BEN"],
    "1rqw": ["TLA"],
    "1a6m": ["OXY"],
    "6ekx": ["1NP"],
}


def _prepare(pdb_id: str, mode: str, out_dir: Path):
    pdb_path, _ = fetch(pdb_id)
    pdb_inp = iotbx.pdb.input(file_name=str(pdb_path))
    h = pdb_inp.construct_hierarchy()
    cs = pdb_inp.crystal_symmetry()
    if mode == "water":
        probe_res, remove = ["HOH"], ["HOH"]
    else:
        probe_res = LIGAND[pdb_id]
        remove = sorted(set(probe_res) | ADDITIVES | {"HOH"})
    resexpr = lambda names: " or ".join(f"resname {r}" for r in names)  # noqa: E731
    probe = np.asarray(h.select(_sel(h, f"({resexpr(probe_res)}) and {NOT_H}")).atoms().extract_xyz())
    stripped = out_dir / f"{pdb_id}_{mode}_omit.pdb"
    h.select(_sel(h, f"not ({resexpr(remove)}) and {NOT_H}")).write_pdb_file(str(stripped), crystal_symmetry=cs)
    prot = np.asarray(h.select(_sel(h, f"protein and {NOT_H}")).atoms().extract_xyz())
    return cs, probe, _near(prot, probe), pdb_inp.xray_structure_simple(crystal_symmetry=cs), stripped, probe_res


def _shell_table(model, res) -> list[dict]:
    from phridge.contrib.intensity_ll.stein import equal_count_shells

    i_obs = model.i_obs
    I = np.asarray(i_obs.data())
    d = np.asarray(i_obs.d_spacings().data())
    rows = []
    shells = res["stats"]["stein_shells"]
    sh = equal_count_shells(1.0 / d**2, len(shells))
    for row in shells:
        k = row["shell"]
        sel = sh == k
        keep = {key: (round(v, 4) if isinstance(v, float) else v) for key, v in row.items()
                if key.startswith(("R_", "se_", "n_", "sigma_a", "mean_sZ", "shell"))}
        keep["d_mid"] = round(float(np.median(d[sel])), 3)
        keep["neg_frac"] = round(float(np.mean(I[sel] < 0)), 4)
        rows.append(keep)
    return rows


def run(pdb_id: str, mode: str, out_dir: Path) -> dict:
    from phridge.client.intensity.cli import from_files

    out_dir.mkdir(parents=True, exist_ok=True)
    cs, probe, near, full_xrs, stripped, probe_res = _prepare(pdb_id, mode, out_dir)
    _, mtz_path = fetch(pdb_id)
    m = from_files(str(stripped), str(mtz_path), target="intensity", device="cpu", use_bulk_solvent=True)
    m.estimate_sigma_a()
    res = m.compute_all_map_coefficients(gauss_markov=False)
    fw_full, fw_diff, n_rej = french_wilson_maps(m)
    fcalc = _map(m.i_obs.structure_factors_from_scatterers(full_xrs, algorithm="fft").f_calc())
    truth = _at(fcalc, cs, probe) / _at(fcalc, cs, near)

    out: dict = {"pdb_id": pdb_id, "mode": mode, "probe": probe_res, "n_probe_atoms": int(len(probe)),
                 "n_protein_near": int(len(near)), "truth_ratio": round(truth, 4), "n_fw_rejected": n_rej}
    for name, (full, diff) in {"fw": (fw_full, fw_diff), "posterior": (res["model"], res["difference"]),
                               "stein": (res["stein_full"], res["stein_difference"])}.items():
        mf, md = _map(full), _map(diff)
        p = _at(mf, cs, near)
        dp = _at(md, cs, probe)
        out[name] = {
            "full_recovery": round(_at(mf, cs, probe) / p / truth, 3),
            "diff_recovery": round(dp / p / truth, 3),
            "contrast": round(dp / _rms(md), 2),
        }
    out["shells"] = _shell_table(m, res)
    (out_dir / f"{pdb_id}_{mode}.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Omit screen: Stein vs French–Wilson maps on deposited intensities")
    p.add_argument("ids", nargs="*", default=list(ENTRIES))
    p.add_argument("--mode", choices=["water", "ligand", "both"], default="both")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "data" / "map_screen"))
    args = p.parse_args(argv)
    for pid in args.ids:
        pid = pid.lower()
        modes = ["water", "ligand"] if args.mode == "both" else [args.mode]
        for mode in modes:
            if mode == "ligand" and pid not in LIGAND:
                continue
            r = run(pid, mode, Path(args.out))
            print(pid, mode, " | ".join(
                f"{k} full {r[k]['full_recovery']:.2f} diff {r[k]['diff_recovery']:.2f} con {r[k]['contrast']:.1f}"
                for k in ("fw", "posterior", "stein")), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
