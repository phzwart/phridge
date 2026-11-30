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


def run(n: int, ranks: list[int], seed: int = 0) -> dict:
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
        lig_xrs, lig_xyz, lig_names = _ligand_xrs(d, cs)
        truth = to_map(np.real(np.asarray(mset.structure_factors_from_scatterers(lig_xrs, algorithm="direct")
                                          .f_calc().data()) * np.conj(ph_ref)) * 2.0)
        t_lig = float(np.mean(_interp(truth, cs, lig_xyz)))
        d_lig = distance_to_sites(lig_xyz, cs, n_real)
        bg = (d_prot < 8.0) & (d_model > 3.0) & (d_lig > 3.0)
        near = d_prot < 2.0
        row = {"id": d, "ligands": lig_names, "n_ligand_atoms": int(len(lig_xyz)),
               "occupancy": round(float(np.mean(lig_xrs.scatterers().extract_occupancies())), 2),
               "n_common_present": int(have.sum()), "families": {}}
        for name, c in fams.items():
            mp = to_map(c)
            b = mp[bg]
            mu, sd = float(np.median(b)), float(b.std())
            v = _interp(mp, cs, lig_xyz)
            row["families"][name] = {"recovery": round(float(np.mean(v)) / t_lig, 3),
                                     "z": round((float(np.mean(v)) - mu) / sd, 2),
                                     "detect_1pct": round(float(np.mean(v > np.quantile(b, 0.99))), 3),
                                     "clutter": round(float(np.sqrt(np.mean((mp[near] - mu) ** 2))) / sd, 2)}
        rows.append(row)
        print(f"{d} {','.join(lig_names):<8} atoms {row['n_ligand_atoms']:3d} occ {row['occupancy']:.2f}  " + "  ".join(
            f"{k} z {v['z']:5.2f} det {v['detect_1pct']:.2f}" for k, v in row["families"].items()
            if k in ("fw", "stein", "stein-ground", f"stein-ground-series{ranks[-2] if len(ranks) > 1 else ranks[0]}")),
            flush=True)
    summary = {}
    for name in rows[0]["families"]:
        vals = {m: np.median([r["families"][name][m] for r in rows]) for m in ("recovery", "z", "detect_1pct", "clutter")}
        summary[name] = {k: round(float(v), 3) for k, v in vals.items()}
    out = {"hits": rows, "summary_median": summary, "ranks": ranks,
           "control_eigenvalues": B["lam"][:8].round(3).tolist()}
    (HIT_DIR / "ligand_fit.json").write_text(json.dumps(out, indent=1) + "\n")
    print("median over hits:")
    for k, v in summary.items():
        print(f"  {k:<24} recovery {v['recovery']:.2f}  z {v['z']:5.2f}  detect@1% {v['detect_1pct']:.2f}  clutter {v['clutter']:.2f}")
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
