"""Blind site scan: score map of each crystal for replacing the model density in a sphere by ligand-like density.

Per crystal (q = 0 fit with series coefficients and wobble, as in mac1_ensemble_tests):
  c_h      per-reflection score for an offset along the model frame
  w(x)     adjoint map of the score: Re sum_h conj(c_h e^{i phi}/root) back(rho)_h = kappa sum_x w(x) rho(x)
  S_r(x0)  = sum_x k_r(x - x0) w(x) P(x) (rho_bar - Psi(x))   (Rao score for a sphere of radius r at x0)
with P the protein-exclusion mask, Psi the crystal's model map, rho_bar the mean ligand density inside the
masks of the 12 deposited ligands. Standardised per voxel with the 34 ground-state crystals (leave one out).

    python -m examples.datasets.mac1_site_scan score --part 0   (and --part 1)
    python -m examples.datasets.mac1_site_scan analyse
"""

from __future__ import annotations

import cctbx  # noqa: F401
from cctbx import maptbx, miller  # noqa: F401
import iotbx.pdb  # noqa: F401

import argparse
import json
import sys
import time

import numpy as np

from examples.datasets.mac1_ensemble_tests import EOUT, wobble
from examples.datasets.mac1_ground_state import DMSO_DIR, REF
from examples.datasets.mac1_hit_detection import HITS, hit_column
from examples.datasets.mac1_re_series import ROUT, _load
from examples.datasets.mac1_series_likelihood import _data
from examples.datasets.site_tools import SiteTools, ligand_atoms, smooth_le

SOUT = EOUT.parent / "site_scan"
RADII = (1.6, 3.0)


def setup(K):
    from phridge.contrib.intensity_ll.re_series import augment_with_wobble

    ids = json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    M, g = _data(ids)
    full = _load(ROUT / f"full_K{K}.npz")
    folds = [_load(ROUT / f"fold{i}_K{K}.npz") for i in range(6)]
    W, _ = wobble(full, folds, len(ids))
    ref_h = iotbx.pdb.input(file_name=str(REF)).construct_hierarchy()
    prot = ref_h.select(ref_h.atom_selection_cache().selection("not water and not element H"))
    pxyz = np.array(prot.atoms().extract_xyz())
    tools = SiteTools(M["hkl"], g["cell"], float(M["dref"].min()), pxyz)
    hits = sorted(d.name for d in HITS.iterdir() if d.is_dir() and d.name.startswith("UCSF-P"))
    ligs = {h: ligand_atoms(sorted((HITS / h).glob("*phenix_refined.pdb"))[0]) for h in hits}
    return ids, M, tools, augment_with_wobble(full, W), [augment_with_wobble(f, W) for f in folds], hits, ligs, pxyz


def kernel(tools, r):
    """Smooth sphere of radius r centred at the origin on the P1 grid, in Fourier space."""
    d = tools.gcart.copy()
    d = np.minimum(d, tools.cellv - d)
    k = smooth_le(np.linalg.norm(d, axis=1), r, r + 0.6).reshape(tools.n_grid)
    return np.fft.rfftn(k)


def score(a_):
    from phridge.contrib.intensity_ll.re_series import crystal_fit_re, crystal_score

    ids, M, tools, full, folds, hits, ligs, _ = setup(a_.K)
    nc = len(ids)
    root = np.sqrt(M["eps"] * M["Sig"])
    phase = M["phase"]
    f_mult = np.where(M["cen"].astype(bool), 2.0, 1.0) * M["eps"]
    P = (1 - smooth_le(tools.d_pro, 1.2, 1.6)).reshape(tools.n_grid)
    rb_path = SOUT / "rho_bar.json"
    if rb_path.exists():
        rho_bar = json.loads(rb_path.read_text())["rho_bar"]
    else:
        vals = []
        for h in hits:
            chi = tools.site_mask(np.array([at["xyz"] for at in ligs[h]]))
            vals.append(float(np.sum(chi * tools.synth(tools.ligand_sf(ligs[h]))) / np.sum(chi)))
        rho_bar = float(np.median(vals))
        rb_path.write_text(json.dumps({"rho_bar": rho_bar, "per_hit": dict(zip(hits, vals))}, indent=1))
    kers = {r: kernel(tools, r) for r in RADII}
    perm = np.random.default_rng(7).permutation(nc)
    fold_of = {int(n): i for i, fl in enumerate(np.array_split(perm, 6)) for n in fl}
    jobs = [(f"hit_{h}", None, h) for h in hits] + [(f"null_{ids[n]}", n, None) for n in range(nc)]
    if a_.hit_fold:
        jobs = [(f"hitfold_{h}", None, h) for h in hits]
    t0 = time.time()
    for key, n, h in jobs[a_.part::2]:
        path = SOUT / f"{key}.npz"
        if path.exists():
            continue
        if h is not None:
            Zo, sZ, obs, _ = hit_column(M, h)
            fit = folds[hits.index(h) % 6] if a_.hit_fold else full
        else:
            Zo, sZ, obs = M["Zo"][:, n], M["sZ"][:, n], M["obs"][:, n]
            fit = folds[fold_of[n]]
        f0 = crystal_fit_re(fit, Zo, sZ, obs, M["cen"], M["shell"], obs, n_rounds=4)
        c = crystal_score(fit, Zo, sZ, obs, M["cen"], M["shell"], obs, f0)
        Mc = c * phase / root
        w = tools.synth(Mc * f_mult)
        Psi = tools.synth(fit.theta() @ np.concatenate([[1.0], f0["a"]]) * root * phase)
        Q = np.fft.rfftn(w * P * (rho_bar - Psi))
        maps = {f"S{r}": np.fft.irfftn(Q * np.conj(kers[r]), s=tools.n_grid).astype(np.float32) for r in RADII}
        np.savez_compressed(path, **maps, objective=f0["objective"], a=f0["a"])
        print(f"[{time.time() - t0:.0f}s] {key}", flush=True)


def analyse(a_):
    """Two normalisations of each score map S:
    voxel  Z = (S - mu(x)) / sd(x) over the ground-state crystals (leave one out for those crystals)
    self   Z' = (Z - median) / (1.4826 MAD) over the crystal's own search region (removes the crystal's scale)
    Search region: 1.8-6 A from the protein. Hits are scored twice: against the full fit and against a fold fit."""
    from scipy.spatial import cKDTree

    ids, M, tools, _, _, hits, ligs, pxyz = setup(a_.K)
    region = (np.isfinite(tools._dist(pxyz, upper=6.0)) & (tools.d_pro > 1.8)).reshape(tools.n_grid)
    out = {"region_voxels": int(region.sum()), "radii": {}}
    for r in RADII:
        key = f"S{r}"
        N = np.stack([np.load(SOUT / f"null_{i}.npz")[key] for i in ids]).astype(np.float64)
        n = len(ids)
        sN, s2N = N.sum(0), (N**2).sum(0)

        def zmaps(S, loo=None):
            m = n if loo is None else n - 1
            mu = (sN - (0 if loo is None else loo)) / m
            var = ((s2N - (0 if loo is None else loo**2)) / m - mu**2) * m / (m - 1)
            Z = (S - mu) / np.sqrt(np.maximum(var, 1e-30))
            zr = Z[region]
            med = np.median(zr)
            return Z, (Z - med) / (1.4826 * np.median(np.abs(zr - med)))

        null = {"voxel": [], "self": []}
        for j in range(n):
            Z, Zs = zmaps(N[j], loo=N[j])
            null["voxel"].append(float(Z[region].max()))
            null["self"].append(float(Zs[region].max()))
        res = {"null_max": {k: {"median": round(float(np.median(v)), 2), "q95": round(float(np.quantile(v, 0.95)), 2),
                                "max": round(float(max(v)), 2)} for k, v in null.items()}, "hits": {}}
        for h in hits:
            lig = tools._expand(np.array([at["xyz"] for at in ligs[h]])) * tools.cellv
            near = (cKDTree(lig, boxsize=tools.cellv).query(tools.gcart, distance_upper_bound=2.0)[0] < 2.0)
            near = near.reshape(tools.n_grid) & region
            row = {"deposited_occupancy": float(np.median([at["occ"] for at in ligs[h]]))}
            for fitname, fn in (("full", f"hit_{h}"), ("fold", f"hitfold_{h}")):
                Z, Zs = zmaps(np.load(SOUT / f"{fn}.npz")[key].astype(np.float64))
                for norm, ZZ in (("voxel", Z), ("self", Zs)):
                    row[f"{fitname}_{norm}"] = {"site": round(float(ZZ[near].max()), 2),
                                                "elsewhere": round(float(ZZ[region & ~near].max()), 2)}
            res["hits"][h] = row
        out["radii"][str(r)] = res
        print(f"r = {r} A   null max (voxel) {res['null_max']['voxel']}   (self) {res['null_max']['self']}")
        for h, v in res["hits"].items():
            print(f"  {h} occ {v['deposited_occupancy']:.2f} | " + " | ".join(
                f"{k}: site {v[k]['site']:5.1f} else {v[k]['elsewhere']:5.1f}"
                for k in ("full_voxel", "fold_voxel", "full_self", "fold_self")))
    (SOUT / "summary.json").write_text(json.dumps(out, indent=1) + "\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stage", choices=["score", "analyse"])
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--hit-fold", action="store_true", help="score the hits against a fold fit, as the nulls are")
    a_ = p.parse_args(argv)
    SOUT.mkdir(parents=True, exist_ok=True)
    (score if a_.stage == "score" else analyse)(a_)
    return 0


if __name__ == "__main__":
    sys.exit(main())
