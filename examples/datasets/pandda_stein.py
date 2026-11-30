"""PanDDA-style analysis with Stein maps as input, against the standard 2mFo-DFc input.

The same statistics run on two map families at 2.5 A:

* ``fwt``   each dataset's own Dimple-refined 2mFo-DFc (FWT/PHWT), the standard PanDDA input
* ``fw``    French–Wilson 2mFo-DFc against the same common model, no per-dataset refinement
* ``stein`` Stein full maps D F_model + c/R against one common model, no per-dataset refinement

Ground state: the 34 DMSO controls. Per voxel in a protein mask (within 6 A of protein
atoms) and following PanDDA (Pearce et al. 2017):

    mu_v            mean over the ground-state datasets
    sigma_u,k       dataset uncertainty: robust sd (MAD) of rho_k - mu over the mask
    sigma_s,v       structural spread: sqrt(max(var_v - mean_k sigma_u,k^2, 0))
    z_k,v           (rho_k - mu_v) / sqrt(sigma_s,v^2 + sigma_u,k^2)

Each map is first put on the scale of the ground-state mean by a least-squares scale over
the mask (PanDDA's mean-map scaling). Events are connected blobs of z > 2.5 with peak z >= 3
and volume >= 10 A^3. For each event, 1 - BDC is chosen as in PanDDA: the value at which the
event map (rho - BDC mu) / (1 - BDC) is least correlated with mu around the event relative
to the correlation over the whole mask. Controls are analysed leave-one-out (their own map
removed from mu and sigma), which gives the false-event rate. A hit counts as found when
an event contains a voxel within 2 A of a modelled ligand atom.

    python -m examples.datasets.pandda_stein
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import maptbx, miller, xray  # noqa: F401
import iotbx.mtz  # noqa: F401
import iotbx.pdb  # noqa: F401

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from examples.datasets.mac1_dmso import DEFAULT_DIR as DMSO
from examples.datasets.mac1_ligand_fit import HIT_DIR, _ligand_xrs
from examples.datasets.mac1_series import REF, WORK

OUT = Path(__file__).resolve().parent / "data" / "pandda_stein"


D_MIN = 2.5


def _gridding(cs, d_min: float = 2.5):
    """d_min/3 sampling, but no finer than PanDDA's default 0.5 A grid (memory at high resolution)."""
    return maptbx.crystal_gridding(cs.unit_cell(), d_min=d_min, resolution_factor=max(1 / 3, 0.5 / d_min),
                                   space_group_info=cs.space_group_info())


def _map_from(indices, coeffs: np.ndarray, cs, g) -> np.ndarray:
    from cctbx.array_family import flex

    ms = miller.set(cs, flex.miller_index([tuple(int(v) for v in r) for r in indices]), anomalous_flag=False)
    a = ms.array(data=flex.complex_double(np.ascontiguousarray(coeffs)))
    a = a.resolution_filter(d_min=D_MIN)
    f = a.fft_map(crystal_gridding=g)
    f.apply_volume_scaling()
    return f.real_map_unpadded().as_numpy_array().astype(np.float32)


def fwt_map(mtz: Path, cs, g) -> np.ndarray:
    ma = {a.info().label_string(): a for a in iotbx.mtz.object(str(mtz)).as_miller_arrays()}
    a = next(v for k, v in ma.items() if k.startswith("FWT"))
    return _map_from(np.asarray(a.indices()), np.asarray(a.data()), cs, g)


def stein_map(npz: Path, cs, g, key: str = "stein_full") -> np.ndarray:
    z = np.load(npz)
    return _map_from(z["hkl"], z[key] / float(z["k_total"]), cs, g)


def _blobs(z: np.ndarray, mask: np.ndarray, voxel_vol: float, cut: float = 2.5, peak: float = 3.0,
           min_vol: float = 10.0) -> list[np.ndarray]:
    """Connected blobs of z > cut (26-connectivity, periodic), kept if volume >= min_vol and peak >= peak."""
    from scipy import ndimage

    lab, n = ndimage.label((z > cut) & mask, structure=np.ones((3, 3, 3)))
    if n == 0:
        return []
    parent = np.arange(n + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for ax in range(3):                       # union labels touching across periodic faces
        a_, b_ = np.take(lab, 0, axis=ax), np.take(lab, -1, axis=ax)
        both = (a_ > 0) & (b_ > 0)
        for u, v in set(zip(a_[both].tolist(), b_[both].tolist())):
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[rv] = ru
    root = np.array([find(i) for i in range(n + 1)])
    flat = root[lab.ravel()]
    vox = np.flatnonzero(flat)
    order = np.argsort(flat[vox], kind="stable")
    vox = vox[order]
    labs = flat[vox]
    cuts = np.flatnonzero(np.diff(labs)) + 1
    zf = z.ravel()
    out = []
    for grp in np.split(vox, cuts):
        if grp.size * voxel_vol >= min_vol and zf[grp].max() >= peak:
            out.append(grp)
    return out


def _one_minus_bdc(rho: np.ndarray, mu: np.ndarray, mask: np.ndarray, blob: np.ndarray, near: np.ndarray) -> float:
    """PanDDA's choice: maximise corr_global(E, mu) - corr_local(E, mu) over BDC."""
    loc = np.zeros(mask.size, bool)
    loc[near] = True
    loc = loc.reshape(mask.shape) & mask
    best, best_b = -np.inf, 0.0
    r, m = rho[mask], mu[mask]
    rl, ml = rho[loc], mu[loc]
    for b in np.arange(0.0, 0.96, 0.01):
        e, el = r - b * m, rl - b * ml
        cg = np.corrcoef(e, m)[0, 1]
        cl = np.corrcoef(el, ml)[0, 1]
        if cg - cl > best:
            best, best_b = cg - cl, b
    return round(1 - best_b, 2)


def run(families: list[str], d_min: float = 2.5, ctrl_work: Path = WORK, hit_work: Path = HIT_DIR / "coef",
        out_name: str = "pandda_stein.json") -> dict:
    from phridge.contrib.intensity_ll.maxent import distance_to_sites, grid_cart

    OUT.mkdir(parents=True, exist_ok=True)
    ref = iotbx.pdb.input(file_name=str(REF))
    cs = ref.crystal_symmetry()
    global D_MIN
    D_MIN = d_min
    g = _gridding(cs, d_min)
    n_real = g.n_real()
    h = ref.construct_hierarchy()
    prot = np.asarray(h.select(h.atom_selection_cache().selection("protein")).atoms().extract_xyz())
    mask = distance_to_sites(prot, cs, n_real) < 6.0
    voxel_vol = cs.unit_cell().volume() / np.prod(n_real)
    ctrl = json.loads((DMSO / "controls.json").read_text())["ids"]
    hits = [r["id"] for r in json.loads((HIT_DIR / "ligand_fit_likelihood.json").read_text())["hits"]]
    # PanDDA's own 1-BDC for each hit, from the deposited event-map file names
    import re

    from examples.datasets.mac1_dmso import open_archive

    dep_bdc = {}
    for n in open_archive().namelist():
        m_ = re.match(r"(UCSF-P\d+)/.*event_\d+_1-BDC_([0-9.]+)_map", n)
        if m_ and m_.group(1) in hits:
            dep_bdc.setdefault(m_.group(1), []).append(float(m_.group(2)))
    out: dict = {"n_ground": len(ctrl), "n_hits": len(hits), "families": {}}
    cart = grid_cart(cs, n_real)
    for fam in families:
        key = {"stein": "stein_full", "fw": "fw_full"}.get(fam)
        load = (lambda d, base: fwt_map(base / d / f"{d}_dimple_refined.mtz", cs, g)) if fam == "fwt" else \
            (lambda d, base, key=key: stein_map((ctrl_work if base == DMSO else hit_work) / f"{d}.npz", cs, g, key))
        # masked storage: only voxels inside the protein mask are kept per dataset
        midx = np.flatnonzero(mask.ravel())
        G = np.stack([load(d, DMSO).ravel()[midx] for d in ctrl]).astype(np.float32)
        mu0 = G.mean(0)

        def scaled(r):
            k = float((r * mu0).sum() / (r**2).sum())
            return (r * k).astype(np.float32)

        G = np.stack([scaled(r) for r in G])
        S, S2 = G.astype(np.float64).sum(0), (G.astype(np.float64) ** 2).sum(0)
        K = G.shape[0]

        def stats(exclude=None):
            if exclude is not None:
                s, s2, k = S - G[exclude], S2 - G[exclude].astype(np.float64) ** 2, K - 1
            else:
                s, s2, k = S, S2, K
            mu = s / k
            var = np.maximum(s2 / k - mu**2, 0) * k / (k - 1)
            return mu, var

        su = []
        for i in range(K):
            mu, _ = stats(exclude=i)
            dlt = G[i] - mu
            su.append(1.4826 * np.median(np.abs(dlt - np.median(dlt))))
        su = np.array(su)
        su_mean2 = float(np.mean(su**2))

        def full(v: np.ndarray) -> np.ndarray:
            out_ = np.zeros(mask.size, np.float32)
            out_[midx] = v
            return out_.reshape(mask.shape)

        def zmap(rho_m, exclude=None):
            mu, var = stats(exclude)
            dlt = rho_m - mu
            sig_u = 1.4826 * np.median(np.abs(dlt - np.median(dlt)))
            sig_s = np.sqrt(np.maximum(var - su_mean2, 0))
            return full(dlt / np.sqrt(sig_s**2 + sig_u**2)), mu, sig_u

        print(f"  {fam}: ground state built ({K} maps, {midx.size} masked voxels)", flush=True)
        res = {"controls": [], "hits": []}
        for i, d in enumerate(ctrl):
            z, _, _ = zmap(G[i], exclude=i)
            bl = _blobs(z, mask, voxel_vol)
            res["controls"].append({"id": d, "n_events": len(bl), "z_max": round(float(z[mask].max()), 2)})
        for d in hits:
            rho_m = scaled(load(d, HIT_DIR).ravel()[midx])
            z, mu_m, sig_u = zmap(rho_m)
            rho, mu = full(rho_m), full(mu_m)
            bl = _blobs(z, mask, voxel_vol)
            lig_xrs, lig_xyz, _ = _ligand_xrs(d, cs)
            dl = distance_to_sites(lig_xyz, cs, n_real).ravel()
            near_lig = np.flatnonzero(dl < 2.0)
            hit_blob = [b for b in bl if np.intersect1d(b, near_lig).size]
            from examples.datasets.maxent_screen import _interp

            zl = _interp(z, cs, lig_xyz)
            row = {"id": d, "pandda_deposit_one_minus_bdc": dep_bdc.get(d), "n_events": len(bl), "found": bool(hit_blob), "ligand_z_mean": round(float(zl.mean()), 2),
                   "ligand_z_max": round(float(zl.max()), 2), "sigma_u": round(float(sig_u), 4)}
            if hit_blob:
                b = max(hit_blob, key=len)
                near_ev = np.flatnonzero(distance_to_sites(cart.reshape(-1, 3)[b][:: max(1, len(b) // 200)], cs,
                                                           n_real).ravel() < 3.0)
                row["one_minus_bdc"] = _one_minus_bdc(rho, mu, mask, b, near_ev)
                row["event_volume_A3"] = round(len(b) * voxel_vol, 1)
                row["event_peak_z"] = round(float(z.ravel()[b].max()), 2)
            res["hits"].append(row)
        fp = np.array([c["n_events"] for c in res["controls"]])
        res["summary"] = {
            "hits_found": int(sum(h_["found"] for h_ in res["hits"])),
            "ligand_z_mean_median": round(float(np.median([h_["ligand_z_mean"] for h_ in res["hits"]])), 2),
            "events_per_hit_dataset_median": float(np.median([h_["n_events"] for h_ in res["hits"]])),
            "false_events_per_control_mean": round(float(fp.mean()), 2),
            "controls_with_any_event": int((fp > 0).sum()),
            "control_z_max_median": round(float(np.median([c["z_max"] for c in res["controls"]])), 2),
            "sigma_u_ground_median": round(float(np.median(su)), 4),
        }
        out["families"][fam] = res
        s = res["summary"]
        print(f"{fam:<6} hits found {s['hits_found']}/{len(hits)}  ligand z (median of means) {s['ligand_z_mean_median']}  "
              f"events/hit dataset {s['events_per_hit_dataset_median']}  false events/control {s['false_events_per_control_mean']} "
              f"({s['controls_with_any_event']}/{K} controls with any)  control max z {s['control_z_max_median']}", flush=True)
        for h_ in res["hits"]:
            print(f"   {h_['id']} found {h_['found']!s:<5} events {h_['n_events']:2d}  ligand z mean {h_['ligand_z_mean']:5.2f} "
                  f"max {h_['ligand_z_max']:5.2f}  1-BDC {h_.get('one_minus_bdc')} (deposit {h_['pandda_deposit_one_minus_bdc']})",
                  flush=True)
    out["d_min"] = d_min
    (OUT / out_name).write_text(json.dumps(out, indent=1) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="PanDDA-style analysis: Stein maps vs 2mFo-DFc input")
    p.add_argument("--families", nargs="*", default=["fwt", "fw", "stein"],
                   help="fwt: Dimple-refined 2mFo-DFc; fw: French-Wilson 2mFo-DFc on the common model; stein")
    p.add_argument("--d-min", type=float, default=2.5, dest="d_min")
    args = p.parse_args(argv)
    if args.d_min == 2.5:
        run(args.families)
    else:
        tag = f"{args.d_min:g}"
        run(args.families, args.d_min, WORK.parent / f"mac1_series_{tag}", HIT_DIR / f"coef_{tag}",
            f"pandda_stein_{tag}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
