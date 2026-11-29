"""Stratified post-molecular-replacement screen over the PDB: Stein vs French–Wilson maps.

For a target entry with deposited intensities, a partner entry of the same protein in the
same crystal form (identical protein chain sequences, same space group, cell edges within
1% and angles within 1 degree) plays the molecular-replacement model. The partner is
stripped to protein and metals, set isotropic at the target's Wilson B, brought onto the
target's origin (discrete and continuous origin shifts and the symmetry operators of the
space group; accepted when the median nearest-CA distance is below 1 A), and used without
refinement. sigma_A is fitted against the target intensities; maps are made; density is
read at the target's ligands, waters and moved side chains, as in ``apo_mr_screen``.

Steps (each writes JSON under ``--work``)::

    python -m examples.datasets.mr_pipeline index                 # PDB index files -> table
    python -m examples.datasets.mr_pipeline select --per-bin 20   # stratified target/partner pairs
    python -m examples.datasets.mr_pipeline run --workers 8 --device cuda
    python -m examples.datasets.mr_pipeline summarize

Resolution bins (A): [3.0, 2.5), [2.5, 2.0), [2.0, 1.75), [1.75, 1.5), [1.5, 1.25), < 1.25.
Only files.rcsb.org is used (index files, mmCIF models, sf-cif); no search API.
"""

from __future__ import annotations

try:  # cctbx before torch: importing torch first segfaults cctbx's Boost.Python extensions
    import cctbx  # noqa: F401
    from cctbx import xray  # noqa: F401
    import iotbx.pdb  # noqa: F401
    import mmtbx.f_model  # noqa: F401
    import mmtbx.model  # noqa: F401
except ImportError:
    pass

import argparse
import hashlib
import json
import random
import sys
import time
import traceback
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np

RCSB = "https://files.rcsb.org"
INDEX_FILES = {
    "resolu.idx": "/pub/pdb/derived_data/index/resolu.idx",
    "entries.idx": "/pub/pdb/derived_data/index/entries.idx",
    "crystal.idx": "/pub/pdb/derived_data/index/crystal.idx",
    "pdb_seqres.txt": "/pub/pdb/derived_data/pdb_seqres.txt",
}
BINS = [(3.0, 2.5), (2.5, 2.0), (2.0, 1.75), (1.75, 1.5), (1.5, 1.25), (1.25, 0.0)]
BIN_LABELS = ["3.00-2.50", "2.50-2.00", "2.00-1.75", "1.75-1.50", "1.50-1.25", "<1.25"]
ADDITIVES = {"GOL", "SO4", "FMT", "NO3", "MOH", "PO4", "CL", "EDO", "DMS", "ACT", "PEG", "PGE", "MPD",
             "BME", "TRS", "EPE", "IOD", "BR", "NA", "K", "PG4", "1PE", "IPA", "ACY", "CIT"}
METALS = {"ZN", "CA", "MG", "MN", "FE", "FE2", "CU", "CU1", "NI", "CO", "CD", "HG"}
DEFAULT_WORK = Path(__file__).resolve().parent / "data" / "mr_pipeline"


def _get(url: str, dest: Path, timeout: int = 600) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "phridge/0.1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.rename(dest)
    return dest


def has_intensities(pdb_id: str, nbytes: int = 65536) -> bool:
    """Peek at the first ``nbytes`` of the sf-cif (HTTP range) for intensity columns."""
    req = urllib.request.Request(f"{RCSB}/download/{pdb_id}-sf.cif",
                                 headers={"User-Agent": "phridge/0.1.0", "Range": f"bytes=0-{nbytes - 1}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        head = r.read(nbytes).decode(errors="replace")
    return ("_refln.intensity_meas" in head) or ("_refln.pdbx_I_plus" in head)


# ---------------------------------------------------------------- index
def build_index(work: Path) -> dict[str, dict[str, Any]]:
    """One record per X-ray entry: resolution, space group, cell, protein sequence key."""
    raw = work / "index"
    for name, path in INDEX_FILES.items():
        _get(RCSB + path, raw / name)
    res: dict[str, float] = {}
    for line in (raw / "resolu.idx").read_text().splitlines():
        p = [x.strip() for x in line.split(";")]
        if len(p) == 2 and len(p[0]) == 4:
            try:
                res[p[0].lower()] = float(p[1])
            except ValueError:
                pass
    xray = set()
    for line in (raw / "entries.idx").read_text(errors="replace").splitlines():
        p = line.split("\t")
        if len(p) >= 8 and p[7].strip() == "X-RAY DIFFRACTION":
            xray.add(p[0].strip().lower())
    cryst: dict[str, tuple] = {}
    for line in (raw / "crystal.idx").read_text().splitlines():
        p = line.split()
        if len(p) >= 10 and p[1] == "CRYST1" and len(p[0]) == 4:
            try:
                cell = tuple(float(x) for x in p[2:8])
            except ValueError:
                continue
            cryst[p[0].lower()] = (cell, " ".join(p[8:-1]))
    seqs: dict[str, set] = defaultdict(set)
    with open(raw / "pdb_seqres.txt") as f:
        head = None
        for line in f:
            if line.startswith(">"):
                head = line
            elif head is not None:
                if " mol:protein " in head:
                    s = line.strip()
                    if len(s) >= 30:
                        seqs[head[1:5].lower()].add(s)
                head = None
    table = {}
    for pid in xray:
        if pid not in res or pid not in cryst or pid not in seqs or res[pid] <= 0:
            continue
        cell, sg = cryst[pid]
        key = hashlib.sha1("|".join(sorted(seqs[pid])).encode()).hexdigest()[:16]
        table[pid] = {"d_min": res[pid], "cell": cell, "sg": sg, "seq": key, "n_seq": len(seqs[pid])}
    out = work / "index.json"
    out.write_text(json.dumps(table))
    return table


def _bin(d: float) -> Optional[int]:
    for i, (hi, lo) in enumerate(BINS):
        if lo <= d < hi or (i == 0 and d == hi):
            return i
    return None


def _same_form(c1: tuple, c2: tuple, edge_tol: float = 0.01, angle_tol: float = 1.0) -> bool:
    return all(abs(a - b) <= edge_tol * a for a, b in zip(c1[:3], c2[:3])) and \
        all(abs(a - b) <= angle_tol for a, b in zip(c1[3:], c2[3:]))


def select_pairs(table: dict, per_bin: int, oversample: int, seed: int) -> list[dict]:
    """Stratified targets with a same-form partner; ``oversample`` candidates per wanted target."""
    groups: dict[tuple, list[str]] = defaultdict(list)
    for pid, r in table.items():
        groups[(r["seq"], r["sg"])].append(pid)
    rng = random.Random(seed)
    cand: dict[int, list[dict]] = defaultdict(list)
    for members in groups.values():
        if len(members) < 2:
            continue
        for t in members:
            b = _bin(table[t]["d_min"])
            if b is None:
                continue
            partners = [p for p in members if p != t and _same_form(table[t]["cell"], table[p]["cell"])]
            if not partners:
                continue
            partner = min(partners, key=lambda p: sum(abs(x - y) for x, y in zip(table[t]["cell"], table[p]["cell"])))
            cand[b].append({"target": t, "partner": partner, "bin": BIN_LABELS[b], "d_min": table[t]["d_min"],
                            "sg": table[t]["sg"]})
    plan = []
    for b in range(len(BINS)):
        c = cand[b]
        rng.shuffle(c)
        seen = set()
        picked = []
        for x in c:  # one target per protein family per bin, for diversity
            fam = table[x["target"]]["seq"]
            if fam in seen:
                continue
            seen.add(fam)
            picked.append(x)
            if len(picked) >= per_bin * oversample:
                break
        plan.extend(picked)
    return plan


# ---------------------------------------------------------------- placement
def _ca_xyz(h) -> np.ndarray:
    return np.array([a.xyz for a in h.atoms() if a.name.strip() == "CA" and a.parent().altloc in ("", "A")])


def align_origin(partner_h, target_h, cs) -> tuple[Any, float, str]:
    """Bring the partner onto the target's origin: symmetry ops x discrete and continuous
    origin shifts (structure seminvariants). Returns (rt in fractional coordinates as
    (R, t), median nearest-CA distance in A, description)."""
    from cctbx import sgtbx

    uc = cs.unit_cell()
    sg = cs.space_group()
    ca_p, ca_t = _ca_xyz(partner_h), _ca_xyz(target_h)
    if len(ca_p) < 10 or len(ca_t) < 10:
        raise ValueError("too few CA atoms")
    fp = np.array([uc.fractionalize(tuple(x)) for x in ca_p])
    ft = np.array([uc.fractionalize(tuple(x)) for x in ca_t])
    orth = np.array(uc.orthogonalization_matrix()).reshape(3, 3)
    ssi = sgtbx.structure_seminvariants(sg)
    discrete = [[0.0, 0.0, 0.0]]
    continuous = []
    for vm in ssi.vectors_and_moduli():
        v = np.array(vm.v, dtype=float)
        if vm.m == 0:
            continuous.append(v / np.max(np.abs(v)))
        else:
            discrete = [list(np.array(d) + k * v / vm.m) for d in discrete for k in range(vm.m)]
    rng = np.random.default_rng(0)
    sub_t = ft[rng.choice(len(ft), size=min(len(ft), 400), replace=False)]

    def score(g: np.ndarray) -> float:
        d = sub_t[:, None, :] - g[None, :, :]
        d -= np.round(d)
        dist = np.sqrt(((d @ orth.T) ** 2).sum(-1)).min(1)
        return float(np.median(dist))

    best = (np.inf, None, "")
    for op in sg.all_ops():
        R = np.array(op.r().as_double()).reshape(3, 3)
        t = np.array(op.t().as_double())
        g0 = fp @ R.T + t
        for dshift in discrete:
            g = g0 + np.array(dshift)
            shift_c = np.zeros(3)
            for cdir in continuous:  # polar axis: line search on a coarse grid then refine
                grid = np.linspace(0, 1, 41)[:-1]
                vals = [score(g + s * cdir) for s in grid]
                s0 = grid[int(np.argmin(vals))]
                fine = s0 + np.linspace(-0.025, 0.025, 11)
                vals = [score(g + s * cdir) for s in fine]
                shift_c = shift_c + fine[int(np.argmin(vals))] * cdir
            sc = score(g + shift_c)
            if sc < best[0]:
                best = (sc, (R, t + np.array(dshift) + shift_c), f"op {op.as_xyz()} shift {np.round(np.array(dshift) + shift_c, 3).tolist()}")
    return best[1], best[0], best[2]


def prepare_partner(partner_path: Path, target_h, cs, b_iso: float, out_path: Path) -> dict:
    import iotbx.pdb

    h = iotbx.pdb.input(file_name=str(partner_path)).construct_hierarchy()
    asc = h.atom_selection_cache()
    keep = asc.selection("(protein or " + " or ".join(f"resname {m}" for m in sorted(METALS)) + ") and not (element H or element D)")
    h = h.select(keep)
    rt, med, desc = align_origin(h, target_h, cs)
    if med > 1.0:
        raise ValueError(f"no origin alignment (median nearest-CA {med:.2f} A)")
    uc = cs.unit_cell()
    R, t = rt
    for a in h.atoms():
        f = np.array(uc.fractionalize(a.xyz)) @ R.T + t
        a.set_xyz(uc.orthogonalize(tuple(f)))
        a.set_b(b_iso)
        a.set_uij((-1, -1, -1, -1, -1, -1))
    h.write_pdb_file(str(out_path), crystal_symmetry=cs)
    return {"median_nearest_ca": round(med, 3), "placement": desc}


# ---------------------------------------------------------------- probes and one run
def _probes(target_h, partner_h) -> dict[str, np.ndarray]:
    from examples.datasets.apo_mr_screen import movers

    asc = target_h.atom_selection_cache()
    het = [rg for rg in target_h.residue_groups() for ag in rg.atom_groups()
           if ag.resname.strip() not in ADDITIVES | METALS | {"HOH"} and not iotbx_is_protein(ag)]
    p_xyz = np.array(partner_h.atoms().extract_xyz())
    lig = []
    for rg in het:
        for a in rg.atoms():
            if a.element.strip().upper() in ("H", "D"):
                continue
            if np.min(np.linalg.norm(p_xyz - np.array(a.xyz), axis=1)) > 1.0:
                lig.append(a.xyz)
    out: dict[str, np.ndarray] = {}
    if len(lig) >= 4:
        out["ligand"] = np.array(lig)
    w = np.array(target_h.select(asc.selection("resname HOH")).atoms().extract_xyz())
    if len(w) >= 10:
        out["waters"] = w
    side = "protein and not (element H or element D) and not (name N or name CA or name C or name O)"
    mv = movers(partner_h, target_h, side)
    if len(mv) >= 10:
        out["movers"] = mv
    return out


def iotbx_is_protein(ag) -> bool:
    from iotbx.pdb import common_residue_names_get_class

    return common_residue_names_get_class(ag.resname) in ("common_amino_acid", "modified_amino_acid")


def run_pair(pair: dict, work: Path, device: str) -> dict:
    import cctbx  # noqa: F401  (cctbx before torch)
    from cctbx import xray  # noqa: F401
    import iotbx.pdb
    import mmtbx.model  # noqa: F401

    from examples.datasets.apo_mr_screen import wilson_b
    from examples.datasets.deposited_intensities import build_mtz
    from examples.datasets.map_screen import _shell_table
    from examples.datasets.stein_ligand_benchmark import _at, _map, _near, _rms, french_wilson_maps
    from phridge.client.intensity.cli import from_files

    t0 = time.time()
    t, p = pair["target"], pair["partner"]
    d = work / "entries" / t
    if not (d / f"{t}-sf.cif").exists() and not has_intensities(t):
        raise ValueError("NoIntensities: sf-cif header has no intensity columns")
    sf = _get(f"{RCSB}/download/{t}-sf.cif", d / f"{t}-sf.cif")
    tmodel = _get(f"{RCSB}/download/{t}.cif", d / f"{t}.cif")
    pmodel = _get(f"{RCSB}/download/{p}.cif", d / f"partner_{p}.cif")
    mtz = d / f"{t}.mtz"
    if not mtz.exists():
        info = build_mtz(sf, mtz)  # raises when the sf-cif has no intensities
        (d / "mtz_info.json").write_text(json.dumps(info))
    info = json.loads((d / "mtz_info.json").read_text())
    tin = iotbx.pdb.input(file_name=str(tmodel))
    th = tin.construct_hierarchy()
    cs = tin.crystal_symmetry()
    b = wilson_b(mtz)
    placed = d / f"partner_{p}_placed.pdb"
    place = prepare_partner(pmodel, th, cs, b, placed)
    ph = iotbx.pdb.input(file_name=str(placed)).construct_hierarchy()
    probes = _probes(th, ph)

    m = from_files(str(placed), str(mtz), target="intensity", device=device, use_bulk_solvent=True)
    m.estimate_sigma_a()
    res = m.compute_all_map_coefficients(gauss_markov=False)
    fw_full, fw_diff, _ = french_wilson_maps(m)
    coeffs = {"fw": (fw_full, fw_diff), "posterior": (res["model"], res["difference"]),
              "stein": (res["stein_full"], res["stein_difference"])}
    prot = np.array(th.select(th.atom_selection_cache().selection("protein and not (element H or element D)"))
                    .atoms().extract_xyz())
    near = {label: _near(prot, xyz) for label, xyz in probes.items()}
    near = {k: v for k, v in near.items() if len(v) >= 10}
    # reference: complete deposited target model through the phridge structure-factor engine;
    # maps are built one at a time to bound memory on large cells
    t_xrs = tin.xray_structure_simple(crystal_symmetry=cs)
    fmap = _map(m.sf.f_calc(t_xrs, m.i_obs, d_min=m.i_obs.d_min()))
    truth = {k: _at(fmap, cs, probes[k]) / _at(fmap, cs, near[k]) for k in near}
    del fmap
    out: dict = {**pair, **place, "wilson_b": round(b, 2), "mtz": info,
                 "sigma_a_mean": round(float(np.mean(np.asarray(m.sigma_a_per_refl))), 3), "probes": {}}
    for k in near:
        out["probes"][k] = {"n_atoms": int(len(probes[k])), "truth_ratio": round(truth[k], 4)}
    for name, (full, diff) in coeffs.items():
        mf = _map(full)
        pv = {k: _at(mf, cs, near[k]) for k in near}
        fv = {k: _at(mf, cs, probes[k]) for k in near}
        del mf
        md = _map(diff)
        rms = _rms(md)
        for k in near:
            dv = _at(md, cs, probes[k])
            out["probes"][k][name] = {"full_recovery": round(fv[k] / pv[k] / truth[k], 3),
                                      "diff_recovery": round(dv / pv[k] / truth[k], 3),
                                      "contrast": round(dv / rms, 2)}
        del md
    sh = _shell_table(m, res)
    out["shells"] = sh
    i_obs = m.i_obs
    I = np.asarray(i_obs.data())
    s = np.asarray(i_obs.sigmas())
    dd = np.asarray(i_obs.d_spacings().data())
    outer = dd <= np.quantile(dd, 0.1)
    out["data"] = {"median_isig_outer": round(float(np.median(I[outer] / s[outer])), 2),
                   "neg_frac_outer": round(float(np.mean(I[outer] < 0)), 4),
                   "neg_frac": round(float(np.mean(I < 0)), 4), "n_refl": int(I.size)}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _worker(args: tuple) -> dict:
    pair, work, device = args
    res_path = work / "results" / f"{pair['target']}.json"
    if res_path.exists():
        return json.loads(res_path.read_text())
    try:
        out = run_pair(pair, work, device)
        out["status"] = "ok"
    except Exception as e:  # recorded, the screen goes on
        out = {**pair, "status": "failed", "error": f"{type(e).__name__}: {e}",
               "trace": traceback.format_exc(limit=4)}
    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- summary
def summarize(work: Path) -> dict:
    rows = [json.loads(f.read_text()) for f in sorted((work / "results").glob("*.json"))]
    ok = [r for r in rows if r.get("status") == "ok"]
    summary: dict = {"n_results": len(rows), "n_ok": len(ok),
                     "failures": dict(sorted(_count(r["error"].split(":")[0] for r in rows if r.get("status") != "ok").items()))}
    by_bin: dict = {}
    for label in BIN_LABELS:
        rb = [r for r in ok if r["bin"] == label]
        entry: dict = {"n": len(rb)}
        if rb:
            entry["sigma_a_mean"] = round(float(np.mean([r["sigma_a_mean"] for r in rb])), 3)
            entry["median_isig_outer"] = round(float(np.median([r["data"]["median_isig_outer"] for r in rb])), 2)
            entry["neg_frac_outer"] = round(float(np.median([r["data"]["neg_frac_outer"] for r in rb])), 3)
            ratios = [np.mean([x["R_score_acentric"] / x["R_curv_acentric"] for x in r["shells"][-3:]]) for r in rb]
            entry["score_over_curv_outer"] = round(float(np.median(ratios)), 3)
            for probe in ("ligand", "waters", "movers"):
                pr = [r["probes"][probe] for r in rb if probe in r["probes"]]
                if not pr:
                    continue
                entry[probe] = {"n": len(pr)}
                for fam in ("fw", "stein"):
                    entry[probe][fam] = {k: round(float(np.median([x[fam][k] for x in pr])), 3)
                                         for k in ("full_recovery", "diff_recovery", "contrast")}
        by_bin[label] = entry
    summary["by_bin"] = by_bin
    (work / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def _count(items) -> dict:
    c: dict = defaultdict(int)
    for x in items:
        c[x] += 1
    return c


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Stratified post-MR screen: Stein vs French–Wilson maps")
    p.add_argument("step", choices=["index", "select", "run", "summarize"])
    p.add_argument("--work", default=str(DEFAULT_WORK))
    p.add_argument("--per-bin", type=int, default=20)
    p.add_argument("--oversample", type=int, default=3, help="candidates per wanted target (many lack intensities)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="cpu", help="cpu, cuda or auto (phridge structure-factor engine)")
    p.add_argument("--limit", type=int, default=None, help="stop after this many ok results per bin")
    args = p.parse_args(argv)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    if args.step == "index":
        t = build_index(work)
        print(f"{len(t)} X-ray entries with cell, space group and protein sequences", flush=True)
    elif args.step == "select":
        table = json.loads((work / "index.json").read_text())
        plan = select_pairs(table, args.per_bin, args.oversample, args.seed)
        (work / "plan.json").write_text(json.dumps(plan, indent=1))
        counts = _count(x["bin"] for x in plan)
        print("candidates per bin:", {b: counts.get(b, 0) for b in BIN_LABELS}, flush=True)
    elif args.step == "run":
        plan = json.loads((work / "plan.json").read_text())
        want = args.limit or args.per_bin
        done: dict = defaultdict(int)
        jobs = [(x, work, args.device) for x in plan]
        if args.workers > 1:
            import multiprocessing as mp

            with mp.get_context("spawn").Pool(args.workers) as pool:
                for r in pool.imap_unordered(_worker, jobs):
                    print(r["target"], r["bin"], r["status"], r.get("error", ""), flush=True)
        else:
            for job in jobs:
                if done[job[0]["bin"]] >= want:
                    continue
                r = _worker(job)
                if r["status"] == "ok":
                    done[r["bin"]] += 1
                print(r["target"], r["bin"], r["status"], r.get("error", "")[:120], flush=True)
    else:
        print(json.dumps(summarize(work), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
