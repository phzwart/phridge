"""How the random-effects series terms t_k (K = 3, Mac1 ground state, 2.5 A) sit in real space.

Each term (scaled by sqrt(psi_k), so in units of its spread between crystals) is split into
  global  least-squares fit on per-shell scale (z x shell), anisotropic scale (z x direction cosines^2)
          and per-shell bulk solvent (F_mask along the model phase x shell): things a per-crystal scale,
          B or k_sol could produce
  local   the remainder
Both parts are synthesised along the model phase and sampled at the atoms of the reference model.
Localisation: protein/solvent rms ratio and the effective number of residues
N_eff = (sum_r e_r)^2 / sum_r e_r^2 over per-residue energies e_r (336 = evenly spread).

    python -m examples.datasets.mac1_series_localisation
"""

from __future__ import annotations

import cctbx  # noqa: F401
from cctbx import maptbx, miller  # noqa: F401
from cctbx.array_family import flex
import iotbx.pdb  # noqa: F401

import json
import sys

import numpy as np

from examples.datasets.mac1_ground_state import DMSO_DIR, OUT, REF
from examples.datasets.mac1_re_series import ROUT, _load
from examples.datasets.mac1_series_likelihood import _data
from examples.datasets.site_tools import SiteTools

LOUT = OUT / "series" / "localisation"


def n_eff(e):
    e = np.asarray(e)
    return float(e.sum() ** 2 / np.sum(e**2))


def main(K=3):
    ids = json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    M, g = _data(ids)
    full = _load(ROUT / f"full_K{K}.npz")
    root = np.sqrt(M["eps"] * M["Sig"])
    phase, shell, z = M["phase"], M["shell"], full.z
    s = M["s_cart"]
    s2 = np.sum(s**2, 1)
    cos_z2 = s[:, 2] ** 2 / s2
    fm_par = np.real(M["fmask"] * np.exp(-1j * phase)) / root
    cols, names = [], []
    for sh in range(int(shell.max()) + 1):
        m = (shell == sh).astype(float)
        cols += [z * m, z * m * (cos_z2 - cos_z2[shell == sh].mean()), fm_par * m]
        names += [f"scale_s{sh}", f"aniso_s{sh}", f"solvent_s{sh}"]
    G = np.stack(cols, 1)

    h = iotbx.pdb.input(file_name=str(REF)).construct_hierarchy()
    sel = h.select(h.atom_selection_cache().selection("not water and not element H"))
    atoms = [(a.parent().parent().parent().id, int(a.parent().parent().resseq.strip()), a.parent().resname.strip())
             for a in sel.atoms()]
    xyz = np.array(sel.atoms().extract_xyz())
    tools = SiteTools(M["hkl"], g["cell"], float(M["dref"].min()), xyz)
    fr = np.array(tools.uc.fractionalize(flex.vec3_double(xyz)))
    gi = np.round(fr * np.array(tools.n_grid)).astype(int) % np.array(tools.n_grid)
    keys = sorted({(c, r) for c, r, _ in atoms})
    lab = {k: next(a[2] for a in atoms if (a[0], a[1]) == k) for k in keys}
    amask = {k: np.array([(a[0], a[1]) == k for a in atoms]) for k in keys}
    dp = tools.d_pro.reshape(tools.n_grid)
    prot_v, solv_v = dp <= 1.5, ~np.isfinite(dp)

    def describe(x):
        mp = tools.synth(x * root * phase)
        at = mp[gi[:, 0], gi[:, 1], gi[:, 2]]
        e = np.array([np.mean(at[amask[k]] ** 2) for k in keys])
        order = np.argsort(e)[::-1]
        return mp, {"rms_protein": float(np.sqrt(np.mean(mp[prot_v] ** 2))),
                    "rms_solvent": float(np.sqrt(np.mean(mp[solv_v] ** 2))),
                    "n_eff_residues": round(n_eff(e), 1),
                    "top10pct_energy_fraction": round(float(e[order[: len(e) // 10]].sum() / e.sum()), 3),
                    "top_residues": [f"{keys[i][0]}{keys[i][1]}{lab[keys[i]]}" for i in order[:12]],
                    "per_residue_rms": np.sqrt(e).tolist()}

    # estimation noise of each term: delete-d jackknife over the six fold refits, terms aligned by Procrustes
    folds = [_load(ROUT / f"fold{i}_K{K}.npz") for i in range(6)]
    Tf = full.T * np.sqrt(full.psi)
    devs = []
    for f in folds:
        Tk = f.T * np.sqrt(f.psi)
        U, _, Vt = np.linalg.svd(Tk.T @ Tf)
        devs.append(Tk @ (U @ Vt) - Tf)
    B_ = len(folds)
    d_ = len(ids) / B_
    jk = np.sqrt((len(ids) - d_) / (d_ * B_))
    devs = np.stack(devs, 0)
    noise = (devs - devs.mean(0)) * jk                                     # (B, nr, K)
    out = {"keys": [f"{c}{r}" for c, r in keys], "terms": {}, "jackknife_scale": jk}
    for k in range(full.K):
        t = np.sqrt(full.psi[k]) * full.T[:, k]
        beta, *_ = np.linalg.lstsq(G, t, rcond=None)
        glob = G @ beta
        groups = {grp: float(np.sum((G[:, [i for i, n in enumerate(names) if n.startswith(grp)]] @
                                     beta[[i for i, n in enumerate(names) if n.startswith(grp)]]) ** 2) / np.sum(t**2))
                  for grp in ("scale", "aniso", "solvent")}
        rec = {"psi": float(full.psi[k]), "R2_global": round(float(1 - np.sum((t - glob) ** 2) / np.sum(t**2)), 3),
               "group_energy_fraction": {k_: round(v, 3) for k_, v in groups.items()}}
        for part, x in (("raw", t), ("local", t - glob), ("global", glob)):
            _, d = describe(x)
            rec[part] = d
        nm = [describe(noise[b, :, k])[1] for b in range(B_)]
        e_noise = np.sum([np.array(x["per_residue_rms"]) ** 2 for x in nm], 0)       # jackknife variance
        e_term = np.array(rec["raw"]["per_residue_rms"]) ** 2
        snr = np.sqrt(e_term / e_noise)
        rec["noise"] = {"rms_protein": float(np.sqrt(np.sum([x["rms_protein"] ** 2 for x in nm]))),
                        "rms_solvent": float(np.sqrt(np.sum([x["rms_solvent"] ** 2 for x in nm]))),
                        "per_residue_rms": np.sqrt(e_noise).tolist()}
        o = np.argsort(snr)[::-1]
        rec["residues_snr_gt2"] = [f"{keys[i][0]}{keys[i][1]}{lab[keys[i]]}:{snr[i]:.1f}" for i in o if snr[i] > 2]
        rec["n_residues_snr_gt2"] = int(np.sum(snr > 2))
        rec["energy_fraction_snr_gt2"] = round(float(e_term[snr > 2].sum() / e_term.sum()), 3)
        print(f"   noise  prot {rec['noise']['rms_protein']:.4f} solv {rec['noise']['rms_solvent']:.4f}  "
              f"residues SNR>2: {rec['n_residues_snr_gt2']} ({rec['energy_fraction_snr_gt2']} of energy) "
              f"{rec['residues_snr_gt2'][:14]}")
        out["terms"][f"t{k + 1}"] = rec
        print(f"t{k + 1}: R2 global {rec['R2_global']} {rec['group_energy_fraction']}")
        for part in ("raw", "global", "local"):
            d = rec[part]
            print(f"   {part:6s} prot {d['rms_protein']:.4f} solv {d['rms_solvent']:.4f} N_eff {d['n_eff_residues']}"
                  f"  top10% {d['top10pct_energy_fraction']}  {d['top_residues'][:8]}")
    LOUT.mkdir(parents=True, exist_ok=True)
    (LOUT / "localisation.json").write_text(json.dumps(out, indent=1))
    wob = json.loads((OUT / "series" / "wobble_views" / "wobble_residues.json").read_text())["residues"]
    print("wobble reference N_eff", round(n_eff([r["wobble_rms"] ** 2 for r in wob]), 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
