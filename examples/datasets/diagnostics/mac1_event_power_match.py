import cctbx
from cctbx import maptbx, miller, xray
import iotbx.pdb, mmtbx.model
import json, sys, numpy as np
sys.path.insert(0, "/home/claude/phridge")
import examples.datasets.mac1_ligand_fit as f
from examples.datasets.mac1_series import REF
from examples.datasets.mac1_series_analysis import build_basis, hkl_keys, _nuisance, _project_out
from examples.datasets.maxent_screen import _interp
from cctbx.array_family import flex
from phridge.contrib.intensity_ll.maxent import distance_to_sites
ids = json.load(open("/home/claude/phridge/examples/datasets/data/mac1_dmso/controls.json"))["ids"]
B = build_basis(ids)
cs, hkl, shell, ph_ref = B["cs"], B["hkl"], B["shell"], B["ph_ref"]; N = hkl.shape[0]
g_ = maptbx.crystal_gridding(cs.unit_cell(), d_min=2.5, resolution_factor=1/3, space_group_info=cs.space_group_info())
mset = miller.set(cs, flex.miller_index([tuple(int(v) for v in r_) for r_ in hkl]), anomalous_flag=False)
def to_map(c):
    m = mset.array(data=flex.complex_double(np.ascontiguousarray(c * ph_ref))).fft_map(crystal_gridding=g_)
    m.apply_volume_scaling(); return m.real_map_unpadded().as_numpy_array()
h = iotbx.pdb.input(file_name=str(REF)).construct_hierarchy()
dm = distance_to_sites(np.asarray(h.atoms().extract_xyz()), cs, g_.n_real())
dp = distance_to_sites(np.asarray(h.select(h.atom_selection_cache().selection("protein")).atoms().extract_xyz()), cs, g_.n_real())
hits = [r["id"] for r in json.load(open(f.HIT_DIR / "ligand_fit_likelihood.json"))["hits"]]
rows = []
for d in hits:
    z = np.load(f.HIT_DIR / "coef" / f"{d}.npz")
    pos = {k: i for i, k in enumerate(hkl_keys(z["hkl"]))}
    idx = np.array([pos.get(k, -1) for k in B["keys"]]); have = idx >= 0; ii = np.where(have, idx, 0)
    fm = z["f_model"][ii]; ph = fm / np.abs(fm); kt = float(z["k_total"])
    x = np.where(have, np.real(z["stein_diff"][ii] * np.conj(ph)) / kt, 0)
    a = z["sigma_a"][ii] * np.abs(fm) / kt
    U = np.concatenate([_nuisance(hkl, a, cs), B["EXT"]], 1)[have]
    xp = np.zeros(N); xp[have] = _project_out(x[have], U)
    lig_xrs, lig_xyz, _ = f._ligand_xrs(d, cs)
    dl = distance_to_sites(lig_xyz, cs, g_.n_real()); bg = (dp < 8) & (dm > 3) & (dl > 3)
    def stats(c):
        m = to_map(c); b = m[bg]; v = _interp(m, cs, lig_xyz)
        return round(float(b.std()), 4), round((float(v.mean()) - float(np.median(b))) / float(b.std()), 2), round(float(np.mean(v > np.quantile(b, .99))), 2)
    row = {"id": d, "short": stats(np.where(have, xp - B["ground"], 0))}
    for tag, kw in (("D0.5", {"fixed_d": 0.5}), ("D0.5pm", {"fixed_d": 0.5, "power_match": True}),
                    ("r4pm", {"power_match": True, "r4": True})):
        r_ = 4 if kw.pop("r4", False) else 0
        L = f.likelihood_fit(d, B, r_, n_rounds=2, **kw)
        lik = np.real(L["coef_common"] * np.conj(ph_ref)) / kt
        lp = np.zeros(N); lp[have] = _project_out(lik[have], U)
        row[tag] = {"free": L["target_free"][1], "sigma_a": L["sigma_a_rounds"][-1], "map": stats(lik), "map_proj": stats(lp)}
    rows.append(row)
    print(d, "short", row["short"], " | ".join(f"{t} free {row[t]['free']} {row[t]['map']} {row[t]['map_proj']}" for t in ("D0.5", "D0.5pm", "r4pm")), flush=True)
json.dump(rows, open(f.HIT_DIR / "diag_power_match.json", "w"), indent=1)
for key in ("short",):
    print("median short (bg sd, z, det):", np.median([r[key] for r in rows], 0))
for tag in ("D0.5", "D0.5pm", "r4pm"):
    print(tag, "median free", np.median([r[tag]["free"] for r in rows]), "map", np.median([r[tag]["map"] for r in rows], 0), "proj", np.median([r[tag]["map_proj"] for r in rows], 0))
