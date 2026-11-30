import cctbx
from cctbx import maptbx, miller, xray
import iotbx.pdb, mmtbx.model
import json, sys, numpy as np
sys.path.insert(0, "/home/claude/phridge")
import examples.datasets.mac1_ligand_fit as f
from examples.datasets.mac1_series import REF
from examples.datasets.mac1_series_analysis import build_basis, hkl_keys, _load
from examples.datasets.maxent_screen import _interp
from cctbx.array_family import flex
from phridge.contrib.intensity_ll.maxent import distance_to_sites
ids = json.load(open("/home/claude/phridge/examples/datasets/data/mac1_dmso/controls.json"))["ids"]
B = build_basis(ids)
cs, hkl, shell, ph_ref = B["cs"], B["hkl"], B["shell"], B["ph_ref"]; N = hkl.shape[0]
data, order, _ = _load(ids)
ground_raw = np.mean([np.real(z["stein_diff"][o] * np.conj(z["f_model"][o] / np.abs(z["f_model"][o]))) / float(z["k_total"]) for z, o in zip(data, order)], 0)
g_ = maptbx.crystal_gridding(cs.unit_cell(), d_min=2.5, resolution_factor=1/3, space_group_info=cs.space_group_info())
mset = miller.set(cs, flex.miller_index([tuple(int(v) for v in r_) for r_ in hkl]), anomalous_flag=False)
def to_map(c):
    m = mset.array(data=flex.complex_double(np.ascontiguousarray(c * ph_ref))).fft_map(crystal_gridding=g_)
    m.apply_volume_scaling(); return m.real_map_unpadded().as_numpy_array()
h = iotbx.pdb.input(file_name=str(REF)).construct_hierarchy()
dm = distance_to_sites(np.asarray(h.atoms().extract_xyz()), cs, g_.n_real())
dp = distance_to_sites(np.asarray(h.select(h.atom_selection_cache().selection("protein")).atoms().extract_xyz()), cs, g_.n_real())
def per_shell_project(v, cols, mask):
    out = v.copy()
    for s in range(shell.max() + 1):
        q = (shell == s) & mask
        M = np.stack([c[q] for c in cols], 1)
        coef, *_ = np.linalg.lstsq(M, v[q], rcond=None)
        out[q] = v[q] - M @ coef
    return out
hits = [r["id"] for r in json.load(open(f.HIT_DIR / "ligand_fit_likelihood.json"))["hits"]]
rows = []
for d in hits:
    z = np.load(f.HIT_DIR / "coef" / f"{d}.npz")
    pos = {k: i for i, k in enumerate(hkl_keys(z["hkl"]))}
    idx = np.array([pos.get(k, -1) for k in B["keys"]]); have = idx >= 0; ii = np.where(have, idx, 0)
    fm = z["f_model"][ii]; ph = fm / np.abs(fm); kt = float(z["k_total"])
    x = np.where(have, np.real(z["stein_diff"][ii] * np.conj(ph)) / kt, 0)
    amp = np.abs(fm) / kt
    lig_xrs, lig_xyz, _ = f._ligand_xrs(d, cs)
    dl = distance_to_sites(lig_xyz, cs, g_.n_real()); bg = (dp < 8) & (dm > 3) & (dl > 3)
    def stats(c):
        m = to_map(c); b = m[bg]; v = _interp(m, cs, lig_xyz)
        return [round(float(b.std()), 4), round((float(v.mean()) - float(np.median(b))) / float(b.std()), 2)]
    L = f.likelihood_fit(d, B, 0, n_rounds=2, fixed_d=0.5)
    Lc = f.likelihood_fit(d, B, 0, n_rounds=2, fixed_d=0.5, sz_bins=5)
    lik_cell = np.real(Lc["coef_common"] * np.conj(ph_ref)) / kt
    Braw = dict(B); Braw["ground"] = ground_raw
    Lrc = f.likelihood_fit(d, Braw, 0, n_rounds=2, fixed_d=0.5, sz_bins=5)
    lik_raw_cell = np.real(Lrc["coef_common"] * np.conj(ph_ref)) / kt
    lik = np.real(L["coef_common"] * np.conj(ph_ref)) / kt
    iso = np.where(have, x - ground_raw, 0)
    r = {"iso": stats(iso), "lik": stats(lik), "lik_cellR": stats(lik_cell), "lik_raw_ground_cellR": stats(lik_raw_cell),
         }
    rows.append(r); print(d, r, flush=True)
print("medians (bg sd, z):")
for k in rows[0]:
    print(f"  {k:<22} {np.median([r[k] for r in rows], 0)}")
