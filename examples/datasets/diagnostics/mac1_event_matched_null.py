import cctbx
from cctbx import maptbx, miller, xray
import iotbx.pdb, mmtbx.model
import json, sys, numpy as np
sys.path.insert(0, "/home/claude/phridge")
import examples.datasets.mac1_ligand_fit as f
from examples.datasets.mac1_dmso import DEFAULT_DIR as DMSO
from examples.datasets.mac1_series import REF
from examples.datasets.mac1_series_analysis import build_basis, hkl_keys, _load
from examples.datasets.maxent_screen import _interp
from cctbx.array_family import flex
from phridge.contrib.intensity_ll.maxent import distance_to_sites
ids = json.load(open(f"{DMSO}/controls.json"))["ids"]
B = build_basis(ids)
cs, hkl, shell, ph_ref = B["cs"], B["hkl"], B["shell"], B["ph_ref"]; N = hkl.shape[0]
data, order, _ = _load(ids)
xs = {i: np.real(z["stein_diff"][o] * np.conj(z["f_model"][o] / np.abs(z["f_model"][o]))) / float(z["k_total"]) for i, z, o in zip(ids, data, order)}
ground_raw = np.mean(list(xs.values()), 0)
# matched null: controls through the augmented model, each with a basis built without it
rng = np.random.default_rng(1)
null_ids = sorted(rng.choice(ids, 10, replace=False).tolist())
res_ctrl, iso_ctrl = [], []
for c in null_ids:
    Bc = build_basis([i for i in ids if i != c])
    L = f.likelihood_fit(c, Bc, 0, n_rounds=2, fixed_d=0.5, mtz_dir=DMSO)
    kt = float(np.load(f"{DMSO.parent}/mac1_series/{c}.npz")["k_total"])
    posc = {k: i for i, k in enumerate(Bc["keys"])}
    sel = np.array([posc.get(k, -1) for k in B["keys"]])
    cc_ = np.where(sel >= 0, L["coef_common"][np.maximum(sel, 0)], 0)
    res_ctrl.append(np.real(cc_ * np.conj(ph_ref)) / kt)
    iso_ctrl.append(xs[c] - np.mean([xs[i] for i in ids if i != c], 0))
    print("control", c, "sigma_A", L["sigma_a_rounds"][-1], flush=True)
res_ctrl, iso_ctrl = np.array(res_ctrl), np.array(iso_ctrl)
mu = res_ctrl.mean(0)
print("per shell: rms of mean control residual (likelihood) vs its noise expectation; same for subtraction")
for s in range(0, 20, 4):
    q = shell == s
    print(f"  d {np.median(B['d'][q]):.2f}: lik mean {np.sqrt(np.mean(mu[q]**2)):7.2f}  noise/sqrt(n) {np.sqrt(np.mean(res_ctrl[:, q].var(0)) / len(null_ids)):7.2f}  "
          f"| subtraction mean {np.sqrt(np.mean(iso_ctrl.mean(0)[q]**2)):6.2f} noise/sqrt(n) {np.sqrt(np.mean(iso_ctrl[:, q].var(0)) / len(null_ids)):6.2f}")
g_ = maptbx.crystal_gridding(cs.unit_cell(), d_min=2.5, resolution_factor=1/3, space_group_info=cs.space_group_info())
mset = miller.set(cs, flex.miller_index([tuple(int(v) for v in r_) for r_ in hkl]), anomalous_flag=False)
def to_map(c):
    m = mset.array(data=flex.complex_double(np.ascontiguousarray(c * ph_ref))).fft_map(crystal_gridding=g_)
    m.apply_volume_scaling(); return m.real_map_unpadded().as_numpy_array()
h = iotbx.pdb.input(file_name=str(REF)).construct_hierarchy()
dm = distance_to_sites(np.asarray(h.atoms().extract_xyz()), cs, g_.n_real())
dp = distance_to_sites(np.asarray(h.select(h.atom_selection_cache().selection("protein")).atoms().extract_xyz()), cs, g_.n_real())
rows = []
for d in [r["id"] for r in json.load(open(f.HIT_DIR / "ligand_fit_likelihood.json"))["hits"]]:
    z = np.load(f.HIT_DIR / "coef" / f"{d}.npz")
    pos = {k: i for i, k in enumerate(hkl_keys(z["hkl"]))}
    idx = np.array([pos.get(k, -1) for k in B["keys"]]); have = idx >= 0; ii = np.where(have, idx, 0)
    fm = z["f_model"][ii]; ph = fm / np.abs(fm); kt = float(z["k_total"])
    x = np.where(have, np.real(z["stein_diff"][ii] * np.conj(ph)) / kt, 0)
    lig_xrs, lig_xyz, _ = f._ligand_xrs(d, cs)
    dl = distance_to_sites(lig_xyz, cs, g_.n_real()); bg = (dp < 8) & (dm > 3) & (dl > 3)
    def stats(c):
        m = to_map(c); b = m[bg]; v = _interp(m, cs, lig_xyz)
        return [round(float(b.std()), 4), round((float(v.mean()) - float(np.median(b))) / float(b.std()), 2), round(float(np.mean(v > np.quantile(b, .99))), 2)]
    L = f.likelihood_fit(d, B, 0, n_rounds=2, fixed_d=0.5)
    lik = np.real(L["coef_common"] * np.conj(ph_ref)) / kt
    r = {"iso": stats(np.where(have, x - ground_raw, 0)), "lik": stats(lik), "lik_minus_null": stats(np.where(have, lik - mu, 0))}
    rows.append(r); print(d, r, flush=True)
print("medians (bg sd, z, detect@1%):")
for k in rows[0]:
    print(f"  {k:<16} {np.median([r[k] for r in rows], 0)}")
