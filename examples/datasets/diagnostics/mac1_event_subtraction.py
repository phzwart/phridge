import cctbx
from cctbx import maptbx, miller, xray
import iotbx.pdb, mmtbx.model
import json, sys, numpy as np
sys.path.insert(0, "/home/claude/phridge")
import examples.datasets.mac1_ligand_fit as f
from examples.datasets.mac1_series import REF
from examples.datasets.mac1_series_analysis import build_basis, hkl_keys, _load, _nuisance, _project_out
from examples.datasets.maxent_screen import _interp
from cctbx.array_family import flex
from phridge.contrib.intensity_ll.maxent import distance_to_sites
ids = json.load(open("/home/claude/phridge/examples/datasets/data/mac1_dmso/controls.json"))["ids"]
B = build_basis(ids)
cs, hkl, shell, ph_ref = B["cs"], B["hkl"], B["shell"], B["ph_ref"]; N = hkl.shape[0]
data, order, common = _load(ids)
# unprojected control mean of in-phase Stein coefficients and of observed amplitudes
Xc = np.array([np.real(z["stein_diff"][o] * np.conj(z["f_model"][o] / np.abs(z["f_model"][o]))) / float(z["k_total"]) for z, o in zip(data, order)])
ground_raw = Xc.mean(0)
g_ = maptbx.crystal_gridding(cs.unit_cell(), d_min=2.5, resolution_factor=1/3, space_group_info=cs.space_group_info())
mset = miller.set(cs, flex.miller_index([tuple(int(v) for v in r_) for r_ in hkl]), anomalous_flag=False)
def to_map(c):
    m = mset.array(data=flex.complex_double(np.ascontiguousarray(c * ph_ref))).fft_map(crystal_gridding=g_)
    m.apply_volume_scaling(); return m.real_map_unpadded().as_numpy_array()
h = iotbx.pdb.input(file_name=str(REF)).construct_hierarchy()
dm = distance_to_sites(np.asarray(h.atoms().extract_xyz()), cs, g_.n_real())
dp = distance_to_sites(np.asarray(h.select(h.atom_selection_cache().selection("protein")).atoms().extract_xyz()), cs, g_.n_real())
hits = [r["id"] for r in json.load(open(f.HIT_DIR / "ligand_fit_likelihood.json"))["hits"]]
res = []
for d in hits:
    z = np.load(f.HIT_DIR / "coef" / f"{d}.npz")
    pos = {k: i for i, k in enumerate(hkl_keys(z["hkl"]))}
    idx = np.array([pos.get(k, -1) for k in B["keys"]]); have = idx >= 0; ii = np.where(have, idx, 0)
    fm = z["f_model"][ii]; ph = fm / np.abs(fm); kt = float(z["k_total"])
    x = np.where(have, np.real(z["stein_diff"][ii] * np.conj(ph)) / kt, 0)
    lig_xrs, lig_xyz, _ = f._ligand_xrs(d, cs)
    dl = distance_to_sites(lig_xyz, cs, g_.n_real()); bg = (dp < 8) & (dm > 3) & (dl > 3)
    def stats(c):
        m = to_map(c); b = m[bg]; v = _interp(m, cs, lig_xyz)
        return [round(float(b.std()), 4), round((float(v.mean()) - float(np.median(b))) / float(b.std()), 2)]
    r = {"plain": stats(x), "iso_noproj": stats(np.where(have, x - ground_raw, 0))}
    res.append(r); print(d, r, flush=True)
print("median plain", np.median([r["plain"] for r in res], 0), " iso (no projection anywhere)", np.median([r["iso_noproj"] for r in res], 0))

# linearity check on one hit: likelihood (D = 0.5) against the plain subtraction
d = "UCSF-P1913"
z = np.load(f.HIT_DIR / "coef" / f"{d}.npz")
pos = {k: i for i, k in enumerate(hkl_keys(z["hkl"]))}
idx = np.array([pos.get(k, -1) for k in B["keys"]]); have = idx >= 0; ii = np.where(have, idx, 0)
fm = z["f_model"][ii]; ph = fm / np.abs(fm); kt = float(z["k_total"])
x = np.where(have, np.real(z["stein_diff"][ii] * np.conj(ph)) / kt, 0)
iso = np.where(have, x - ground_raw, 0)
L = f.likelihood_fit(d, B, 0, n_rounds=2, fixed_d=0.5)
lik = np.real(L["coef_common"] * np.conj(ph_ref)) / kt
amp = np.abs(fm) / kt
print("sigma_A atoms-only", L["sigma_a_atoms"], "-> with ground", L["sigma_a_rounds"])
print(f"{'d':>6} {'rms iso':>8} {'rms lik':>8} {'rms diff':>8} {'R2 |F|':>7} {'R2 ground':>9} {'R2 x':>6} {'R2 all3':>7} {'slope lik~iso':>13}")
for s in range(0, 20, 2):
    q = (shell == s) & have
    dd = (lik - iso)[q]
    def r2(*cols):
        M = np.stack(cols, 1); c, *_ = np.linalg.lstsq(M, dd, rcond=None); return 1 - np.sum((dd - M @ c) ** 2) / np.sum(dd ** 2)
    print(f"{np.median(B['d'][q]):6.2f} {np.sqrt(np.mean(iso[q]**2)):8.2f} {np.sqrt(np.mean(lik[q]**2)):8.2f} {np.sqrt(np.mean(dd**2)):8.2f} "
          f"{r2(amp[q]):7.3f} {r2(ground_raw[q]):9.3f} {r2(x[q]):6.3f} {r2(amp[q], ground_raw[q], x[q]):7.3f} {np.sum(lik[q]*iso[q])/np.sum(iso[q]**2):13.2f}")
