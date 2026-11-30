import cctbx
from cctbx import maptbx, miller, xray
import iotbx.pdb, mmtbx.model
import json, sys, numpy as np
sys.path.insert(0, "/home/claude/phridge")
import examples.datasets.mac1_ligand_fit as f
from examples.datasets.mac1_series import REF
from examples.datasets.mac1_series_analysis import build_basis, hkl_keys, _nuisance, _project_out
from cctbx.array_family import flex
from phridge.contrib.intensity_ll.maxent import distance_to_sites
ids = json.load(open("/home/claude/phridge/examples/datasets/data/mac1_dmso/controls.json"))["ids"]
B = build_basis(ids)
d = sys.argv[1] if len(sys.argv) > 1 else "UCSF-P1913"
cs, hkl, shell, ph_ref = B["cs"], B["hkl"], B["shell"], B["ph_ref"]
N = hkl.shape[0]
z = np.load(f.HIT_DIR / "coef" / f"{d}.npz")
pos = {k: i for i, k in enumerate(hkl_keys(z["hkl"]))}
idx = np.array([pos.get(k, -1) for k in B["keys"]]); have = idx >= 0; ii = np.where(have, idx, 0)
fm = z["f_model"][ii]; ph = fm / np.abs(fm); kt = float(z["k_total"])
x = np.where(have, np.real(z["stein_diff"][ii] * np.conj(ph)) / kt, 0)
a = z["sigma_a"][ii] * np.abs(fm) / kt
U = np.concatenate([_nuisance(hkl, a, cs), B["EXT"]], 1)[have]
xp = np.zeros(N); xp[have] = _project_out(x[have], U)
short = np.where(have, xp - B["ground"], 0)          # shortcut, r = 0 (ybar ~ 0)
L = f.likelihood_fit(d, B, 0, n_rounds=2)
lik = np.real(L["coef_common"] * np.conj(ph_ref)) / kt
print("D_shell", L["D_shell"])
print(f"{'shell d':>8} {'rms plain':>9} {'rms short':>9} {'rms lik':>8} {'rms ground':>10} {'corr(plain-lik, ground)':>24} {'slope':>6} {'rms(lik-short)':>14}")
d_sp = B["d"]
for s in range(0, 20, 2):
    q = (shell == s) & have
    r = lambda v: np.sqrt(np.mean(v[q] ** 2))
    dl = (x - lik)[q]; g = B["ground"][q]
    print(f"{np.median(d_sp[q]):8.2f} {r(x):9.2f} {r(short):9.2f} {r(lik):8.2f} {r(B['ground']):10.2f} {np.corrcoef(dl, g)[0,1]:24.3f} {np.sum(dl*g)/np.sum(g*g):6.2f} {r(lik-short):14.2f}")
# map-level background by resolution band
g_ = maptbx.crystal_gridding(cs.unit_cell(), d_min=2.5, resolution_factor=1/3, space_group_info=cs.space_group_info())
mset = miller.set(cs, flex.miller_index([tuple(int(v) for v in r_) for r_ in hkl]), anomalous_flag=False)
def to_map(c):
    m = mset.array(data=flex.complex_double(np.ascontiguousarray(c * ph_ref))).fft_map(crystal_gridding=g_)
    m.apply_volume_scaling(); return m.real_map_unpadded().as_numpy_array()
sites = np.asarray(iotbx.pdb.input(file_name=str(REF)).construct_hierarchy().atoms().extract_xyz())
dm = distance_to_sites(sites, cs, g_.n_real())
bg = (dm > 3.0) & (dm < 8.0)
for lo, hi in ((6.0, 99), (3.5, 6.0), (2.5, 3.5)):
    sel = (d_sp >= lo) & (d_sp < hi)
    out = [np.std(to_map(np.where(sel, v, 0))[bg]) for v in (x, short, lik)]
    print(f"bg sd from d {lo}-{hi}: plain {out[0]:.4f} short {out[1]:.4f} lik {out[2]:.4f}")
