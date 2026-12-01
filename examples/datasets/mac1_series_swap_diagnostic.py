"""Fold-0 diagnostic: score free crystals with the common mean z and its posterior covariance taken from the plain or
the explicit training fit, in all four combinations (K = 0).

    python examples/datasets/mac1_series_swap_diagnostic.py
"""
import cctbx
from cctbx import maptbx, miller
import iotbx.pdb
import json, copy, numpy as np, time
from examples.datasets.mac1_ground_state import DMSO_DIR
from examples.datasets.mac1_series_likelihood import _data, _explicit
from phridge.contrib.intensity_ll.low_rank_series import SeriesOptions, fit_series, free_crystal_loglik
ids=json.loads((DMSO_DIR/"controls.json").read_text())["ids"]
M,g=_data(ids); nc=len(ids)
perm=np.random.default_rng(7).permutation(nc); held=np.array_split(perm,6)[0]
keep=np.setdiff1d(np.arange(nc),held)
half=np.random.default_rng(8).random(len(M["ec"]))<0.5
rho0=np.minimum(g["rho"],0.99)
t=time.time()
fp=fit_series(M["Zo"][:,keep],M["sZ"][:,keep],M["obs"][:,keep],M["cen"],M["shell"],M["ec"],g["sigma_g"],rho0[:,keep],0,options=SeriesOptions(n_outer=3,n_inner=3,free_scale=True))
print("plain fit",round(time.time()-t),flush=True)
ex,_,nu0,r0=_explicit(M,ids,keep)
fe=fit_series(M["Zo"][:,keep],M["sZ"][:,keep],M["obs"][:,keep],M["cen"],M["shell"],M["ec"],g["sigma_g"],r0,0,options=SeriesOptions(n_outer=3,n_inner=3),explicit=ex,nu0=nu0)
print("expl fit",round(time.time()-t),flush=True)
np.savez("/tmp/fold0_fits.npz",zp=fp.z,cp=fp.cov,ze=fe.z,ce=fe.cov)
sh=M["shell"]
print("sd(zp-ze) by shell",np.round([(fp.z-fe.z)[sh==s].std() for s in range(10)],4))
print("mean(zp-ze) by shell",np.round([(fp.z-fe.z)[sh==s].mean() for s in range(10)],4))
print("median cov_zz plain/expl",np.median(fp.cov[:,0,0]),np.median(fe.cov[:,0,0]))
def mk(base,z,cov):
    f=copy.copy(base); f.z=z; f.T=np.zeros((len(z),0)); f.cov=cov; return f
combos={"z plain, cov plain":mk(fp,fp.z,fp.cov),"z expl, cov expl":mk(fp,fe.z,fe.cov),"z expl, cov plain":mk(fp,fe.z,fp.cov),"z plain, cov expl":mk(fp,fp.z,fe.cov)}
for n in held:
    out=[]
    for lab,f in combos.items():
        v=np.mean([free_crystal_loglik(f,M["Zo"][:,n],M["sZ"][:,n],M["obs"][:,n],M["cen"],M["shell"],A,B,use_series=False)["eval_mean"] for A,B in ((half,~half),(~half,half))])
        out.append(f"{lab}: {v:.4f}")
    print(ids[n][-4:],"  ".join(out),flush=True)
