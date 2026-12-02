"""Per-residue importance from a motion point of view, set against sequence conservation.

Motion readouts per residue (backbone mean shift per term, u_rk, from mac1_motion_map; noise from the fold
jackknife replicates), each debiased by its noise and averaged over chains A and B:
  mobility  sqrt(sum_k |u_rk|^2)                         how far the residue moves between crystals
  strain    sqrt(mean_s sum_k (d_rs . (u_rk - u_sk))^2)   how much its CA-CA distances to residues s within
                                                          10 A change, i.e. how much deformation it takes up
  rigidity  mobility / (mobility + strain)               moves, but as part of a unit (rigidly carried)
Conservation: from a pairwise local alignment (BLOSUM62) of SARS-CoV-2 Mac1 to nine other coronavirus
replicase polyproteins (UniProt), identity fraction and mean BLOSUM62 score per position (gap = -4).
Statistics: Spearman correlation, and partial Spearman with burial rank and secondary-structure class
removed; p-values by 20,000 permutations within secondary-structure class.

    python -m examples.datasets.mac1_motion_conservation <cons.json>
"""

from __future__ import annotations

import cctbx  # noqa: F401
import iotbx.pdb  # noqa: F401

import json
import sys

import numpy as np
from scipy.stats import rankdata, spearmanr

from examples.datasets.mac1_ground_state import OUT

MOUT = OUT / "series" / "mode_motion"
HEL = [(22, 31), (48, 58), (59, 72), (105, 120), (135, 147), (157, 169)]
STR = [(9, 12), (15, 21), (33, 38), (79, 84), (90, 96), (121, 125), (150, 156)]
COV = ["R1AB_SARS", "R1AB_MERS1", "R1AB_CVH22", "R1AB_CVHNL", "R1AB_CVHOC", "Q0ZJN1_CVHK1", "R1AB_IBVB",
       "R1AB_CVMA5", "R1AB_CVPPU"]


def ss(n):
    return 0 if any(a <= n <= b for a, b in STR) else 1 if any(a <= n <= b for a, b in HEL) else 2


def per_chain(R):
    out = {}
    for ch in "AB":
        rr = [r for r in R if r["chain"] == ch]
        n = np.array([r["resseq"] for r in rr])
        U = np.array([r["u"] for r in rr])                    # (R, K, 3)
        UN = np.array([r["u_noise"] for r in rr])             # (R, K, B, 3)
        X = np.array([r["ca"] for r in rr])
        mob2 = np.sum(U**2, (1, 2)); mobn2 = np.sum(UN**2, (1, 2, 3))
        D = X[:, None] - X[None]
        dist = np.linalg.norm(D, axis=2)
        E = D / np.maximum(dist, 1e-9)[..., None]
        near = (dist < 10.0) & (dist > 0.1)
        dU = U[:, None] - U[None]                             # (R, R, K, 3)
        dd = np.einsum("rsd,rskd->rsk", E, dU)
        dUn = UN[:, None] - UN[None]                          # (R, R, K, B, 3)
        ddn = np.einsum("rsd,rskbd->rskb", E, dUn)
        st2 = np.array([np.mean(np.sum(dd[i, near[i]] ** 2, -1)) for i in range(len(n))])
        stn2 = np.array([np.mean(np.sum(ddn[i, near[i]] ** 2, (-1, -2))) for i in range(len(n))])
        mob = np.sqrt(np.maximum(mob2 - mobn2, 0)); strain = np.sqrt(np.maximum(st2 - stn2, 0))
        out[ch] = {int(k): (m, s, b, r["burial"]) for k, m, s, b, r in
                   zip(n, mob, strain, [r["b"] for r in rr], rr)}
    return out


def main(cons_path):
    R = json.loads((MOUT / "motion_map.json").read_text())
    C = json.loads(open(cons_path).read())
    from Bio.Align import substitution_matrices
    B62 = substitution_matrices.load("BLOSUM62")
    q, nums = C["query"], C["nums"]
    cons_id, cons_bl = {}, {}
    for i, (n, aa) in enumerate(zip(nums, q)):
        col = [C["cols"][x].get(str(i), "-") for x in COV]
        cons_id[n] = np.mean([c == aa for c in col])
        cons_bl[n] = np.mean([B62[aa][c] if c != "-" else -4 for c in col])
    pc = per_chain(R)
    rows = []
    for n in nums:
        if n not in pc["A"] or n not in pc["B"]:
            continue
        mA, sA, bA, zA = pc["A"][n]; mB, sB, bB, zB = pc["B"][n]
        mob, strain = (mA + mB) / 2, (sA + sB) / 2
        rows.append({"resseq": n, "aa": q[nums.index(n)], "ss": ss(n), "mobility": mob, "strain": strain,
                     "rigidity": mob / (mob + strain + 1e-12), "burial": (zA + zB) / 2, "b": (bA + bB) / 2,
                     "mob_A": mA, "mob_B": mB, "strain_A": sA, "strain_B": sB,
                     "cons_identity": cons_id[n], "cons_blosum": cons_bl[n]})
    n_ = len(rows)
    ssc = np.array([r["ss"] for r in rows]); bur = rankdata([r["burial"] for r in rows])

    def resid(v):
        Xd = np.column_stack([np.ones(n_), bur, ssc == 0, ssc == 1]).astype(float)
        rv = rankdata(v)
        return rv - Xd @ np.linalg.lstsq(Xd, rv, rcond=None)[0]

    rng = np.random.default_rng(5)
    out = {"n_residues": n_, "tests": {}}
    for cname in ("cons_identity", "cons_blosum"):
        c = np.array([r[cname] for r in rows])
        for m in ("mobility", "strain", "rigidity"):
            v = np.array([r[m] for r in rows])
            rho = spearmanr(c, v)[0]
            pr = float(np.corrcoef(resid(c), resid(v))[0, 1])
            null = []
            for _ in range(20000):
                vp = v.copy()
                for k in range(3):
                    idx = np.where(ssc == k)[0]
                    vp[idx] = v[rng.permutation(idx)]
                null.append(np.corrcoef(resid(c), resid(vp))[0, 1])
            p = float((1 + np.sum(np.abs(null) >= abs(pr))) / (1 + len(null)))
            out["tests"][f"{cname} vs {m}"] = {"spearman": round(float(rho), 3), "partial": round(pr, 3), "p_perm": p}
            print(f"{cname:13s} vs {m:9s}: Spearman {rho:+.2f}  partial (burial, SS removed) {pr:+.2f}  p {p:.4f}")
    rA = spearmanr([r["mob_A"] for r in rows], [r["mob_B"] for r in rows])[0]
    sAB = spearmanr([r["strain_A"] for r in rows], [r["strain_B"] for r in rows])[0]
    out["chain_agreement"] = {"mobility": round(float(rA), 3), "strain": round(float(sAB), 3)}
    print(f"chain A vs B agreement: mobility {rA:.2f}, strain {sAB:.2f}")
    # quadrants: conserved (identity >= 7/9) vs variable (<= 3/9), by mobility/strain tertiles
    ci = np.array([r["cons_identity"] for r in rows])
    for m in ("mobility", "strain", "rigidity"):
        v = np.array([r[m] for r in rows])
        print(f"  median {m}: conserved (>=7/9, n={np.sum(ci >= 7/9)}) {np.median(v[ci >= 7/9]):.4f}  "
              f"variable (<=3/9, n={np.sum(ci <= 3/9)}) {np.median(v[ci <= 3/9]):.4f}")
    top = sorted(rows, key=lambda r: -r["strain"])[:15]
    print("highest strain:", [f"{r['aa']}{r['resseq']}({r['cons_identity'] * 9:.0f}/9)" for r in top])
    low = sorted([r for r in rows if r["mobility"] > np.median([x['mobility'] for x in rows])], key=lambda r: -r["rigidity"])[:15]
    print("mobile but rigidly carried:", [f"{r['aa']}{r['resseq']}({r['cons_identity'] * 9:.0f}/9)" for r in low])
    out["residues"] = [{k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
                       for r in rows]
    (MOUT / "motion_conservation.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
