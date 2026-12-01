"""Series expansion of the per-crystal gradient (score) maps at the joint low-rank fit.

At the fitted common mean and K-term series, the whitened score of crystal n at reflection h is

    s_nh = l'_nh(x_hat_nh) / sqrt(w_bar_{n,s}),   w_bar the crystal-shell median curvature (Stein metric),

and S = (s_nh) (reflections x crystals, complete reflections only) is expanded by SVD,
S = sum_j sigma_j u_j v_j^T. The leading pair is the first-order best next series term (the
gradient of the joint log likelihood in the direction of a new rank-one term is t^T G a); v_j
are its crystal coefficients. Nulls: the Marchenko-Pastur edge, a permutation null (each crystal's scores shuffled across
reflections within shells) and a sign-flip null (random signs, magnitudes kept). The sign-flip null
keeps reflection-wise variance heterogeneity shared by all crystals, which the permutation null
destroys; it is the reference for counting terms.

Real-space maps of term j use the Stein residuals r_nh = l'_nh / w_bar_{n,s} projected on v_j.
Outputs in data/mac1_ground_state/series/gradient_K{K}_free.

    python -m examples.datasets.mac1_series_gradient --K 3
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import maptbx, miller  # noqa: F401
import iotbx.pdb  # noqa: F401

import argparse
import json
import sys

import numpy as np

from examples.datasets.mac1_ground_state import DMSO_DIR, OUT, REF
from examples.datasets.mac1_series_likelihood import _data

SOUT = OUT / "series"


def main(argv: list[str] | None = None) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cctbx import crystal
    from cctbx.array_family import flex
    from iotbx import ccp4_map

    from phridge.contrib.intensity_ll import low_rank_series as L

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--n-perm", type=int, default=20)
    p.add_argument("--n-maps", type=int, default=4)
    a = p.parse_args(argv)
    tag = f"K{a.K}_free"
    V = SOUT / f"gradient_{tag}"
    V.mkdir(parents=True, exist_ok=True)
    ids = json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    labs = [x.replace("UCSF-", "") for x in ids]
    M, g = _data(ids)
    f = np.load(SOUT / f"series_{tag}.npz")
    shell = M["shell"]
    n_sh = int(shell.max()) + 1
    cells = L.Cells.build(M["Zo"], M["sZ"], M["obs"], M["cen"], shell)
    x = L._x(f["z"], f["T"], f["A"], cells)
    sc = (f["D"][cells.shell, cells.n], f["beta"][cells.shell, cells.n])
    _, g1, h2 = L.cell_loglik(x, sc, cells, derivs=2)
    # curvature floor at 5 % of the crystal-shell median: a handful of cells where l is not concave in x
    # (0.02 %) would otherwise carry whitened scores of order 1e4 and dominate the expansion
    key = cells.shell * cells.n_cryst + cells.n
    med = np.array([np.median(-h2[key == k_]) if np.any(key == k_) else 1.0 for k_ in range(n_sh * cells.n_cryst)])
    w = np.maximum(-h2, 0.05 * med[key])
    nr, nc = M["obs"].shape
    G = np.full((nr, nc), np.nan)
    W = np.full((nr, nc), np.nan)
    G[cells.h, cells.n] = g1
    W[cells.h, cells.n] = w
    full = M["obs"].all(1)
    # whiten by the crystal-shell median curvature (the Stein metric): per-cell observed curvature is
    # asymmetric about the prediction, so whitening by it breaks the balance sum_n g_nh = prior pull and
    # manufactures an all-positive common mode
    wmed = np.array([[np.nanmedian(W[(shell == s_), n_]) for n_ in range(nc)] for s_ in range(n_sh)])
    S = (G / np.sqrt(wmed[shell]))[full]
    shf = shell[full]
    m = S.shape[0]

    # orthogonality check: Fisher-weighted scores along (1, a_n) vs the prior pull
    C = np.concatenate([np.ones((nc, 1)), f["A"]], 1)
    proj = (G[full] @ C)                                 # sum_n g_nh c_n
    th0 = np.zeros((nr, 1 + a.K))
    th0[:, 0] = f["z0"]
    th = np.concatenate([f["z"][:, None], f["T"]], 1)
    lamv = np.concatenate([np.full((nr, 1), np.nan), np.repeat(f["lam"][shell][:, None], a.K, 1)], 1)
    vz = np.where(M["cen"], 1, 0.5) * (1 - g["sigma_g"][shell] ** 2)
    lamv[:, 0] = vz
    pull = ((th - th0) / lamv)[full]
    ortho = {"rms_score_projection": np.round(np.sqrt(np.mean(proj**2, 0)), 3).tolist(),
             "rms_prior_pull": np.round(np.sqrt(np.mean(pull**2, 0)), 3).tolist(),
             "rms_residual_after_pull": np.round(np.sqrt(np.mean((proj - pull) ** 2, 0)), 3).tolist(),
             "rms_score_column_projection_if_random": round(float(np.sqrt(np.mean(np.sum(G[full] ** 2, 1)))), 3)}

    # per-crystal misfit: mean squared whitened score (about 1 if the model is right)
    col_ms = np.mean(S**2, 0)

    U, sv, Vt = np.linalg.svd(S, full_matrices=False)
    mp_edge = (np.sqrt(m) + np.sqrt(nc)) * np.sqrt(np.mean(S**2))
    rng = np.random.default_rng(3)
    null = []
    for _ in range(a.n_perm):
        P = S.copy()
        for j in range(nc):
            for s in range(n_sh):
                idx = np.nonzero(shf == s)[0]
                P[idx, j] = P[rng.permutation(idx), j]
        null.append(np.linalg.svd(P, compute_uv=False))
    null = np.array(null)
    # sign-flip null: keeps |s_nh| (row and column variance structure), removes any shared direction
    flip = np.array([np.linalg.svd(S * rng.choice([-1.0, 1.0], size=S.shape), compute_uv=False)
                     for _ in range(a.n_perm)])
    perm_q95 = np.quantile(null, 0.95, axis=0)
    null = flip
    null_q95 = np.quantile(null, 0.95, axis=0)
    ipr = 1 / np.sum(Vt**4, 1)                          # effective number of crystals per term
    n_sig = int(np.sum(sv > null_q95))

    # Stein residual maps projected on v_j
    wbar = np.array([[np.nanmean(W[(shell == s), n]) for n in range(nc)] for s in range(n_sh)])
    R = G / wbar[shell]                                 # (nr, nc), nan where unobserved
    Rf = R[full]
    cs = crystal.symmetry(unit_cell=tuple(f["cell"]), space_group_symbol="P 43")
    hkl = M["hkl"][full]
    ms = miller.set(cs, flex.miller_index([tuple(int(v) for v in hh) for hh in hkl]), anomalous_flag=False)
    gridding = maptbx.crystal_gridding(cs.unit_cell(), d_min=float(M["dref"].min()), resolution_factor=1 / 3,
                                       space_group_info=cs.space_group_info())
    scale = np.sqrt(M["eps"] * M["Sig"])[full]
    phase = M["phase"][full]

    def fft(c):
        mm = ms.array(data=flex.complex_double(np.ascontiguousarray(c))).fft_map(crystal_gridding=gridding)
        mm.apply_volume_scaling()
        return mm.real_map_unpadded()

    pdb = iotbx.pdb.input(file_name=str(REF))
    hier = pdb.construct_hierarchy()
    hier.remove_alt_confs(always_keep_one_conformer=True)
    hier = hier.select(hier.atom_selection_cache().selection("not water and not element H"))
    frac = cs.unit_cell().fractionalize(hier.atoms().extract_xyz())
    res_keys, res_of_atom = [], []
    for ch in hier.only_model().chains():
        for rg in ch.residue_groups():
            res_keys.append((ch.id, rg.resseq_as_int()))
            for _ in rg.atoms():
                res_of_atom.append(len(res_keys) - 1)
    res_of_atom = np.array(res_of_atom)

    terms, per_res = [], {}
    for j in range(a.n_maps):
        v = Vt[j]
        coef = (Rf @ v) * scale * phase
        mp_ = fft(coef)
        ccp4_map.write_ccp4_map(file_name=str(V / f"gradient_term{j + 1}.ccp4"), unit_cell=cs.unit_cell(),
                                space_group=cs.space_group(), map_data=mp_,
                                labels=flex.std_string([f"Mac1 gradient series term {j + 1}"]))
        arr = mp_.as_numpy_array()
        vals = np.array([mp_.eight_point_interpolation(fr) for fr in frac]) / arr.std()
        pr = np.array([np.sqrt(np.mean(vals[res_of_atom == r] ** 2)) for r in range(len(res_keys))])
        per_res[j] = pr
        top = np.argsort(pr)[::-1][:8]
        order = np.argsort(np.abs(v))[::-1][:5]
        terms.append({"term": j + 1, "sigma": round(float(sv[j]), 1), "null_q95": round(float(null_q95[j]), 1),
                      "above_null": bool(sv[j] > null_q95[j]), "effective_crystals": round(float(ipr[j]), 1),
                      "largest_coefficients": [f"{labs[i]}:{v[i]:+.2f}" for i in order],
                      "rms_at_atoms_sigma": round(float(np.sqrt(np.mean(vals**2))), 3),
                      "top_residues": [f"{res_keys[i][0]}{res_keys[i][1]}:{pr[i]:.2f}" for i in top]})

    # figures
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax = axes[0]
    jj = np.arange(1, 16)
    ax.plot(jj, sv[:15], "o-", color="k", label="whitened score matrix")
    ax.fill_between(jj, np.quantile(null, 0.05, 0)[:15], null_q95[:15], color="0.8", label="sign-flip null 5–95%")
    ax.plot(jj, perm_q95[:15], ":", color="0.4", label="permutation null 95%")
    ax.axhline(mp_edge, color="tab:red", ls="--", lw=1, label="Marchenko–Pastur edge")
    ax.set_xlabel("term j")
    ax.set_ylabel("singular value")
    ax.set_title(f"Gradient series at the K = {a.K} fit ({m} complete reflections × {nc} crystals)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    for j in range(min(4, a.n_maps)):
        ax.plot(np.arange(nc), Vt[j], "o-", ms=4, lw=1, label=f"v_{j + 1} (eff. crystals {ipr[j]:.0f})")
    ax.axhline(0, color="0.7", lw=0.6)
    ax.set_xticks(np.arange(nc))
    ax.set_xticklabels(labs, rotation=90, fontsize=6)
    ax.set_title("Crystal coefficients of the leading gradient terms", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[2]
    ax.bar(np.arange(nc), col_ms, color="0.5")
    ax.set_xticks(np.arange(nc))
    ax.set_xticklabels(labs, rotation=90, fontsize=6)
    ax.set_ylabel("mean whitened score²")
    ax.set_title("Per-crystal mean squared score (Stein metric: shell-median curvature)", fontsize=10)
    fig.tight_layout()
    fig.savefig(V / "gradient_spectrum.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(a.n_maps, 1, figsize=(14, 2.1 * a.n_maps), sharex=True)
    xpos = np.arange(len(res_keys))
    breaks = [i for i in range(1, len(res_keys)) if res_keys[i][0] != res_keys[i - 1][0]]
    for j, ax in enumerate(np.atleast_1d(axes)):
        ax.bar(xpos, per_res[j], width=0.9, color="0.55" if sv[j] <= null_q95[j] else "tab:purple")
        for bk in breaks:
            ax.axvline(bk - 0.5, color="k", lw=0.8, ls="--")
        ax.set_ylabel(f"grad {j + 1} (σ)", fontsize=9)
    ticks = xpos[::20]
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels([f"{res_keys[i][0]}{res_keys[i][1]}" for i in ticks])
    axes[-1].set_xlabel("residue (chain A | chain B); purple = above the sign-flip null")
    fig.suptitle("Gradient series terms at model atoms, per residue (rms, σ)")
    fig.tight_layout()
    fig.savefig(V / "gradient_per_residue.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    out = {"tag": tag, "n_reflections_complete": int(m), "n_crystals": int(nc),
           "singular_values": np.round(sv[:12], 1).tolist(), "null_q95": np.round(null_q95[:12], 1).tolist(),
           "marchenko_pastur_edge": round(float(mp_edge), 1), "n_above_signflip_null": n_sig,
           "permutation_null_q95": np.round(perm_q95[:12], 1).tolist(),
           "n_above_permutation_null": int(np.sum(sv > perm_q95)),
           "mean_whitened_score_sq": round(float(np.mean(S**2)), 3),
           "per_crystal_mean_score_sq": {labs[i]: round(float(col_ms[i]), 3) for i in range(nc)},
           "orthogonality": ortho, "terms": terms}
    (V / "gradient.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_crystal_mean_score_sq"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
