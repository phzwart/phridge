"""Real-space views of the Mac1 ground-state random components and an embedding of the 34 crystals' coefficients.

Reads ``components.npz`` (factor scores per reflection, loadings per crystal) and ``ground_state.npz``.
Each component k becomes map coefficients

    c_k(h) = f_k(h) * a_k(shell) * sqrt(eps Sigma)(h) * exp(i phi_model(h)),

where f_k are the factor scores (whitened units), a_k(shell) the crystal-average of loading x
per-crystal residual SD in that shell (back to normalised units), and sqrt(eps Sigma) restores F units.
The map of crystal n's residual is approximately sum_k L_nk * map_k, so the loadings are the
expansion coefficients of the 34 crystal maps.

Outputs in ``data/mac1_ground_state/views``: comp{k}.ccp4, common_mode_sections.png, common_mode_3d.png,
per_residue.png, loadings_embedding.png, views.json.

    python -m examples.datasets.mac1_component_views
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import maptbx, miller  # noqa: F401
import iotbx.pdb  # noqa: F401

import json
import sys

import numpy as np

from examples.datasets.mac1_ground_state import DMSO_DIR, OUT, REF, build_matrix

VIEWS = OUT / "views"


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cctbx import crystal
    from cctbx.array_family import flex
    from iotbx import ccp4_map
    from skimage.measure import marching_cubes

    from phridge.contrib.intensity_ll.ground_state import crystal_residuals

    VIEWS.mkdir(parents=True, exist_ok=True)
    ids = json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    comp = np.load(OUT / "components.npz")
    g = np.load(OUT / "ground_state.npz")
    summ = json.loads((OUT / "summary.json").read_text())["stage1"]
    M = build_matrix(ids, 10, 0.8)
    rho = g["rho"][g["shell"]]
    X = crystal_residuals(M["Zo"], M["sZ"], M["obs"], g["z_inphase"], rho, M["cen"])
    full = np.all(np.isfinite(X), 1)
    assert np.array_equal(g["hkl"][full], comp["hkl"])
    X, shell = X[full], g["shell"][full]
    n_sh = int(shell.max()) + 1
    sd = np.array([X[shell == s].std(0) for s in range(n_sh)])          # (shell, crystal)
    L, F = comp["loadings"], comp["scores"]
    K = L.shape[1]
    scale = np.sqrt(M["eps"] * M["Sig"])[full]
    phase = M["phase"][full]

    cs = crystal.symmetry(unit_cell=tuple(g["cell"]), space_group_symbol="P 43")
    ms = miller.set(cs, flex.miller_index([tuple(int(x) for x in h) for h in comp["hkl"]]), anomalous_flag=False)
    gridding = maptbx.crystal_gridding(cs.unit_cell(), d_min=float(g["d"][full].min()), resolution_factor=1 / 3,
                                       space_group_info=cs.space_group_info())

    def fft(coef):
        m = ms.array(data=flex.complex_double(np.ascontiguousarray(coef))).fft_map(crystal_gridding=gridding)
        m.apply_volume_scaling()
        return m.real_map_unpadded()

    coefs, maps = [], []
    for k in range(K):
        a_k = (L[:, k][None, :] * sd).mean(1)                      # per shell, normalised units
        c = F[:, k] * a_k[shell] * scale * phase
        coefs.append(c)
        maps.append(fft(c))
    for k in range(4):
        ccp4_map.write_ccp4_map(file_name=str(VIEWS / f"comp{k + 1}.ccp4"), unit_cell=cs.unit_cell(),
                                space_group=cs.space_group(), map_data=maps[k],
                                labels=flex.std_string([f"Mac1 ground-state component {k + 1}"]))
    gsd = g["gs_diff"][full]
    model = g["model"][full]
    gs_map = fft(gsd)
    fc_map = fft(model)

    # reciprocal and real-space agreement of the common mode with the ground-state difference and the model
    def cc(a, b):
        return float(np.corrcoef(np.real(a * np.conj(phase)), np.real(b * np.conj(phase)))[0, 1])

    def cc_map(a, b):
        return float(np.corrcoef(a.as_numpy_array().ravel(), b.as_numpy_array().ravel())[0, 1])

    # model atoms: per-residue rms of each component map at atom sites
    pdb = iotbx.pdb.input(file_name=str(REF))
    h = pdb.construct_hierarchy()
    h.remove_alt_confs(always_keep_one_conformer=True)
    sel = h.atom_selection_cache().selection("not water and not element H")
    h = h.select(sel)
    xyz = h.atoms().extract_xyz()
    frac = cs.unit_cell().fractionalize(xyz)
    res_keys, res_of_atom, ca = [], [], []
    for ch in h.only_model().chains():
        for rg in ch.residue_groups():
            key = (ch.id, rg.resseq_as_int())
            res_keys.append(key)
            for at in rg.atoms():
                res_of_atom.append(len(res_keys) - 1)
                if at.name.strip() == "CA":
                    ca.append(at.xyz)
    res_of_atom = np.array(res_of_atom)
    out = {"n_reflections": int(len(F)), "components": []}
    sig = []
    for k in range(4):
        m = maps[k]
        s_ = float(np.std(m.as_numpy_array()))
        sig.append(s_)
        vals = np.array([m.eight_point_interpolation(f) for f in frac]) / s_
        per_res = np.array([np.sqrt(np.mean(vals[res_of_atom == r] ** 2)) for r in range(len(res_keys))])
        mean_res = np.array([np.mean(vals[res_of_atom == r]) for r in range(len(res_keys))])
        top = np.argsort(per_res)[::-1][:8]
        out["components"].append({
            "component": k + 1,
            "cc_coef_with_gs_diff": round(cc(coefs[k], gsd), 3),
            "cc_coef_with_model": round(cc(coefs[k], model), 3),
            "cc_map_with_gs_diff": round(cc_map(m, gs_map), 3),
            "cc_map_with_model": round(cc_map(m, fc_map), 3),
            "mean_at_atoms_sigma": round(float(vals.mean()), 3),
            "rms_at_atoms_sigma": round(float(np.sqrt(np.mean(vals ** 2))), 3),
            "top_residues": [f"{res_keys[i][0]}{res_keys[i][1]}:{per_res[i]:.2f}" for i in top],
        })
        out["components"][-1]["_per_res"] = per_res
        out["components"][-1]["_mean_res"] = mean_res

    # ---- figure 1: common mode, reciprocal (against model amplitude) and real space (low-passed sections) ----
    d_full = g["d"][full]

    def lowpass(coef, d_cut=3.5):
        w = np.where(d_full >= d_cut, 1.0, 0.0) * np.exp(-10.0 / (4 * d_full**2))
        return fft(coef * w)

    ec_full = g["ec"][full]
    f1 = np.real(coefs[0] * np.conj(phase)) / scale                 # normalised units
    m1 = lowpass(coefs[0]).as_numpy_array()
    m1 /= m1.std()
    mg = lowpass(gsd).as_numpy_array()
    mg /= mg.std()
    mm = lowpass(model).as_numpy_array()
    mm /= mm.std()
    n = m1.shape
    cell = g["cell"]
    chains_ca = {}
    for ch in h.only_model().chains():
        chains_ca.setdefault(ch.id, [])
        for at in ch.atoms():
            if at.name.strip() == "CA":
                chains_ca[ch.id].append(at.xyz)
    fig = plt.figure(figsize=(17, 5.4))
    ax = fig.add_subplot(1, 4, 1)
    bins = np.quantile(ec_full, np.linspace(0, 1, 21))
    for s_lo, s_hi, col, lab in ((0, 3, "0.55", "low resolution (shells 1-3)"), (3, 7, "tab:purple", "middle (4-7)"),
                                 (7, 10, "tab:orange", "high (8-10)")):
        q = (shell >= s_lo) & (shell < s_hi)
        bc = np.digitize(ec_full[q], bins[1:-1])
        xs = [np.median(ec_full[q][bc == b]) for b in range(20) if np.sum(bc == b) > 20]
        ys = [np.mean(f1[q][bc == b]) for b in range(20) if np.sum(bc == b) > 20]
        ax.plot(xs, ys, "o-", color=col, ms=4, lw=1.5, label=lab)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("model |E_c|")
    ax.set_ylabel("component-1 coefficient along model phase")
    ax.set_title("Component 1 vs model amplitude", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ca_all = np.array([x for v in chains_ca.values() for x in v])
    zc = float(np.median(np.array(cs.unit_cell().fractionalize(flex.vec3_double(ca_all)))[:, 2]) % 1)
    for j, (vol, title) in enumerate(((m1, "Component 1"), (mg, "Joint ground-state difference"),
                                      (-mm, "Negated model map"))):
        ax = fig.add_subplot(1, 4, j + 2)
        iz = int(round(zc * n[2]))
        half = max(1, int(round(2.0 / cell[2] * n[2])))
        sec = np.mean([vol[:, :, (iz + d) % n[2]] for d in range(-half, half + 1)], 0)
        sec /= sec.std()
        ax.imshow(sec.T, origin="lower", cmap="RdBu_r", vmin=-3, vmax=3, extent=(0, cell[0], 0, cell[1]))
        for cid, xyzs in chains_ca.items():
            cf = np.array(cs.unit_cell().fractionalize(flex.vec3_double(xyzs)))
            near = np.abs(((cf[:, 2] - zc + 0.5) % 1) - 0.5) * cell[2] < 2.0
            cf = cf % 1
            ax.plot(cf[near, 0] * cell[0], cf[near, 1] * cell[1], ".", color="k", ms=3)
        ax.set_title(f"{title}\n3.5 Å low-pass, 4 Å slab mean", fontsize=10)
        ax.set_xlabel("x (Å)")
        if j == 0:
            ax.set_ylabel("y (Å)")
    out["common_mode_cc_lowpass_map_with_model"] = round(float(np.corrcoef(m1.ravel(), mm.ravel())[0, 1]), 3)
    out["common_mode_cc_lowpass_map_with_gs_diff"] = round(float(np.corrcoef(m1.ravel(), mg.ravel())[0, 1]), 3)
    fig.tight_layout()
    fig.savefig(VIEWS / "common_mode_sections.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ---- figure 2: 3D isosurfaces of the common mode near the model ----
    from scipy.spatial import cKDTree
    grid = np.indices(n).reshape(3, -1).T / np.array(n)
    cart = np.array(cs.unit_cell().orthogonalize(flex.vec3_double(grid)))
    # carve: within 2.5 A of any atom of the asymmetric-unit model (no symmetry copies; good enough for a view)
    atoms_c = np.array(xyz)
    lo = atoms_c.min(0) - 3
    hi = atoms_c.max(0) + 3
    # build a box grid in Cartesian space and sample the map there
    step = 0.7
    axes_ = [np.arange(lo[i], hi[i], step) for i in range(3)]
    G = np.stack(np.meshgrid(*axes_, indexing="ij"), -1).reshape(-1, 3)
    Gf = cs.unit_cell().fractionalize(flex.vec3_double(G))
    tree = cKDTree(atoms_c)
    dist, _ = tree.query(G)
    shape = tuple(len(a) for a in axes_)

    def sample(mp, s_):
        v = np.array([mp.eight_point_interpolation(f) for f in Gf]) / s_
        v[dist > 2.5] = 0
        return v.reshape(shape)

    m1lp = lowpass(coefs[0])
    v1 = sample(m1lp, float(np.std(m1lp.as_numpy_array())))
    fig = plt.figure(figsize=(13, 6.5))
    for j, (elev, azim) in enumerate(((20, 30), (20, 120))):
        ax = fig.add_subplot(1, 2, j + 1, projection="3d")
        for level, color in ((3.0, "tab:red"), (-3.0, "tab:blue")):
            vol = v1 if level > 0 else -v1
            if vol.max() <= abs(level):
                continue
            verts, faces, _, _ = marching_cubes(vol, level=abs(level), spacing=(step, step, step))
            verts += lo
            ax.plot_trisurf(verts[:, 0], verts[:, 1], faces, verts[:, 2], color=color, alpha=0.45, lw=0)
        for xyzs in chains_ca.values():
            c3 = np.array(xyzs)
            ax.plot(c3[:, 0], c3[:, 1], c3[:, 2], "-", color="0.35", lw=0.8)
        ax.view_init(elev, azim)
        ax.set_title(f"Component 1 (3.5 Å low-pass) at ±3σ within 2.5 Å of atoms (view {j + 1})")
        ax.set_axis_off()
    fig.savefig(VIEWS / "common_mode_3d.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ---- figure 3: per-residue rms of components 1-4, chains side by side ----
    fig, axes = plt.subplots(4, 1, figsize=(14, 9), sharex=True)
    xpos = np.arange(len(res_keys))
    breaks = [i for i in range(1, len(res_keys)) if res_keys[i][0] != res_keys[i - 1][0]]
    for k in range(4):
        pr = out["components"][k]["_per_res"]
        mr = out["components"][k]["_mean_res"]
        axes[k].bar(xpos, pr, width=0.9, color="0.65", label="rms at atoms")
        seg = [0] + breaks + [len(res_keys)]
        for i0, i1 in zip(seg[:-1], seg[1:]):
            axes[k].plot(xpos[i0:i1], mr[i0:i1], "-", color="tab:red", lw=1, label="mean at atoms" if i0 == 0 else None)
        for bk in breaks:
            axes[k].axvline(bk - 0.5, color="k", lw=0.8, ls="--")
        axes[k].axhline(0, color="k", lw=0.5)
        axes[k].set_ylabel(f"comp {k + 1} (σ)")
    axes[0].legend(loc="upper right", frameon=False, ncol=2)
    ticks = xpos[::20]
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels([f"{res_keys[i][0]}{res_keys[i][1]}" for i in ticks])
    axes[-1].set_xlabel("residue (chain A | chain B)")
    fig.suptitle("Component maps at model atoms, per residue")
    fig.savefig(VIEWS / "per_residue.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ---- figure 4: the 34 crystals' expansion coefficients ----
    import umap
    Lc = L - L.mean(0)
    U, S, Vt = np.linalg.svd(Lc, full_matrices=False)
    pcs = U * S
    pve = S**2 / np.sum(S**2)
    emb = umap.UMAP(n_neighbors=8, min_dist=0.3, random_state=0).fit_transform(L)
    covars = {
        "k (overall scale)": [summ[d]["k"] for d in ids],
        "anisotropy spread (Å²)": [summ[d]["B_aniso_spread"] for d in ids],
        "k_sol": [summ[d]["k_sol"] for d in ids],
        "σA, last shell": [summ[d]["sigma_a"][-1] for d in ids],
        "noise variance ψ": comp["psi"].tolist(),
        "component-1 loading": L[:, 0].tolist(),
    }
    corr = {name: [round(float(np.corrcoef(v, L[:, k])[0, 1]), 2) for k in range(4)] for name, v in covars.items()}
    out["loading_correlations_with_stage1"] = corr
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    labs = [d.replace("UCSF-", "") for d in ids]

    def scat(ax, P, c, title, cname, xl, yl):
        sc = ax.scatter(P[:, 0], P[:, 1], c=c, cmap="viridis", s=60, edgecolor="white", linewidth=0.8)
        for i, t in enumerate(labs):
            ax.annotate(t, P[i], fontsize=6.5, color="0.3", xytext=(3, 3), textcoords="offset points")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        fig.colorbar(sc, ax=ax, label=cname, shrink=0.85)

    scat(axes[0, 0], L[:, [0, 1]], L[:, 2], "Raw loadings: comp 1 vs comp 2", "comp-3 loading", "comp 1", "comp 2")
    scat(axes[0, 1], L[:, [1, 2]], L[:, 3], "Raw loadings: comp 2 vs comp 3", "comp-4 loading", "comp 2", "comp 3")
    scat(axes[0, 2], pcs[:, :2], comp["psi"], "PCA of the 34 × 10 loading matrix", "noise variance ψ",
         f"PC1 ({pve[0]:.0%})", f"PC2 ({pve[1]:.0%})")
    scat(axes[1, 0], emb, L[:, 0], "UMAP of loadings (n_neighbors 8)", "comp-1 loading", "UMAP 1", "UMAP 2")
    scat(axes[1, 1], emb, covars["anisotropy spread (Å²)"], "UMAP, coloured by anisotropy", "aniso spread (Å²)",
         "UMAP 1", "UMAP 2")
    ax = axes[1, 2]
    im = ax.imshow(L[np.argsort(L[:, 0])][:, :6], aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_yticks(range(len(ids)))
    ax.set_yticklabels(np.array(labs)[np.argsort(L[:, 0])], fontsize=5.5)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"c{k + 1}" for k in range(6)])
    ax.set_title("Loadings (crystals sorted by comp 1)", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.savefig(VIEWS / "loadings_embedding.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    for c_ in out["components"]:
        c_.pop("_per_res")
        c_.pop("_mean_res")
    out["pca_variance_fraction"] = np.round(pve[:5], 3).tolist()
    (VIEWS / "views.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
