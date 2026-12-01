"""Multidimensional map view of the Mac1 low-rank series fit (``mac1_series_likelihood``).

From one fit: Tweedie (posterior) and Stein (unshrunk) coefficients for the common mean and each
orthogonal series term, along the model phase. Real-space maps:

* mean difference  z - sigma_g e_c           (what every crystal has and the model lacks)
* series term k    t_k                       (orthogonal maps; crystal n carries a_nk t_k)
* variability      sqrt(sum_k t_k(x)^2 / N)  (rms over crystals of the perturbation density, since
                                              the crystal coefficients are orthonormal)

Writes CCP4 maps and figures to ``data/mac1_ground_state/series/views_K{K}[_free]``.

    python -m examples.datasets.mac1_series_views --K 3 --free-scale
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

SOUT = OUT / "series"


def main(argv: list[str] | None = None) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cctbx import crystal
    from cctbx.array_family import flex
    from iotbx import ccp4_map

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--free-scale", action="store_true")
    p.add_argument("--explicit", action="store_true")
    a = p.parse_args(argv)
    tag = f"K{a.K}{'_expl' if a.explicit else ('_free' if a.free_scale else '')}"
    f = np.load(SOUT / f"series_{tag}.npz")
    js = json.loads((SOUT / f"series_{tag}.json").read_text())
    V = SOUT / f"views_{tag}"
    V.mkdir(parents=True, exist_ok=True)
    ids = json.loads((DMSO_DIR / "controls.json").read_text())["ids"]
    summ = json.loads((OUT / "summary.json").read_text())["stage1"]
    N, K = f["A"].shape
    d, shell, scale, phase = f["d"], f["shell"], f["scale"], f["phase"]
    n_sh = int(shell.max()) + 1

    cs = crystal.symmetry(unit_cell=tuple(f["cell"]), space_group_symbol="P 43")
    ms = miller.set(cs, flex.miller_index([tuple(int(x) for x in h) for h in f["hkl"]]), anomalous_flag=False)
    gridding = maptbx.crystal_gridding(cs.unit_cell(), d_min=float(d.min()), resolution_factor=1 / 3,
                                       space_group_info=cs.space_group_info())
    lowpass_w = np.where(d >= 3.0, 1.0, 0.0) * np.exp(-8.0 / (4 * d**2))

    def fft(c):
        m = ms.array(data=flex.complex_double(np.ascontiguousarray(c))).fft_map(crystal_gridding=gridding)
        m.apply_volume_scaling()
        return m.real_map_unpadded()

    def coef(v, lp=False):
        return v * scale * phase * (lowpass_w if lp else 1.0)

    maps = {}
    for kind in ("tweedie", "stein"):
        X = f[kind]
        maps[f"mean_{kind}"] = fft(coef(X[:, 0]))
        for k in range(K):
            maps[f"t{k + 1}_{kind}"] = fft(coef(X[:, 1 + k]))
    var = sum(maps[f"t{k + 1}_stein"].as_numpy_array() ** 2 for k in range(K))
    var_map = np.sqrt(var / N)
    vflex = flex.double(var_map.ravel())
    vflex.reshape(flex.grid(maps["mean_stein"].all()))
    maps["variability_stein"] = vflex
    for name, m in maps.items():
        ccp4_map.write_ccp4_map(file_name=str(V / f"{name}.ccp4"), unit_cell=cs.unit_cell(), space_group=cs.space_group(),
                                map_data=m, labels=flex.std_string([f"Mac1 series {tag} {name}"]))

    # shrinkage: Tweedie / Stein spread per shell and term (the multivariate R)
    R = np.array([[np.std(f["tweedie"][shell == s, j]) / max(np.std(f["stein"][shell == s, j]), 1e-12)
                   for j in range(1 + K)] for s in range(n_sh)])

    # model atoms
    pdb = iotbx.pdb.input(file_name=str(REF))
    h = pdb.construct_hierarchy()
    h.remove_alt_confs(always_keep_one_conformer=True)
    h = h.select(h.atom_selection_cache().selection("not water and not element H"))
    frac = cs.unit_cell().fractionalize(h.atoms().extract_xyz())
    res_keys, res_of_atom, chains_ca = [], [], {}
    for ch in h.only_model().chains():
        for rg in ch.residue_groups():
            res_keys.append((ch.id, rg.resseq_as_int()))
            for at in rg.atoms():
                res_of_atom.append(len(res_keys) - 1)
                if at.name.strip() == "CA":
                    chains_ca.setdefault(ch.id, []).append(at.xyz)
    res_of_atom = np.array(res_of_atom)

    def at_atoms(m, norm=True):
        arr = m.as_numpy_array()
        s_ = arr.std() if norm else 1.0
        v = np.array([m.eight_point_interpolation(fr) for fr in frac]) / s_
        return v, s_

    out = {"tag": tag, "R_tweedie_over_stein_by_shell": np.round(R, 3).tolist(), "terms": []}
    per_res = {}
    for name in ["mean_stein"] + [f"t{k + 1}_stein" for k in range(K)] + ["variability_stein"]:
        m = maps[name]
        arr = m.as_numpy_array()
        if name.startswith("variability"):
            v = np.array([m.eight_point_interpolation(fr) for fr in frac])
            ratio = float(v.mean() / arr.mean())
            per_res[name] = np.array([np.mean(v[res_of_atom == r]) for r in range(len(res_keys))]) / arr.mean()
            out["variability_atoms_over_cell_mean"] = round(ratio, 3)
            continue
        v, _ = at_atoms(m)
        pr = np.array([np.sqrt(np.mean(v[res_of_atom == r] ** 2)) for r in range(len(res_keys))])
        per_res[name] = pr
        top = np.argsort(pr)[::-1][:8]
        out["terms"].append({"map": name, "rms_at_atoms_sigma": round(float(np.sqrt(np.mean(v**2))), 3),
                             "mean_at_atoms_sigma": round(float(v.mean()), 3),
                             "top_residues": [f"{res_keys[i][0]}{res_keys[i][1]}:{pr[i]:.2f}" for i in top]})

    # ---------- figure 1: multidimensional map view, low-passed sections ----------
    names = ["mean_tweedie", "mean_stein"] + [f"t{k + 1}_stein" for k in range(min(K, 3))] + ["variability"]
    lp_maps = {}
    for kind in ("tweedie", "stein"):
        lp_maps[f"mean_{kind}"] = fft(coef(f[kind][:, 0], lp=True)).as_numpy_array()
        for k in range(K):
            lp_maps[f"t{k + 1}_{kind}"] = fft(coef(f[kind][:, 1 + k], lp=True)).as_numpy_array()
    lp_maps["variability"] = np.sqrt(sum(lp_maps[f"t{k + 1}_stein"] ** 2 for k in range(K)) / N)
    cell = f["cell"]
    ca_all = np.array([x for v in chains_ca.values() for x in v])
    zc = float(np.median(np.array(cs.unit_cell().fractionalize(flex.vec3_double(ca_all)))[:, 2]) % 1)
    n = lp_maps["mean_stein"].shape
    iz = int(round(zc * n[2]))
    half = max(1, int(round(2.0 / cell[2] * n[2])))
    fig, axes = plt.subplots(2, 3, figsize=(16, 10.5))
    titles = {"mean_tweedie": "Common mean − model, Tweedie", "mean_stein": "Common mean − model, Stein",
              "variability": "Variability √(Σ t_k² / N), Stein"}
    for ax, name in zip(axes.ravel(), names):
        vol = lp_maps[name]
        sec = np.mean([vol[:, :, (iz + dd) % n[2]] for dd in range(-half, half + 1)], 0)
        if name == "variability":
            sec = sec / vol.mean()
            ax.imshow(sec.T, origin="lower", cmap="viridis", vmin=0, vmax=2.5, extent=(0, cell[0], 0, cell[1]))
        else:
            sec = sec / vol.std()
            ax.imshow(sec.T, origin="lower", cmap="RdBu_r", vmin=-3, vmax=3, extent=(0, cell[0], 0, cell[1]))
        for xyzs in chains_ca.values():
            cf = np.array(cs.unit_cell().fractionalize(flex.vec3_double(xyzs)))
            near = np.abs(((cf[:, 2] - zc + 0.5) % 1) - 0.5) * cell[2] < 2.0
            cf = cf % 1
            ax.plot(cf[near, 0] * cell[0], cf[near, 1] * cell[1], ".", color="k", ms=3)
        t = titles[name] if name in titles else \
            f"Series term {name[1]} (Stein, {js['series_variance_fraction'][int(name[1]) - 1]:.0%} of series variance)"
        ax.set_title(t + "\n3 Å low-pass, 4 Å slab", fontsize=10)
        ax.set_xlabel("x (Å)")
    fig.suptitle(f"Mac1, 34 ground-state crystals: common mean + {K} orthogonal series terms "
                 "(σ units; variability relative to its cell mean)")
    fig.tight_layout()
    fig.savefig(V / "map_view.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # ---------- figure 2: crystal coefficients and shrinkage ----------
    A = f["A"]
    labs = [x.replace("UCSF-", "") for x in ids]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8))
    nuis = {"σA, last shell": [summ[x]["sigma_a"][-1] for x in ids], "k_sol": [summ[x]["k_sol"] for x in ids],
            "k (overall scale)": [summ[x]["k"] for x in ids]}
    for ax, (i, j), (cn, cv) in zip(axes[:3], [(0, 1), (1, 2), (0, 2)][: max(1, K - 0)], nuis.items()):
        if K < 2:
            break
        jj = min(j, K - 1)
        sc = ax.scatter(A[:, i], A[:, jj], c=cv, cmap="viridis", s=55, edgecolor="white", linewidth=0.8)
        for q, t in enumerate(labs):
            ax.annotate(t, (A[q, i], A[q, jj]), fontsize=6, color="0.35", xytext=(3, 3), textcoords="offset points")
        ax.axhline(0, color="0.8", lw=0.6)
        ax.axvline(0, color="0.8", lw=0.6)
        ax.set_xlabel(f"a_{i + 1}")
        ax.set_ylabel(f"a_{jj + 1}")
        r = [js["loading_correlations_with_stage1"][{"σA, last shell": "sigma_a_last", "k_sol": "k_sol",
                                                    "k (overall scale)": "k"}[cn]][t_] for t_ in (i, jj)]
        ax.set_title(f"Crystal coefficients, coloured by {cn}\nr = {r[0]:+.2f} (a_{i + 1}), {r[1]:+.2f} (a_{jj + 1})",
                     fontsize=10)
        fig.colorbar(sc, ax=ax, shrink=0.85, label=cn)
    ax = axes[3]
    dmed = [np.median(d[shell == s]) for s in range(n_sh)]
    ax.plot(dmed, R[:, 0], "o-", color="k", label="common mean")
    for k in range(K):
        ax.plot(dmed, R[:, 1 + k], "o-", label=f"term {k + 1}")
    ax.invert_xaxis()
    ax.set_xlabel("resolution (Å)")
    ax.set_ylabel("sd(Tweedie) / sd(Stein)")
    ax.set_title("Shrinkage per shell (multivariate R)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(V / "coefficients.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # ---------- figure 3: per residue ----------
    rows = ["mean_stein"] + [f"t{k + 1}_stein" for k in range(K)] + ["variability_stein"]
    fig, axes = plt.subplots(len(rows), 1, figsize=(14, 2.1 * len(rows)), sharex=True)
    xpos = np.arange(len(res_keys))
    breaks = [i for i in range(1, len(res_keys)) if res_keys[i][0] != res_keys[i - 1][0]]
    for ax, name in zip(axes, rows):
        ax.bar(xpos, per_res[name], width=0.9, color="0.55" if "variab" not in name else "tab:green")
        for bk in breaks:
            ax.axvline(bk - 0.5, color="k", lw=0.8, ls="--")
        ax.set_ylabel(name.replace("_stein", "").replace("variability", "variab.\n(÷ mean)"), fontsize=9)
    ticks = xpos[::20]
    axes[-1].set_xticks(ticks)
    axes[-1].set_xticklabels([f"{res_keys[i][0]}{res_keys[i][1]}" for i in ticks])
    axes[-1].set_xlabel("residue (chain A | chain B)")
    fig.suptitle("Stein maps at model atoms, per residue (rms in σ; variability relative to the cell mean)")
    fig.tight_layout()
    fig.savefig(V / "per_residue.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    (V / "views.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
