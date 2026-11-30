"""Analysis step of ``mac1_series``: nuisance projection, whitening, ground state, series."""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import maptbx, miller  # noqa: F401
import iotbx.pdb  # noqa: F401

import json
from pathlib import Path

import numpy as np

from examples.datasets.mac1_series import REF, WORK
from examples.datasets.weak_data_screen import _local

N_SHELLS = 20


def _load(ids: list[str]):
    data = [np.load(WORK / f"{d}.npz") for d in ids]
    keys = []
    for z in data:
        h = z["hkl"].astype(np.int64)
        keys.append((h[:, 0] + 512) * 1_048_576 + (h[:, 1] + 512) * 1024 + (h[:, 2] + 512))
    common = keys[0]
    for k in keys[1:]:
        common = np.intersect1d(common, k)
    idx = [np.searchsorted(k[np.argsort(k)], common) for k in keys]
    order = [np.argsort(k)[i] for k, i in zip(keys, idx)]
    return data, order, common


def _nuisance(hkl: np.ndarray, a: np.ndarray, cs) -> np.ndarray:
    """Scale, overall-B and anisotropic-B regressors along the model phase: (N, 8)."""
    F = np.array(cs.unit_cell().fractionalization_matrix()).reshape(3, 3)
    s = hkl @ F                                     # Cartesian reciprocal vectors (1/A)
    s2 = (s**2).sum(1)
    cols = [a, s2 * a] + [s[:, i] * s[:, j] * a for i in range(3) for j in range(i, 3)]
    return np.stack(cols, 1)


def _extended_regressors(hkl: np.ndarray, cs, ph_ref: np.ndarray, k_sol: float, b_sol: float) -> np.ndarray:
    """In-phase parts of the bulk-solvent and cell-change derivatives of F from the common model.

    Bulk solvent: dF/dk_sol = F_mask exp(-B s^2/4) and dF/dB_sol = -s^2/4 k_sol F_mask exp(-B s^2/4).
    Cell: F with the same Cartesian sites in a cell with a = b (or c) changed by 0.1 %, minus F.
    Each column is Re(G conj(phase)), the part the data see along the model phase.
    """
    from cctbx import crystal
    from cctbx.array_family import flex

    from phridge.contrib.intensity_ll.dt_mask import build_f_masks

    xrs = iotbx.pdb.input(file_name=str(REF)).xray_structure_simple()
    mset = miller.set(cs, flex.miller_index([tuple(int(v) for v in row) for row in hkl]), anomalous_flag=False)
    arr = mset.array(data=flex.double(mset.size(), 0.0))
    fmask = np.asarray(build_f_masks(arr, xrs, None).f_mask.data(), np.complex128)
    s2 = np.asarray(mset.d_star_sq().data())
    e = np.exp(-b_sol * s2 / 4)
    cols = [fmask * e, -s2 / 4 * k_sol * fmask * e]
    fc0 = np.asarray(mset.structure_factors_from_scatterers(xrs, algorithm="direct").f_calc().data())
    sites = xrs.sites_cart()
    p0 = list(cs.unit_cell().parameters())
    for which in ((0, 1), (2,)):
        p1 = list(p0)
        for i in which:
            p1[i] *= 1.001
        cs1 = crystal.symmetry(unit_cell=p1, space_group_info=cs.space_group_info())
        x1 = xrs.customized_copy(crystal_symmetry=cs1)
        x1.set_sites_cart(sites)
        m1 = miller.set(cs1, mset.indices(), anomalous_flag=False)
        fc1 = np.asarray(m1.structure_factors_from_scatterers(x1, algorithm="direct").f_calc().data())
        cols.append(fc1 - fc0)
    return np.stack([np.real(c * np.conj(ph_ref)) for c in cols], 1)


def _project_out(x: np.ndarray, U: np.ndarray) -> np.ndarray:
    Q, _ = np.linalg.qr(U)
    return x - Q @ (Q.T @ x)


def _subspace_cos(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Cosines of the principal angles between the row spaces of A and B (r x N each)."""
    qa, _ = np.linalg.qr(A.T)
    qb, _ = np.linalg.qr(B.T)
    return np.linalg.svd(qa.T @ qb, compute_uv=False)


def analyse(ids: list[str], n_splits: int = 10, seed: int = 0, extended: bool = True) -> dict:
    from cctbx.array_family import flex

    from phridge.contrib.intensity_ll.stein import equal_count_shells

    data, order, common = _load(ids)
    K, N = len(ids), common.size
    z0 = data[0]
    hkl = z0["hkl"][order[0]].astype(np.float64)
    d = z0["d"][order[0]]
    shell = equal_count_shells(1 / d**2, N_SHELLS)
    pdb_inp = iotbx.pdb.input(file_name=str(REF))
    cs = pdb_inp.crystal_symmetry()

    # x_kh: difference coefficient along each crystal's model phase, on the model (absolute) scale
    X = np.empty((K, N))
    Xfw = np.empty((K, N))
    A = np.empty((K, N))
    ph_ref = None
    for k, (z, o) in enumerate(zip(data, order)):
        fm = z["f_model"][o]
        ph = fm / np.maximum(np.abs(fm), 1e-300)
        kt = float(z["k_total"])
        X[k] = np.real(z["stein_diff"][o] * np.conj(ph)) / kt
        Xfw[k] = np.real(z["fw_diff"][o] * np.conj(ph)) / kt
        A[k] = z["sigma_a"][o] * np.abs(fm) / kt
        if ids[k] == "UCSF-P0110":
            ph_ref = ph
    ph_ref = ph_ref if ph_ref is not None else ph
    ksol = float(np.median([z["k_sol"] for z in data]))
    bsol = float(np.median([z["b_sol"] for z in data]))
    EXT = _extended_regressors(hkl, cs, ph_ref, ksol, bsol) if extended else np.zeros((N, 0))

    def series(Xin: np.ndarray, project: bool) -> dict:
        R = np.array([_project_out(Xin[k], np.concatenate([_nuisance(hkl, A[k], cs), EXT], 1)) if project
                      else Xin[k] for k in range(K)])
        # whitening per crystal and shell by the rms deviation from the crystal mean
        dev = R - R.mean(0)
        sig = np.array([[np.sqrt(np.mean(dev[k, shell == s] ** 2)) for s in range(N_SHELLS)] for k in range(K)])
        Wt = 1 / sig[:, shell] ** 2
        ground = (R * Wt).sum(0) / Wt.sum(0)
        Y = (R - ground) / sig[:, shell]
        Y = Y - Y.mean(0)
        _, sv, Vt = np.linalg.svd(Y, full_matrices=False)
        lam = sv**2 / N
        edge = (1 + np.sqrt((K - 1) / N)) ** 2
        return {"R": R, "sig": sig, "ground": ground, "Y": Y, "lam": lam, "Vt": Vt, "edge": edge,
                "rank": int((lam > edge).sum())}

    out: dict = {"n_crystals": K, "n_reflections_common": int(N), "extended_nuisance": extended}
    s_raw = series(X, project=False)
    s = series(X, project=True)
    s_fw = series(Xfw, project=True)
    out["eigenvalues_stein"] = s["lam"][:12].round(4).tolist()
    out["eigenvalues_stein_no_nuisance_projection"] = s_raw["lam"][:12].round(4).tolist()
    out["eigenvalues_fw"] = s_fw["lam"][:12].round(4).tolist()
    out["mp_edge"] = round(float(s["edge"]), 5)
    out["rank_above_edge"] = {"stein": s["rank"], "stein_raw": s_raw["rank"], "fw": s_fw["rank"]}

    # how much of the unprojected components is nuisance
    Ubar = np.concatenate([_nuisance(hkl, A.mean(0), cs), EXT], 1)
    Q, _ = np.linalg.qr(Ubar / s_raw["sig"].mean(0)[shell][:, None])
    out["nuisance_fraction_raw_components"] = [round(float(np.sum((Q.T @ v) ** 2)), 3) for v in s_raw["Vt"][:6]]

    # cross-fitting over random halves
    rng = np.random.default_rng(seed)
    r = max(s["rank"], 1)
    r_eval = min(max(r, 3), 8)
    cos_all = []
    for _ in range(n_splits):
        p = rng.permutation(K)
        ha, hb = p[: K // 2], p[K // 2:]
        va = np.linalg.svd(s["Y"][ha] - s["Y"][ha].mean(0), full_matrices=False)[2][:r_eval]
        vb = np.linalg.svd(s["Y"][hb] - s["Y"][hb].mean(0), full_matrices=False)[2][:r_eval]
        cos_all.append(_subspace_cos(va, vb))
    cos_all = np.array(cos_all)
    out["split_half_cosines_mean"] = cos_all.mean(0).round(3).tolist()
    # noise reference for the same split: crystals' noise rows replaced by Gaussian noise
    cos_null = []
    for _ in range(3):
        G = rng.standard_normal((K, N))
        p = rng.permutation(K)
        va = np.linalg.svd(G[p[: K // 2]] - G[p[: K // 2]].mean(0), full_matrices=False)[2][:r_eval]
        vb = np.linalg.svd(G[p[K // 2:]] - G[p[K // 2:]].mean(0), full_matrices=False)[2][:r_eval]
        cos_null.append(_subspace_cos(va, vb))
    out["split_half_cosines_noise"] = np.mean(cos_null, 0).round(3).tolist()

    # leave-one-crystal-out: variance of the held-out crystal explained by the others' basis
    loo = {j: [] for j in (1, 2, 3, 5, 8)}
    for k in range(K):
        rest = np.delete(s["Y"], k, 0)
        V = np.linalg.svd(rest - rest.mean(0), full_matrices=False)[2]
        y = s["Y"][k] - rest.mean(0)
        for j in loo:
            loo[j].append(float(np.sum((V[:j] @ y) ** 2) / np.sum(y**2)))
    out["loo_explained_median"] = {j: round(float(np.median(v)), 5) for j, v in loo.items()}
    out["loo_explained_noise_expectation"] = {j: round(j / N, 6) for j in loo}

    # real space: ground state and components, rms per residue
    hs = pdb_inp.construct_hierarchy()
    atoms = list(hs.atoms())
    sites = np.asarray(hs.atoms().extract_xyz())
    g_ = maptbx.crystal_gridding(cs.unit_cell(), d_min=float(d.min()), resolution_factor=1 / 3,
                                 space_group_info=cs.space_group_info())
    mset = miller.set(cs, flex.miller_index([tuple(int(v) for v in row) for row in hkl]), anomalous_flag=False)

    def to_map(coef_real: np.ndarray) -> np.ndarray:
        c = mset.array(data=flex.complex_double(np.ascontiguousarray(coef_real * ph_ref)))
        f = c.fft_map(crystal_gridding=g_)
        f.apply_volume_scaling()
        return f.real_map_unpadded().as_numpy_array()

    res_atoms: dict[str, list[int]] = {}
    for i, a in enumerate(atoms):
        rg = a.parent().parent()
        res_atoms.setdefault(f"{a.chain().id}{rg.resseq_as_int()}{rg.atom_groups()[0].resname.strip()}", []).append(i)

    def per_residue(grid: np.ndarray, top: int = 8, signed: bool = False, protein_only: bool = False) -> list:
        loc = _local(grid, cs, sites, 1.2)
        val = {}
        for key, idxs in res_atoms.items():
            if protein_only and key.endswith("HOH"):
                continue
            v = np.concatenate([loc[i][0] for i in idxs])
            val[key] = float(v.mean()) if signed else float(np.sqrt(np.mean(v**2)))
        ranked = sorted(val.items(), key=lambda kv: -abs(kv[1]))
        bg = np.sqrt(np.mean(grid**2))
        return [(k, round(v / bg, 2)) for k, v in ranked[:top]]

    sig_bar = s["sig"].mean(0)[shell]
    is_w = np.array([a.parent().resname.strip() == "HOH" for a in atoms])

    def _wp(grid: np.ndarray) -> float:
        loc = _local(grid, cs, sites, 1.2)
        w = np.sqrt(np.mean(np.concatenate([loc[i][0] for i in np.flatnonzero(is_w)]) ** 2))
        p_ = np.sqrt(np.mean(np.concatenate([loc[i][0] for i in np.flatnonzero(~is_w)]) ** 2))
        return round(float(w / p_), 2)
    gmap = to_map(s["ground"])
    out["ground_state_top_residues_mean_over_rms"] = per_residue(gmap, signed=True)
    comps = []
    for j in range(min(max(r, 3), 6)):
        cmap = to_map(s["Vt"][j] * sig_bar)
        comps.append({"component": j + 1, "eigenvalue": round(float(s["lam"][j]), 4),
                      "top_residues_rms_over_cell_rms": per_residue(cmap),
                      "top_protein_residues": per_residue(cmap, protein_only=True),
                      "water_vs_protein_rms": _wp(cmap),
                      "loadings": np.round((s["Y"] @ s["Vt"][j]) / np.sqrt(N), 3).tolist()})
    out["components"] = comps
    meta = {"sigma_a": [float(z["sigma_a"].mean()) for z in data], "k_sol": [float(z["k_sol"]) for z in data],
            "b_sol": [float(z["b_sol"]) for z in data], "k_total": [float(z["k_total"]) for z in data],
            "cell_a": [float(z["cell"][0]) for z in data], "cell_c": [float(z["cell"][2]) for z in data]}
    for c in comps:
        L = np.array(c["loadings"])
        c["loading_correlations"] = {k: round(float(np.corrcoef(L, v)[0, 1]), 2) for k, v in meta.items()}
    out["ids"] = ids
    (WORK / "series.json").write_text(json.dumps(out, indent=1) + "\n")
    _print(out)
    return out


def _print(o: dict) -> None:
    print(f"{o['n_crystals']} crystals, {o['n_reflections_common']} common reflections; MP edge {o['mp_edge']}")
    for k in ("eigenvalues_stein", "eigenvalues_stein_no_nuisance_projection", "eigenvalues_fw"):
        print(f"  {k}: {o[k]}")
    print(f"  rank above edge: {o['rank_above_edge']}")
    print(f"  nuisance share of unprojected components 1-6: {o['nuisance_fraction_raw_components']}")
    print(f"  split-half subspace cosines: data {o['split_half_cosines_mean']}  noise {o['split_half_cosines_noise']}")
    print(f"  held-out variance explained (median): {o['loo_explained_median']}  noise {o['loo_explained_noise_expectation']}")
    print(f"  ground state (mean / map rms, by residue): {o['ground_state_top_residues_mean_over_rms']}")
    for c in o["components"]:
        print(f"  component {c['component']} (lambda {c['eigenvalue']}): water/protein rms {c['water_vs_protein_rms']}; "
              f"loadings vs {c['loading_correlations']}")
        print(f"      protein residues: {c['top_protein_residues']}")


# ---------------------------------------------------------------- basis for new crystals
def hkl_keys(hkl: np.ndarray) -> np.ndarray:
    h = np.asarray(hkl, np.int64)
    return (h[:, 0] + 512) * 1_048_576 + (h[:, 1] + 512) * 1024 + (h[:, 2] + 512)


def build_basis(ids: list[str], coef: str = "stein_diff") -> dict:
    """Ground state, whitening and series basis from the controls, for fitting new crystals.

    Same steps as ``analyse``: in-phase difference coefficients on the model scale, per-crystal
    nuisance projection (scale, B, anisotropy, bulk solvent, cell), whitening per crystal and
    shell, weighted ground state, SVD of the centred whitened matrix.
    """
    from phridge.contrib.intensity_ll.stein import equal_count_shells

    data, order, common = _load(ids)
    K, N = len(ids), common.size
    hkl = data[0]["hkl"][order[0]].astype(np.float64)
    d = data[0]["d"][order[0]]
    shell = equal_count_shells(1 / d**2, N_SHELLS)
    cs = iotbx.pdb.input(file_name=str(REF)).crystal_symmetry()
    ref_k = ids.index("UCSF-P0110") if "UCSF-P0110" in ids else 0
    fm = data[ref_k]["f_model"][order[ref_k]]
    ph_ref = fm / np.maximum(np.abs(fm), 1e-300)
    ksol = float(np.median([z["k_sol"] for z in data]))
    bsol = float(np.median([z["b_sol"] for z in data]))
    EXT = _extended_regressors(hkl, cs, ph_ref, ksol, bsol)
    R = np.empty((K, N))
    for k, (z, o) in enumerate(zip(data, order)):
        f = z["f_model"][o]
        ph = f / np.maximum(np.abs(f), 1e-300)
        kt = float(z["k_total"])
        x = np.real(z[coef][o] * np.conj(ph)) / kt
        a = z["sigma_a"][o] * np.abs(f) / kt
        R[k] = _project_out(x, np.concatenate([_nuisance(hkl, a, cs), EXT], 1))
    dev = R - R.mean(0)
    sig = np.array([[np.sqrt(np.mean(dev[k, shell == s_] ** 2)) for s_ in range(N_SHELLS)] for k in range(K)])
    Wt = 1 / sig[:, shell] ** 2
    ground = (R * Wt).sum(0) / Wt.sum(0)
    Y = (R - ground) / sig[:, shell]
    ybar = Y.mean(0)
    _, sv, Vt = np.linalg.svd(Y - ybar, full_matrices=False)
    return {"keys": common, "hkl": hkl, "d": d, "shell": shell, "cs": cs, "ph_ref": ph_ref, "EXT": EXT,
            "ground": ground, "ybar": ybar, "Vt": Vt, "lam": sv**2 / N, "sig_ctrl": sig.mean(0)}
