"""Site machinery for partial-occupancy detection on the common reflection set of the Mac1 series.

Symmetry-expanded soft site mask on the map grid (near the ligand, away from protein atoms),
synthesis and back-transform on the same Miller set (exact inverse), and ligand structure factors.
"""

from __future__ import annotations

import cctbx  # noqa: F401  (cctbx before torch)
from cctbx import maptbx, miller  # noqa: F401
import iotbx.pdb  # noqa: F401

from pathlib import Path

import numpy as np

STD = set("ALA GLY SER THR VAL LEU ILE MET PHE TYR TRP PRO HIS LYS ARG ASP GLU ASN GLN CYS".split())


def ligand_atoms(model_path: Path) -> list[dict]:
    """Non-standard, non-solvent heavy atoms of the first ligand alternate in a hit model, as plain records."""
    h = iotbx.pdb.input(file_name=str(model_path)).construct_hierarchy()
    lig = [a for a in h.atoms() if a.parent().resname.strip() not in STD | {"HOH", "DMS", "EDO"}
           and a.element.strip() not in ("H", "D")]
    alts = sorted({a.parent().altloc for a in lig})
    return [{"xyz": tuple(a.xyz), "b": float(a.b), "occ": float(a.occ), "name": a.name.strip(),
             "element": a.element.strip(), "resname": a.parent().resname.strip(),
             "chain": a.parent().parent().parent().id} for a in lig if a.parent().altloc == alts[0]]


def smooth_le(d, r0, r1):
    """1 for d <= r0, cosine to 0 at r1."""
    with np.errstate(invalid="ignore"):
        return np.where(d <= r0, 1.0, np.where(d >= r1, 0.0, 0.5 * (1 + np.cos(np.pi * (d - r0) / (r1 - r0)))))


class SiteTools:
    def __init__(self, hkl: np.ndarray, cell, d_min: float, prot_xyz: np.ndarray, sg: str = "P 43"):
        from cctbx import crystal
        from cctbx.array_family import flex

        self.cs = crystal.symmetry(unit_cell=tuple(cell), space_group_symbol=sg)
        self.uc = self.cs.unit_cell()
        assert np.allclose(self.uc.parameters()[3:], 90.0), "orthogonal cells only"
        self.ms = miller.set(self.cs, flex.miller_index([tuple(int(v) for v in h) for h in hkl]), anomalous_flag=False)
        self.gridding = maptbx.crystal_gridding(self.uc, d_min=d_min, resolution_factor=1 / 3,
                                                space_group_info=self.cs.space_group_info())
        self.n_grid = self.gridding.n_real()
        self.cellv = np.array(self.uc.parameters()[:3])
        gi = np.indices(self.n_grid).reshape(3, -1).T / np.array(self.n_grid)
        self.gcart = gi * self.cellv
        self.d_pro = self._dist(prot_xyz)

    def _expand(self, xyz):
        from cctbx.array_family import flex

        fr = np.array(self.uc.fractionalize(flex.vec3_double(xyz)))
        out = []
        for op in self.cs.space_group().all_ops():
            r = np.array(op.r().as_double()).reshape(3, 3)
            t = np.array(op.t().as_double())
            f = ((fr @ r.T) + t) % 1.0
            f[f >= 1.0] = 0.0
            out.append(f)
        return np.concatenate(out)

    def _dist(self, xyz, upper=4.0):
        from scipy.spatial import cKDTree

        return cKDTree(self._expand(xyz) * self.cellv, boxsize=self.cellv).query(self.gcart, distance_upper_bound=upper)[0]

    def site_mask(self, lig_xyz, lig_radius=1.6, prot_exclude=1.4):
        d_lig = self._dist(lig_xyz)
        chi = smooth_le(d_lig, lig_radius, lig_radius + 0.6) * (1 - smooth_le(self.d_pro, prot_exclude - 0.2,
                                                                              prot_exclude + 0.2))
        return chi.reshape(self.n_grid)

    def synth(self, coef):
        from cctbx.array_family import flex

        mp = self.ms.array(data=flex.complex_double(np.ascontiguousarray(coef))).fft_map(crystal_gridding=self.gridding)
        mp.apply_volume_scaling()
        return mp.real_map_unpadded().as_numpy_array()

    def back(self, rmap):
        """Exact inverse of ``synth`` on the Miller set (use_sg sums over the operators: divide by the order)."""
        from cctbx.array_family import flex

        fm = flex.double(np.ascontiguousarray(rmap).ravel())
        fm.reshape(flex.grid(self.n_grid))
        return self.ms.structure_factors_from_map(map=fm, use_scale=True, anomalous_flag=False,
                                                  use_sg=True).data().as_numpy_array() / self.cs.space_group().order_z()

    def ligand_sf(self, lig, shift=None, db=0.0):
        from cctbx import xray

        xs = xray.structure(crystal_symmetry=self.cs)
        for at in lig:
            xyz = np.array(at["xyz"]) + (0 if shift is None else shift)
            xs.add_scatterer(xray.scatterer(label=at["name"], site=self.uc.fractionalize(tuple(xyz)),
                                            u=(at["b"] + db) / (8 * np.pi**2), occupancy=1.0,
                                            scattering_type=at["element"]))
        return self.ms.structure_factors_from_scatterers(xs, algorithm="direct").f_calc().data().as_numpy_array()
