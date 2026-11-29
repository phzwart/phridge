"""Maximum-entropy unmodelled density: operator, prejudice and a small synthetic recovery."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cctbx")

from cctbx import crystal, maptbx, xray  # noqa: E402
from cctbx.array_family import flex  # noqa: E402
import torch  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from phridge.contrib.intensity_ll.maxent import (  # noqa: E402
    MaxEntOptions,
    SymmetrisedSF,
    build_prejudice,
    distance_to_sites,
    fit,
)


def _structure(n_atoms=40, seed=0, sg="P 1 21 1"):
    cs = crystal.symmetry(unit_cell=(30, 32, 28, 90, 100, 90), space_group_symbol=sg)
    rng = np.random.default_rng(seed)
    scat = flex.xray_scatterer()
    for i in range(n_atoms):
        scat.append(xray.scatterer(label=f"C{i}", site=tuple(rng.random(3) * [1, 0.5, 1]), u=0.2, scattering_type="C"))
    return xray.structure(crystal_symmetry=cs, scatterers=scat)


def test_symmetrised_sf_matches_structure_factors_of_a_symmetric_map():
    xrs = _structure()
    fc = xrs.structure_factors(d_min=2.0, algorithm="direct").f_calc()
    g = maptbx.crystal_gridding(xrs.unit_cell(), d_min=2.0, resolution_factor=1 / 3, space_group_info=xrs.space_group_info())
    fft = fc.fft_map(crystal_gridding=g)
    fft.apply_volume_scaling()
    rho = fft.real_map_unpadded().as_numpy_array()
    F = SymmetrisedSF(np.array(fc.indices()), xrs.crystal_symmetry(), rho.shape)(torch.as_tensor(rho)).numpy()
    ref = np.asarray(fc.data())
    assert np.linalg.norm(F - ref) / np.linalg.norm(ref) < 1e-6


def test_distance_and_prejudice_shell():
    xrs = _structure(n_atoms=5)
    sites = np.array(xrs.sites_cart())
    opts = MaxEntOptions(r_inner=1.5, r_outer=4.0, blur_b=0.0)
    prej = build_prejudice(sites, xrs.crystal_symmetry(), 2.0, 0.0, opts)
    dist = distance_to_sites(sites, xrs.crystal_symmetry(), prej.n_real)
    assert dist.min() < 0.6
    assert np.all(prej.shell == ((dist > 1.5) & (dist < 4.0)))
    assert np.allclose(prej.m[prej.shell], opts.m0)


def test_options_validate():
    assert MaxEntOptions.model_validate({"m0": 0.05}).m0 == 0.05
    with pytest.raises(ValidationError):
        MaxEntOptions.model_validate({"floor": 2.0})
    with pytest.raises(ValidationError):
        MaxEntOptions.model_validate({"bogus": 1})


@pytest.mark.slow
def test_fit_recovers_a_missing_atom_with_a_gaussian_target():
    """Synthetic: data from 41 atoms, model with 40; max-ent with a least-squares-like target
    (Gaussian NLL on complex F, sigma 1) puts density at the missing site."""
    full = _structure(n_atoms=41, seed=3)
    model = full.select(flex.bool([True] * 40 + [False]))
    cs = full.crystal_symmetry()
    f_true = np.asarray(full.structure_factors(d_min=2.0, algorithm="direct").f_calc().data())
    fc = model.structure_factors(d_min=2.0, algorithm="direct").f_calc()
    f_model = np.asarray(fc.data())

    class _Target:
        def per_reflection(self, F, obs):
            return (F.abs() - torch.as_tensor(np.abs(f_true))) ** 2

    opts = MaxEntOptions(m0=0.01, r_inner=1.0, r_outer=5.0, blur_b=10.0, max_iter=80)
    prej = build_prejudice(np.array(model.sites_cart()), cs, 2.0, 10.0, opts)
    sf = SymmetrisedSF(np.array(fc.indices()), cs, prej.n_real)
    n = f_model.size
    work = np.ones(n, bool)
    work[::10] = False
    res, _ = fit(sf, prej, f_model, 1.0, _Target(), None, work, ~work, 1.0, opts)
    assert res.nll_work < res.nll_work_start
    missing = np.array(full.sites_cart())[40]
    from examples.datasets.maxent_screen import _interp

    v_missing = _interp(res.rho, cs, missing[None])[0]
    assert v_missing > np.quantile(res.rho[prej.shell], 0.99)
