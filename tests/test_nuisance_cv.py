"""Cross-fitted nuisance posterior and held-out audit (normalized units, no cctbx needed)."""

from __future__ import annotations

try:
    import cctbx  # noqa: F401  (cctbx before torch)
    from cctbx import xray  # noqa: F401
except ImportError:
    pass

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from phridge.contrib.intensity_ll.nuisance_cv import (
    NuisanceCVOptions,
    free_folds,
    grid_loglik,
    grid_posterior,
    integrated_audit_terms,
    nodes,
    shell_audit,
)


@pytest.fixture(autouse=True)
def _isolate_warm_cache():
    from phridge.contrib.intensity_ll import mli

    saved = dict(mli._WARM)
    yield
    mli._WARM.clear()
    mli._WARM.update(saved)


def _simulate(n, sA, sZ, nu=None, seed=0):
    """Normalized acentric data drawn from the Rice prior and a normal or Student-t noise model."""
    rng = np.random.default_rng(seed)
    ec = np.abs(rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2)
    a = 1 - sA**2
    f = sA * ec + np.sqrt(a / 2) * (rng.normal(size=n) + 1j * rng.normal(size=n))
    noise = rng.normal(size=n)
    if nu is not None:
        noise = noise / np.sqrt(rng.gamma(nu / 2, 2 / nu, size=n))
    t = lambda x: torch.as_tensor(x, dtype=torch.float64)  # noqa: E731
    return t(ec), t(np.abs(f) ** 2 + sZ * noise), t(np.full(n, sZ)), torch.zeros(n, dtype=torch.bool)


def _audit(Ec, Zo, sZ, cen, mode, integrate, opts):
    n = Ec.shape[0]
    shell = np.zeros(n, dtype=int)
    fold = free_folds(np.ones(n, bool), shell, cen.numpy(), opts.n_folds, 0)
    L = grid_loglik(Ec, Zo, sZ, cen, opts)
    acc = {"c": np.zeros(n), "a": np.zeros(n), "r_curv": np.zeros(n)}
    for k in range(opts.n_folds):
        post = grid_posterior(L, shell, fold != k, opts.sigma_a_grid, opts.nu_grid, mode)
        held = np.nonzero(fold == k)[0]
        t = integrated_audit_terms(Ec[held], Zo[held], sZ[held], cen[held], shell[held],
                                   nodes(post, integrate, opts.n_nodes), post.shells, opts)
        for key in acc:
            acc[key][held] = t[key]
    row = shell_audit(acc, shell, cen.numpy(), np.ones(n, bool))[0]
    return row["R_score"] / row["R_curv"], row


def test_folds_partition_free_set_and_skip_work():
    rng = np.random.default_rng(0)
    n = 5000
    r_free = rng.random(n) < 0.1
    shell = rng.integers(0, 10, n)
    cen = rng.random(n) < 0.1
    fold = free_folds(r_free, shell, cen, 5, seed=3)
    assert np.all(fold[~r_free] == -1)
    assert set(np.unique(fold[r_free])) == set(range(5))
    for s in range(10):
        counts = np.bincount(fold[r_free & (shell == s) & ~cen], minlength=5)
        assert counts.max() - counts.min() <= 1


def test_posterior_width_shrinks_with_more_free_reflections():
    opts = NuisanceCVOptions(nu_grid=[float("inf")], sigma_a_grid=list(np.round(1 / (1 + np.exp(-np.linspace(0, 4, 40))), 5)))
    widths = []
    for n in (200, 3200):
        Ec, Zo, sZ, cen = _simulate(n, 0.85, 0.05)
        L = grid_loglik(Ec, Zo, sZ, cen, opts)
        post = grid_posterior(L, np.zeros(n, int), np.ones(n, bool), opts.sigma_a_grid, opts.nu_grid, "gaussian")
        widths.append(post.sigma_a_moments()[1][0])
    assert widths[1] < widths[0] / 2


def test_well_specified_audit_is_calibrated_for_all_variants():
    Ec, Zo, sZ, cen = _simulate(4000, 0.85, 0.1)
    opts = NuisanceCVOptions(nu_grid=[5.0, 15.0, float("inf")])
    for mode, integ in [("gaussian", False), ("gaussian", True), ("global", False), ("global", True)]:
        ratio, row = _audit(Ec, Zo, sZ, cen, mode, integ, opts)
        assert ratio == pytest.approx(1.0, abs=0.08), (mode, integ, row)


def test_t_noise_is_found_and_t_audit_is_calibrated():
    Ec, Zo, sZ, cen = _simulate(4000, 0.85, 0.6, nu=3.0, seed=1)
    opts = NuisanceCVOptions(nu_grid=[2.0, 3.0, 5.0, 10.0, float("inf")])
    n = Ec.shape[0]
    L = grid_loglik(Ec, Zo, sZ, cen, opts)
    post = grid_posterior(L, np.zeros(n, int), np.ones(n, bool), opts.sigma_a_grid, opts.nu_grid, "global")
    m, sd, p_inf = post.nu_moments()
    assert p_inf[0] < 0.01 and 2.0 <= np.exp(m[0]) <= 5.0
    r_t, _ = _audit(Ec, Zo, sZ, cen, "global", False, opts)
    r_g, _ = _audit(Ec, Zo, sZ, cen, "gaussian", False, opts)
    assert abs(r_t - 1) < 0.1
    assert abs(r_g - 1) > abs(r_t - 1)


def test_options_validate():
    assert NuisanceCVOptions.model_validate({"n_folds": 3}).n_folds == 3
    with pytest.raises(ValidationError):
        NuisanceCVOptions.model_validate({"n_folds": 1})
    with pytest.raises(ValidationError):
        NuisanceCVOptions.model_validate({"bogus": 1})


def test_gaussian_mode_puts_all_mass_on_infinite_nu():
    Ec, Zo, sZ, cen = _simulate(500, 0.85, 0.1, nu=3.0)
    opts = NuisanceCVOptions(nu_grid=[3.0, 10.0, float("inf")])
    L = grid_loglik(Ec, Zo, sZ, cen, opts)
    post = grid_posterior(L, np.zeros(500, int), np.ones(500, bool), opts.sigma_a_grid, opts.nu_grid, "gaussian")
    assert post.weights[0, :, :2].sum() == 0 and post.weights[0, :, 2].sum() == pytest.approx(1.0)
