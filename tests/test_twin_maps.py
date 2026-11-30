"""Twinned-pair likelihood, Tweedie coefficients and 2x2 Stein response."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from phridge.contrib.intensity_ll import twin


def _pair(rng, alpha, snr, cen, correlated):
    sa = rng.uniform(0.3, 0.95, 2)
    Ec = np.sqrt(rng.exponential(1, 2))
    v = 1 - sa**2
    d = np.where(cen, np.sqrt(v) * rng.standard_normal(2), np.sqrt(v / 2) * rng.standard_normal(2))
    im = np.where(cen, 0, np.sqrt(v / 2) * rng.standard_normal(2))
    J = (sa * Ec + d) ** 2 + im**2
    W = twin.twin_matrix(alpha, np.array([1.0]))[0]
    s = max(J.mean(), 0.3) / snr * np.ones(2)
    C = W @ np.diag(s**2) @ W.T + np.diag(s**2) if correlated else np.diag(s**2)
    y = W @ J + np.linalg.cholesky(C) @ rng.standard_normal(2)
    return y, C, W, Ec, sa, np.array([cen, cen])


@pytest.mark.parametrize("alpha", [0.0, 0.2, 0.45, 0.5])
@pytest.mark.parametrize("cen", [False, True])
def test_polar_quadrature_matches_brute_force(alpha, cen):
    rng = np.random.default_rng(int(alpha * 100) + 7 * cen)
    for snr, corr in [(0.5, False), (5.0, True), (30.0, False)]:
        y, C, W, Ec, sa, cc = _pair(rng, alpha, snr, cen, corr)
        L, c = twin.pair_posterior(y[None], C[None], W[None], Ec[None], sa[None], cc[None])
        Lb, cb = twin.brute_force_pair(y, C, W, Ec, sa, cc, n=1500)
        assert abs(L[0] - Lb) < 2e-3
        assert np.abs(c[0] - cb).max() < 2e-3


def test_untwinned_limit_is_two_singles():
    rng = np.random.default_rng(1)
    N, s = 300, 0.3
    Ec, sa = np.sqrt(rng.exponential(1, (N, 2))), np.full((N, 2), 0.8)
    cen = rng.random((N, 2)) < 0.2
    y = rng.exponential(1, (N, 2)) + s * rng.standard_normal((N, 2))
    C = np.tile(np.eye(2) * s * s, (N, 1, 1))
    L, c = twin.pair_posterior(y, C, twin.twin_matrix(0.0, np.ones(N)), Ec, sa, cen)
    la, ca = twin.single_posterior(y[:, 0], np.full(N, s), Ec[:, 0], sa[:, 0], cen[:, 0])
    lb, cb = twin.single_posterior(y[:, 1], np.full(N, s), Ec[:, 1], sa[:, 1], cen[:, 1])
    assert np.allclose(L, la + lb, atol=1e-4)
    assert np.allclose(c, np.stack([ca, cb], 1), atol=1e-4)


def _synthetic(alpha, n_pairs=1500, sa_true=0.8, seed=0):
    rng = np.random.default_rng(seed)
    n = 2 * n_pairs
    Ec = np.sqrt(rng.exponential(1, n))
    cen = np.zeros(n, bool)
    v = 1 - sa_true**2
    J = (sa_true * Ec + np.sqrt(v / 2) * rng.standard_normal(n)) ** 2 + v / 2 * rng.standard_normal(n) ** 2
    sZ = np.full(n, 0.15)
    Z = J + sZ * rng.standard_normal(n)
    mate = np.arange(n) ^ 1                      # pairs (0,1), (2,3), ...
    return twin.simulate_twinned(Z, sZ, np.ones(n), mate, alpha, seed=seed), Ec, cen


def test_sigma_a_and_response():
    q = twin.TwinQuadrature(n_theta=24, n_u=20)
    out = {}
    for alpha in (0.0, 0.45):
        td, Ec, cen = _synthetic(alpha)
        shell = np.zeros(Ec.size, np.int64)
        sa = twin.fit_sigma_a(td, Ec, cen, shell, 1, q)
        assert abs(sa[0] - 0.8) < 0.05
        out[alpha] = twin.stein_response_twin(td, Ec, np.full(Ec.size, sa[0]), cen, shell, 1, n_draws=2, q=q)
    r0, r3 = out[0.0], out[0.45]
    # untwinned acentric: sum and difference eigenvalues equal (no coupling), near 1/2
    assert abs(r0.eig[0, 0] - r0.eig[0, 1]) < 0.06
    assert 0.2 < r0.eig[0, 0] < 0.55
    # twinning lowers the difference eigenvalue: the data separate the mates less well
    assert r3.eig[0, 1] < 0.6 * r0.eig[0, 1]


def test_detwinning_baselines_invert_shapes():
    td, Ec, cen = _synthetic(0.2, n_pairs=200)
    Z, S = twin.algebraic_detwin(td, Ec.size)
    assert np.all(np.isfinite(Z)) and np.all(S > 0)
    Zp, Sp = twin.proportional_detwin(td, (0.8 * Ec) ** 2, Ec.size)
    assert np.all(np.isfinite(Zp)) and np.all(Sp >= 0)


def test_options_validate():
    assert twin.TwinQuadrature(n_theta=16).n_theta == 16
    with pytest.raises(ValidationError):
        twin.TwinQuadrature(n_theta=1)
    with pytest.raises(ValidationError):
        twin.TwinQuadrature(bogus=3)


@pytest.mark.parametrize("alpha", [0.05, 0.3, 0.5])
def test_incomplete_pair_matches_brute_force(alpha):
    rng = np.random.default_rng(int(alpha * 100))
    for snr, cen in [(0.5, False), (5.0, True), (30.0, False)]:
        y, C, W, Ec, sa, cc = _pair(rng, alpha, snr, cen, False)
        L, c = twin.incomplete_pair_posterior(y[:1], np.sqrt(C[:1, 0]), W[None, 0], Ec[None], sa[None], cc[None])
        Lb, cb = twin.brute_force_pair(y[:1], C[:1, :1], W[:1], Ec, sa, cc, n=1500)
        assert abs(L[0] - Lb) < 2e-3
        assert np.abs(c[0] - cb).max() < 2e-3


def test_free_masks_are_twin_consistent():
    td, Ec, cen = _synthetic(0.2, n_pairs=100)
    r_free = np.zeros(Ec.size, bool)
    r_free[::7] = True
    pm, _, _ = twin.twin_free_masks(td, r_free)
    assert np.array_equal(pm, r_free[td.i] | r_free[td.j])


def test_target_gradient_matches_finite_differences():
    """d target / d F_model (d/dRe + i d/dIm) against central differences, with incomplete
    pairs, singles and a free set; unmeasured mates must carry gradient too."""
    td, Ec, cen = _synthetic(0.3, n_pairs=60, seed=3)
    td = twin.simulate_twinned(*_pieces(td, Ec), 0.3, seed=3, drop_fraction=0.4)
    rng = np.random.default_rng(0)
    n = Ec.size
    scale = rng.uniform(0.5, 2.0, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    F = Ec * np.sqrt(scale) * np.exp(1j * phi)
    sA = np.full(n, 0.8)
    cen = rng.random(n) < 0.15
    r_free = rng.random(n) < 0.1
    q = twin.TwinQuadrature(n_theta=64, n_u=48)
    t = twin.twin_target(td, F, scale, sA, cen, r_free, q)
    assert td.k.size > 0 and np.abs(t.d_target_d_f_model[td.km]).max() > 0
    pick = np.concatenate([td.i[:3], td.j[:3], td.k[:3], td.km[:3], td.single[:2]])
    h = 1e-5
    for m in pick:
        for unit in (1.0, 1j):
            Fp, Fm = F.copy(), F.copy()
            Fp[m] += h * unit
            Fm[m] -= h * unit
            fd = (twin.twin_target(td, Fp, scale, sA, cen, r_free, q).value
                  - twin.twin_target(td, Fm, scale, sA, cen, r_free, q).value) / (2 * h)
            an = t.d_target_d_f_model[m].real if unit == 1.0 else t.d_target_d_f_model[m].imag
            assert abs(fd - an) < 1e-4 * max(1.0, abs(an)) + 1e-6, (m, unit, fd, an)


def _pieces(td, Ec):
    """Untwinned (Z, sZ, scale, mate) behind ``_synthetic`` (same seed, same draws)."""
    rng = np.random.default_rng(3)
    n = Ec.size
    Ec2 = np.sqrt(rng.exponential(1, n))
    v = 1 - 0.8**2
    J = (0.8 * Ec2 + np.sqrt(v / 2) * rng.standard_normal(n)) ** 2 + v / 2 * rng.standard_normal(n) ** 2
    sZ = np.full(n, 0.15)
    return J + sZ * rng.standard_normal(n), sZ, np.ones(n), np.arange(n) ^ 1


def test_incomplete_class_in_coefficients_and_response():
    td, Ec, cen = _synthetic(0.3, n_pairs=600, seed=2)
    td = twin.simulate_twinned(*_pieces(td, Ec), 0.3, seed=2, drop_fraction=0.3)
    shell = np.zeros(Ec.size, np.int64)
    q = twin.TwinQuadrature(n_theta=24, n_u=20)
    tc = twin.twin_map_coefficients(td, Ec, cen, shell, 1, n_draws=2, q=q, sigma_a_shell=np.array([0.8]))
    assert np.isfinite(tc.stein[td.k]).all() and np.isfinite(tc.stein[td.km]).all()
    # measured member informed, unmeasured member mostly prior: smaller response
    R = tc.response.R_inc[0]
    assert R[0, 0] > R[1, 1] > 0
    assert td.observed.sum() == Ec.size - td.k.size
