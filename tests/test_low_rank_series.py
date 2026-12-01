"""Low-rank series on simulated ground-state crystals: recovery of the planted subspace and rank."""

from __future__ import annotations

import numpy as np
import pytest

from phridge.contrib.intensity_ll.low_rank_series import (SeriesFit, SeriesOptions, fit_series, heldout_loglik,
                                                          tweedie_stein)


def _simulate(n_refl=1200, n_cryst=12, K=2, seed=1):
    rng = np.random.default_rng(seed)
    shell = np.repeat(np.arange(3), n_refl // 3)
    cen = np.zeros(n_refl, bool)
    ec = np.sqrt(rng.exponential(1.0, n_refl))
    sigma_g = np.full(3, 0.95)
    z = sigma_g[shell] * ec + rng.normal(0, np.sqrt(0.5 * (1 - 0.95**2)), n_refl)
    A = rng.standard_normal((n_cryst, K))
    A -= A.mean(0)
    A, _ = np.linalg.qr(A)
    T = rng.normal(0, 1.0, (n_refl, K)) * np.array([0.6, 0.35][:K])
    x = z[:, None] + T @ A.T
    rho = 0.985
    E = rho * x + np.sqrt((1 - rho**2) / 2) * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
    sZ = 0.03 + 0.03 * np.abs(E) ** 2
    Zo = np.abs(E) ** 2 + sZ * rng.standard_normal(x.shape)
    obs = rng.random(x.shape) > 0.05
    obs[:, 0] = True
    return dict(Zo=Zo, sZ=sZ, obs=obs, cen=cen, shell=shell, ec=ec, sigma_g=sigma_g,
                rho0=np.full((3, n_cryst), 0.98)), A


def test_options_reject_unknown():
    with pytest.raises(Exception):
        SeriesOptions(bogus=1)


def test_recovers_planted_subspace_and_rank():
    d, A_true = _simulate()
    rng = np.random.default_rng(5)
    held = (rng.random(d["obs"].shape) < 0.15) & d["obs"]
    held[:, 0] = False
    opts = SeriesOptions(n_outer=3, n_inner=3)
    ll = {}
    for K in (0, 1, 2, 3):
        f = fit_series(**d, K=K, mask=~held, options=opts)
        ll[K] = heldout_loglik(f, d["Zo"], d["sZ"], d["obs"], d["cen"], d["shell"], held).mean()
    assert ll[1] > ll[0] and ll[2] > ll[1] + 0.01
    assert ll[3] < ll[2] + 0.01
    f = fit_series(**d, K=2, options=opts)
    assert isinstance(f, SeriesFit)
    assert np.allclose(f.A.T @ f.A, np.eye(2), atol=1e-8) and np.allclose(f.A.sum(0), 0, atol=1e-8)
    cos = np.linalg.svd(f.A.T @ A_true, compute_uv=False)
    assert cos.min() > 0.95
    tw, st = tweedie_stein(f, d["Zo"], d["sZ"], d["obs"], d["cen"], d["shell"])
    assert tw.shape == st.shape == (len(d["ec"]), 3)
    # Stein removes shrinkage: larger spread than Tweedie on the series coordinates
    assert np.std(st[:, 1]) > np.std(tw[:, 1])


def test_free_scale_absorbs_crystal_scale():
    """Per-crystal amplitude scales are a nuisance: untied D takes them, the series stays on the planted terms."""
    d, A_true = _simulate(K=1, seed=3)
    rng = np.random.default_rng(7)
    Dn = np.exp(rng.normal(0, 0.06, d["Zo"].shape[1]))
    d["Zo"] = d["Zo"] * Dn**2
    d["sZ"] = d["sZ"] * Dn**2
    opts = SeriesOptions(n_outer=4, n_inner=3, free_scale=True)
    f = fit_series(**d, K=1, options=opts)
    cos = abs(float(f.A[:, 0] @ A_true[:, 0]))
    assert cos > 0.95
    ratio = f.D.mean(0) / np.exp(np.log(Dn).mean())
    assert np.corrcoef(ratio, Dn)[0, 1] > 0.9


def test_free_crystal_gains_from_series():
    from phridge.contrib.intensity_ll.low_rank_series import free_crystal_loglik

    d, _ = _simulate(K=2, seed=11, n_cryst=14)
    held = 13
    keep = np.arange(d["obs"].shape[1]) != held
    dt = dict(d, Zo=d["Zo"][:, keep], sZ=d["sZ"][:, keep], obs=d["obs"][:, keep], rho0=d["rho0"][:, keep])
    opts = SeriesOptions(n_outer=3, n_inner=3)
    rng = np.random.default_rng(2)
    half = rng.random(len(d["ec"])) < 0.5
    g = {}
    for K in (0, 2):
        f = fit_series(**dt, K=K, options=opts)
        r = free_crystal_loglik(f, d["Zo"][:, held], d["sZ"][:, held], d["obs"][:, held], d["cen"], d["shell"],
                                half, ~half)
        g[K] = r["eval_mean"]
    assert g[2] > g[0] + 0.02


def test_explicit_terms_recovered():
    """Per-crystal bulk solvent, model contrast and anisotropy as explicit terms; the series stays on the planted term."""
    from phridge.contrib.intensity_ll.low_rank_series import Explicit, init_nuisance

    rng = np.random.default_rng(21)
    nr, nc, K = 1500, 12, 1
    shell = np.repeat(np.arange(3), nr // 3)
    s2 = np.sort(rng.uniform(0.002, 0.2, nr))
    cen = np.zeros(nr, bool)
    ec = np.sqrt(rng.exponential(1.0, nr))
    m = (rng.standard_normal(nr) + 1j * rng.standard_normal(nr)) * 0.6 * np.exp(-30 * s2)
    q = s2 * rng.uniform(-1, 1, nr)
    g = -0.25 * s2 * 20 * (0.5 * ec + 0.8 * (rng.standard_normal(nr) + 1j * rng.standard_normal(nr)))
    ex = Explicit(ec, m.real, m.imag, s2, q, g.real, g.imag)
    z = 0.95 * ec + rng.normal(0, np.sqrt(0.5 * (1 - 0.95**2)), nr)
    A = rng.standard_normal((nc, K))
    A -= A.mean(0)
    A, _ = np.linalg.qr(A)
    T = rng.normal(0, 0.5, (nr, K))
    ksol = rng.uniform(0.2, 0.5, nc)
    alpha = rng.normal(0, 0.06, nc)
    alpha -= alpha.mean()
    ban = rng.normal(0, 3.0, nc)
    gam = rng.normal(0, 0.15, nc)
    gam -= gam.mean()
    x = z[:, None] + T @ A.T
    u = alpha[None, :] * ec[:, None] + (ksol - ksol.mean())[None, :] * np.exp(-0.25 * 40 * s2)[:, None] * m[:, None] \
        + gam[None, :] * g[:, None]
    D = 0.99 * np.exp(-0.25 * ban[None, :] * q[:, None])
    beta = 0.01
    E = D * (x + u) + np.sqrt(beta / 2) * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
    sZ = 0.03 + 0.03 * np.abs(E) ** 2
    Zo = np.abs(E) ** 2 + sZ * rng.standard_normal(x.shape)
    obs = np.ones(x.shape, bool)
    nu0 = init_nuisance(3, nc, np.full((3, nc), 0.98), np.full(nc, 0.35), np.full(nc, 40.0))
    f = fit_series(Zo, sZ, obs, cen, shell, ec, np.full(3, 0.95), np.full((3, nc), 0.98), K,
                   options=SeriesOptions(n_outer=4, n_inner=3), explicit=ex, nu0=nu0)
    assert abs(float(f.A[:, 0] @ A[:, 0])) > 0.95
    assert np.corrcoef(f.nu["ksol"], ksol)[0, 1] > 0.8
    # alpha is weakly identified next to a free D per shell (it differs from a rescaling of x only through the
    # model-error part), so it is a nuisance and not checked here
    assert np.corrcoef(f.nu["baniso"], ban)[0, 1] > 0.8
    assert np.corrcoef(f.nu["gamma"], gam)[0, 1] > 0.8
