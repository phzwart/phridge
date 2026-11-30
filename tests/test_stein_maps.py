"""Stein response and Stein-corrected maps for the intensity posterior."""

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

from phridge.contrib.intensity_ll.maps import IntensityMapOptions, posterior_moments
from phridge.contrib.intensity_ll.stein import _draw_data, equal_count_shells, stein_response


@pytest.fixture(autouse=True)
def _isolate_warm_cache():
    from phridge.contrib.intensity_ll import mli

    saved = dict(mli._WARM)
    yield
    mli._WARM.clear()
    mli._WARM.update(saved)


def test_stein_response_leaves_warm_cache_untouched():
    from phridge.contrib.intensity_ll import mli

    Ec, a, z, cen = _params(500, 0.8, 0.1, False)
    posterior_moments(Ec, a, Ec**2, z, cen)
    before = {k: v["E0"].clone() for k, v in mli._WARM.items()}
    stein_response(Ec, a, z, cen, np.zeros(500, dtype=int), n_draws=2)
    assert before.keys() == mli._WARM.keys()
    for k, e0 in before.items():
        assert torch.equal(e0, mli._WARM[k]["E0"])


def _wilson_ec(n: int, centric: bool, rng: np.random.Generator) -> np.ndarray:
    if centric:
        return np.abs(rng.normal(size=n))
    return np.abs(rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2)


def _params(n, sA, sZ, centric, seed=0):
    rng = np.random.default_rng(seed)
    Ec = torch.as_tensor(_wilson_ec(n, centric, rng))
    return (
        Ec,
        torch.full_like(Ec, sA),
        torch.full_like(Ec, sZ),
        torch.full(Ec.shape, centric, dtype=torch.bool),
    )


def test_equal_count_shells():
    key = np.random.default_rng(1).random(1000)
    s = equal_count_shells(key, 10)
    assert s.min() == 0 and s.max() == 9
    assert np.all(np.bincount(s) == 100)
    assert np.all(np.diff(s[np.argsort(key)]) >= 0)


@pytest.mark.parametrize("centric,lo,hi", [(False, 0.47, 0.53), (True, 0.96, 1.02)])
def test_strong_data_limit(centric, lo, hi):
    """Error-free, noise-free limit: R -> 1/2 acentric, 1 centric (Main 1979)."""
    Ec, sA, sZ, cen = _params(4000, 0.999, 1e-4, centric)
    r = stein_response(Ec, sA, sZ, cen, np.zeros(4000, dtype=int), n_draws=4)
    R = r.table[0]["R_centric" if centric else "R_acentric"]
    assert lo < R < hi


def test_response_falls_with_noise_and_model_error():
    vals = {}
    for sA, sZ in [(0.95, 0.01), (0.95, 1.0), (0.5, 0.01)]:
        Ec, a, z, cen = _params(3000, sA, sZ, False)
        vals[(sA, sZ)] = stein_response(Ec, a, z, cen, np.zeros(3000, dtype=int)).table[0]["R_acentric"]
    assert vals[(0.95, 1.0)] < vals[(0.95, 0.01)]
    assert vals[(0.5, 0.01)] < vals[(0.95, 0.01)]


@pytest.mark.parametrize("sA,sZ", [(0.9, 0.05), (0.6, 0.3), (0.8, 1.0)])
def test_corrected_difference_is_unbiased_on_independent_draws(sA, sZ):
    """E[(c/R) Re Delta] = E|Delta|^2: the corrected coefficient returns deviations at full size."""
    n = 6000
    Ec, a, z, cen = _params(n, sA, sZ, False)
    R = stein_response(Ec, a, z, cen, np.zeros(n, dtype=int), n_draws=4, seed=0).table[0]["R_acentric"]
    gen = torch.Generator().manual_seed(12345)
    num = den = 0.0
    for _ in range(4):
        re, Zo = _draw_data(Ec, a, z, cen, None, gen)
        c = posterior_moments(Ec, a, Zo, z, cen).Em_mean - a * Ec
        num += float((c / R * re).sum())
        den += float((1 - a**2).sum())
    assert num / den == pytest.approx(1.0, abs=0.06)


def test_student_t_noise_runs():
    Ec, a, z, cen = _params(1500, 0.85, 0.2, False)
    r = stein_response(Ec, a, z, cen, np.zeros(1500, dtype=int), nu=6.0, n_draws=2)
    assert 0.0 < r.table[0]["R_acentric"] < 0.5


def test_small_centric_class_is_pooled():
    rng = np.random.default_rng(3)
    n = 2000
    cen = torch.as_tensor(rng.random(n) < 0.03)
    Ec = torch.as_tensor(np.abs(rng.normal(size=n)))
    shell = equal_count_shells(rng.random(n), 4)
    r = stein_response(Ec, torch.full_like(Ec, 0.9), torch.full_like(Ec, 0.05), cen, shell, min_count=50)
    assert all(row["centric_pooled"] for row in r.table)
    assert torch.isfinite(r.response).all()


def test_gm_noise_option_validates():
    assert IntensityMapOptions.model_validate({"gm_noise": "residual"}).gm_noise == "residual"
    with pytest.raises(ValidationError):
        IntensityMapOptions.model_validate({"gm_noise": "both"})


def test_options_validate():
    opts = IntensityMapOptions.model_validate({"stein_shells": 10, "stein_draws": 2})
    assert opts.stein and opts.stein_shells == 10
    with pytest.raises(ValidationError):
        IntensityMapOptions.model_validate({"stein_shells": 0})
    with pytest.raises(ValidationError):
        IntensityMapOptions.model_validate({"stein_min_response": 0.0})


def test_map_set_carries_stein_coefficients():
    from phridge.contrib.intensity_ll.maps import intensity_map_coefficients
    from phridge.contrib.intensity_ll.target import IntensityLogLikelihood
    from phridge.sfcalc.targets import Observations

    rng = np.random.default_rng(7)
    n = 3000
    sW, sA = 100.0, 0.85
    ec = _wilson_ec(n, False, rng)
    phase = np.exp(2j * np.pi * rng.random(n))
    fc = np.sqrt(sW) * ec * phase
    true = sA * fc + np.sqrt(sW * (1 - sA**2) / 2) * (rng.normal(size=n) + 1j * rng.normal(size=n))
    sig = 0.05 * sW * np.ones(n)
    io = np.abs(true) ** 2 + sig * rng.normal(size=n)
    d = 1.0 / np.sqrt(rng.random(n) * 0.25 + 0.01)
    obs = Observations.from_numpy(
        data=io, sigmas=sig, epsilon=np.ones(n), centric=np.zeros(n, bool),
        alpha=np.full(n, sA), beta=np.full(n, sW), r_free=np.zeros(n, bool),
    )
    ms = intensity_map_coefficients(
        IntensityLogLikelihood(), torch.as_tensor(fc), obs, IntensityMapOptions(stein_shells=5), d_spacings=d
    )
    assert ms.stein_full is not None and ms.stein_difference is not None
    R = ms.stein_response
    assert np.all((R > 0.3) & (R < 0.5))
    np.testing.assert_allclose(ms.stein_difference, ms.difference / R, rtol=1e-10)
    np.testing.assert_allclose(ms.stein_full, sA * fc + ms.stein_difference, rtol=1e-8)
    # corrected difference regresses on the true deviation with unit slope (prior-averaged)
    delta = (true - sA * fc) * np.conj(phase)
    slope = np.sum(ms.stein_difference * np.conj(phase) * delta.real).real / np.sum(np.abs(delta) ** 2)
    assert slope == pytest.approx(1.0, abs=0.1)
    assert len(ms.stats["stein_shells"]) == 5
    assert ms.stats["stein_shell_basis"] == "d_star_sq"
    # the noise-to-prior basis is available on request
    ms_s = intensity_map_coefficients(
        IntensityLogLikelihood(), torch.as_tensor(fc), obs,
        IntensityMapOptions(stein_shells=5, stein_basis="snr"), d_spacings=d,
    )
    assert ms_s.stats["stein_shell_basis"] == "noise_to_prior"
    assert np.all(np.isfinite(ms_s.stein_response))
    with pytest.raises(Exception):
        IntensityMapOptions(stein_basis="direction")


def _synthetic_obs(n=4000, sA=0.85, sW=100.0, seed=7, noise_spread=True):
    from phridge.sfcalc.targets import Observations

    rng = np.random.default_rng(seed)
    ec = _wilson_ec(n, False, rng)
    phase = np.exp(2j * np.pi * rng.random(n))
    fc = np.sqrt(sW) * ec * phase
    true = sA * fc + np.sqrt(sW * (1 - sA**2) / 2) * (rng.normal(size=n) + 1j * rng.normal(size=n))
    # heteroscedastic noise, as in real data: weights should matter
    sig = sW * (0.03 * np.exp(rng.normal(size=n) * (1.0 if noise_spread else 0.0)))
    io = np.abs(true) ** 2 + sig * rng.normal(size=n)
    d = 1.0 / np.sqrt(rng.random(n) * 0.25 + 0.01)
    obs = Observations.from_numpy(
        data=io, sigmas=sig, epsilon=np.ones(n), centric=np.zeros(n, bool),
        alpha=np.full(n, sA), beta=np.full(n, sW), r_free=np.zeros(n, bool),
    )
    return obs, fc, true, phase, d


def test_gauss_markov_slope_matches_stein_response():
    from phridge.contrib.intensity_ll.stein import gauss_markov_weights

    Ec, a, z, cen = _params(6000, 0.9, 0.05, False)
    shell = np.zeros(6000, dtype=int)
    R = stein_response(Ec, a, z, cen, shell, n_draws=4).table[0]["R_acentric"]
    gm = gauss_markov_weights(Ec, a, z, cen, shell, n_draws=4, cells=dict(n_ec=1, n_sz=1))
    assert float(gm.beta[0]) == pytest.approx(2 * R, rel=0.05)
    assert float(gm.noise[0]) > 0


@pytest.mark.parametrize("gm_noise", ["measurement", "residual"])
def test_gauss_markov_coefficients_unbiased_and_no_worse(gm_noise):
    """Template-weighted slope on the true deviation is 1; predicted noise no worse than Stein."""
    from phridge.contrib.intensity_ll.maps import intensity_map_coefficients
    from phridge.contrib.intensity_ll.target import IntensityLogLikelihood

    obs, fc, true, phase, d = _synthetic_obs()
    ms = intensity_map_coefficients(
        IntensityLogLikelihood(), torch.as_tensor(fc), obs,
        IntensityMapOptions(stein_shells=1, gm_noise=gm_noise), d_spacings=d,
    )
    assert ms.gm_difference is not None and ms.template is not None
    f = ms.template
    delta = true - 0.85 * fc
    slope = np.sum((ms.gm_difference * np.conj(f * delta)).real) / np.sum(np.abs(f * delta) ** 2)
    assert slope == pytest.approx(1.0, abs=0.12)
    assert ms.stats["gm_predicted_contrast_gain"] >= 1.0
    assert all(row["source"] == "cell" for row in ms.stats["gm_cells"])
    np.testing.assert_allclose(ms.gm_full, f * 0.85 * fc + ms.gm_difference, rtol=1e-8)


def test_data_based_response_matches_simulation_when_well_specified():
    """Tower property and second-order Tweedie: E[c^2]/a and a E[curv]/(4 sA^2) equal the simulated R."""
    from phridge.contrib.intensity_ll.maps import intensity_map_coefficients
    from phridge.contrib.intensity_ll.target import IntensityLogLikelihood

    obs, fc, true, phase, d = _synthetic_obs(n=12000)
    ms = intensity_map_coefficients(
        IntensityLogLikelihood(), torch.as_tensor(fc), obs,
        IntensityMapOptions(stein_shells=1, gauss_markov=False), d_spacings=d,
    )
    row = ms.stats["stein_shells"][0]
    assert row["R_score_acentric"] == pytest.approx(row["R_acentric"], abs=4 * row["se_score_acentric"] + 0.01)
    assert row["R_curv_acentric"] == pytest.approx(row["R_acentric"], abs=4 * row["se_curv_acentric"] + 0.01)
