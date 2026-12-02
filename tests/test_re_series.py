"""Random-effects series with automatic relevance on simulated ground-state crystals."""

from __future__ import annotations

import numpy as np
import pytest

from phridge.contrib.intensity_ll.re_series import REOptions, fit_re_series, heldout_loglik_re

from tests.test_low_rank_series import _simulate


def test_options_reject_unknown():
    with pytest.raises(Exception):
        REOptions(bogus=1)


def test_ard_keeps_planted_rank():
    d, A_true = _simulate(K=2, seed=5, n_cryst=16)
    f = fit_re_series(**d, K=5, options=REOptions(n_outer=8, n_inner=2))
    ex = f.explained()
    frac = ex / ex.sum()
    assert frac[:2].sum() > 0.8, frac                     # planted terms dominate
    # planted crystal subspace recovered by the two leading coefficient columns
    Q, _ = np.linalg.qr(f.A[:, :2] - f.A[:, :2].mean(0))
    cos = np.linalg.svd(Q.T @ A_true, compute_uv=False)
    assert cos.min() > 0.95, cos
    rng = np.random.default_rng(0)
    held = (rng.random(d["obs"].shape) < 0.1) & d["obs"]
    held[:, 0] = False
    g = fit_re_series(**d, K=5, mask=~held, options=REOptions(n_outer=4, n_inner=2))
    assert np.isfinite(heldout_loglik_re(g, d["Zo"], d["sZ"], d["obs"], d["cen"], d["shell"], held)).all()
