"""Partial-occupancy site detection against the ground-state series (docs/low_rank_series.md, Section 12).

A crystal held out of the series fit gets its own (D, beta, a) at q = 0. The bound state at a site
enters as a complex offset q * delta_h in the model-phase frame:

    E_nh ~ CN(D_s (x_nh + q delta_h) e^{i phi_c}, beta_s),

and the profile log likelihood L(q) integrates the shared quantities over their posterior,
x_nh ~ N(c_n . theta_hat_h, c_n^T Cov_h c_n), by Gauss-Hermite quadrature.
"""

from __future__ import annotations

import numpy as np

from phridge.contrib.intensity_ll.low_rank_series import Cells, SeriesFit, cell_loglik


def crystal_prior(fit: SeriesFit, a: np.ndarray, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mean and sd of x_nh for a crystal with series coefficients ``a`` (posterior of the shared quantities)."""
    th = fit.theta()
    cov = fit.cov
    if rows is not None:
        th, cov = th[rows], cov[rows]
    c = np.concatenate([[1.0], np.asarray(a, np.float64)])[: th.shape[1]]
    m = th @ c
    s = np.sqrt(np.maximum(np.einsum("j,ijk,k->i", c, cov, c), 1e-12))
    return m, s


def site_profile(fit: SeriesFit, Zo_n: np.ndarray, sZ_n: np.ndarray, obs_n: np.ndarray, cen: np.ndarray,
                 shell: np.ndarray, D_s: np.ndarray, beta_s: np.ndarray, a: np.ndarray, delta: np.ndarray,
                 q_grid: np.ndarray, n_gh: int = 9) -> np.ndarray:
    """Profile log likelihood sum_h log int exp l(x + q delta_h) N(x; m_h, s_h^2) dx for each q in ``q_grid``."""
    r = np.nonzero(obs_n)[0]
    m, s = crystal_prior(fit, a, r)
    cells = Cells(r, np.zeros(len(r), int), Zo_n[r].astype(np.float64), np.maximum(sZ_n[r], 1e-6),
                  cen[r].astype(bool), shell[r], np.array([0]), np.arange(len(r)), np.array([0]), 1, 1)
    D = np.asarray(D_s)[shell[r]]
    b = np.asarray(beta_s)[shell[r]]
    u, w = np.polynomial.hermite.hermgauss(n_gh)
    d = delta[r]
    out = np.empty(len(q_grid))
    for i, q in enumerate(q_grid):
        sc = (D, b, q * d.real, q * d.imag)
        L = np.stack([cell_loglik(m + np.sqrt(2) * s * ui, sc, cells) for ui in u], 1)
        mx = L.max(1, keepdims=True)
        out[i] = float(np.sum(np.log(np.sum(np.exp(L - mx) * w, 1) / np.sqrt(np.pi)) + mx[:, 0]))
    return out


def likelihood_ratio(profile: np.ndarray, q_grid: np.ndarray) -> tuple[float, float]:
    """(2 (max_q L - L(0)), q_hat) for a profile on a grid that starts at q = 0."""
    i = int(np.argmax(profile))
    return float(2 * (profile[i] - profile[0])), float(q_grid[i])
