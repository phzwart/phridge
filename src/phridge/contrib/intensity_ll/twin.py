"""Map coefficients for merohedrally twinned intensities: pair likelihood, Tweedie, 2x2 Stein.

Observation model (normalized units, as in ``mli.normalize``). A twin pair (h, h') has
true normalized intensities J = (J1, J2) = (|E_h|^2, |E_h'|^2) and is observed as

    y = W J + noise,   noise ~ N(0, C),

with W = [[1-a, a w], [a / w, 1-a]] for twin fraction a and w = (eps Sigma)_h' / (eps Sigma)_h
(w = 1 for mates in the same shell). C is a full 2x2 covariance; independent errors give a
diagonal C, while twinning that is simulated from measured data gives W diag(s^2) W^T.

Each mate has its own sigma_A prior, E_j ~ CN(sigma_A Ec_j, 1 - sigma_A^2) (real normal for
centrics), so J_j is a scaled noncentral chi-square with 2 (acentric) or 1 (centric) degrees
of freedom. The marginal pair likelihood is a two-dimensional integral over (J1, J2).

Quadrature. Polar coordinates in the amplitudes, A1 = r cos(t), A2 = r sin(t), u = r^2, so
J1 = u cos^2 t, J2 = u sin^2 t and dJ1 dJ2 = 2 sqrt(J1 J2) du dt. The quarter arc t in
[0, pi/2] has hard ends; the sqrt(J1 J2) factor cancels the centric 1/sqrt(J) prior
singularity, so the integrand is bounded everywhere. Given t, the forward model is
linear in u (W J = u w(t)), so the likelihood in u is an exact Gaussian with known centre
and width: Gauss–Legendre nodes are placed on that window, clipped to [0, u_cap]. The t
window comes from a dense profile scan (no special functions) keeping every angle within
``k_profile`` nats of the best one, padded by a grid step; Gauss–Legendre nodes follow.
Weak data or a twin fraction near 1/2 give the full arc. No Laplace step: node counts are
set generously and checked against brute-force quadrature (``brute_force_pair``).

Coefficients. The Tweedie coefficient for each mate is the posterior mean of the model-
phase component minus its prior mean, c_j = E[m_j(J_j) | y] - sigma_A Ec_j, with
m(J) = sqrt(J) I1(z)/I0(z), z = 2 sigma_A Ec sqrt(J)/(1 - sigma_A^2) (acentric) or
sqrt(J) tanh(z/2) (centric); this is the Fisher identity, the posterior average of the
complete-data score. The Stein response is a 2x2 matrix per shell,
R_jk = E[c_j Re Delta_k] / v_k, estimated by simulation from the same prior and noise
model; unbiased coefficients are R^{-1} c. With a = 0 this reduces to the single-crystal
response (1/2 acentric, 1 centric). As a -> 1/2 the difference eigenvalue of R goes to zero:
the data stop separating the mates, and the coefficient variance along that direction
grows (an eigenvalue floor keeps the inverse finite and is reported).

Self-twinned reflections (h' equivalent to h) are untwinned (y = J); they get the 1-D
version of the same quadrature and a scalar response.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field
from scipy.special import i0e, i1e, logsumexp

LOG2PI = float(np.log(2 * np.pi))


class TwinQuadrature(BaseModel):
    """Node counts and windows for the polar pair quadrature."""

    model_config = {"extra": "forbid"}

    n_theta: int = Field(default=48, ge=4, description="Gauss–Legendre nodes on the angular window.")
    n_u: int = Field(default=40, ge=4, description="Gauss–Legendre nodes on the radial window (per angle).")
    n_scan: int = Field(default=721, ge=32, description="Dense angular profile scan points.")
    k_profile: float = Field(default=40.0, gt=0, description="Nats below the profile maximum kept in the window.")
    k_sd: float = Field(default=9.0, gt=0, description="Radial half-width in likelihood standard deviations.")
    n_single: int = Field(default=96, ge=4, description="Nodes for self-twinned (1-D) reflections.")
    batch: int = Field(default=2048, ge=1, description="Pairs per vectorised batch (memory).")


# ---------------------------------------------------------------- prior pieces
def _log_g(J: np.ndarray, Ec: np.ndarray, sA: np.ndarray, cen: np.ndarray) -> np.ndarray:
    """log [p(J | Ec, sigma_A) sqrt(J)]: prior density times the polar Jacobian factor."""
    v = 1.0 - sA**2
    mu = sA * Ec
    sJ = np.sqrt(np.maximum(J, 0.0))
    with np.errstate(divide="ignore"):
        za = 2 * mu * sJ / v
        acen = -np.log(v) - (J + mu**2) / v + np.log(i0e(za)) + za + 0.5 * np.log(np.maximum(J, 1e-300))
        zc = mu * sJ / v
        # log cosh(z) = z + log1p(exp(-2z)) - log 2
        cen_ = -0.5 * np.log(2 * np.pi * v) - (J + mu**2) / (2 * v) + zc + np.log1p(np.exp(-2 * zc)) - np.log(2)
    return np.where(cen, cen_, acen)


def _m_of_J(J: np.ndarray, Ec: np.ndarray, sA: np.ndarray, cen: np.ndarray) -> np.ndarray:
    """E[Re(E e^{-i phi_c}) | |E|^2 = J, prior]: the model-phase component given the amplitude."""
    v = 1.0 - sA**2
    mu = sA * Ec
    sJ = np.sqrt(np.maximum(J, 0.0))
    za = 2 * mu * sJ / v
    return np.where(cen, sJ * np.tanh(mu * sJ / v), sJ * i1e(za) / np.maximum(i0e(za), 1e-300))


# ---------------------------------------------------------------- pair quadrature
def _gl(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    return x, w


def _windowed_nodes(lo: np.ndarray, hi: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = _gl(n)
    half = 0.5 * (hi - lo)[..., None]
    return (0.5 * (hi + lo))[..., None] + half * x, half * w


def _pair_batch(y, C, W, Ec, sA, cen, q: TwinQuadrature):
    N, m_obs = y.shape
    # ridge: twinning simulated from measured data at alpha = 1/2 gives a rank-one C
    C = C + 1e-6 * np.trace(C, axis1=1, axis2=2)[:, None, None] * np.eye(m_obs)
    Ci = np.linalg.inv(C)                                        # (N,2,2)
    logdet = np.log(np.linalg.det(C))
    u_cap = 2.0 * (sA[:, 0] * Ec[:, 0] + sA[:, 1] * Ec[:, 1]) ** 2 + 60.0

    # -- angular window from the profile likelihood (Gaussian in u, maximised over u >= 0)
    ts = np.linspace(0.0, np.pi / 2, q.n_scan)
    c2, s2 = np.cos(ts) ** 2, np.sin(ts) ** 2
    wt = W[:, :, 0, None] * c2 + W[:, :, 1, None] * s2           # (N,2,S): W J = u * wt
    P = np.einsum("nis,nij,njs->ns", wt, Ci, wt)
    b = np.einsum("nis,nij,nj->ns", wt, Ci, y)
    uhat = np.clip(b / P, 0.0, u_cap[:, None])
    prof = 2 * uhat * b - uhat**2 * P                              # -2 * (relative neg. log lik)
    prof = 0.5 * (prof - prof.max(axis=1, keepdims=True))
    keep = prof > -q.k_profile
    step = ts[1] - ts[0]
    idx = np.arange(q.n_scan)
    first = np.where(keep, idx, q.n_scan).min(axis=1)
    last = np.where(keep, idx, -1).max(axis=1)
    t_lo = np.clip(ts[first] - 2 * step, 0.0, np.pi / 2)
    t_hi = np.clip(ts[last] + 2 * step, 0.0, np.pi / 2)

    t, wt_t = _windowed_nodes(t_lo, t_hi, q.n_theta)              # (N,T)
    c2, s2 = np.cos(t) ** 2, np.sin(t) ** 2
    wv = W[:, :, 0, None] * c2[:, None, :] + W[:, :, 1, None] * s2[:, None, :]   # (N,2,T)
    P = np.einsum("nit,nij,njt->nt", wv, Ci, wv)
    b = np.einsum("nit,nij,nj->nt", wv, Ci, y)
    mu_u, sd_u = b / P, 1.0 / np.sqrt(P)
    lo = np.clip(mu_u - q.k_sd * sd_u, 0.0, u_cap[:, None])
    hi = np.clip(mu_u + q.k_sd * sd_u, 0.0, u_cap[:, None])
    hi = np.maximum(hi, lo + 1e-9)
    u, wt_u = _windowed_nodes(lo, hi, q.n_u)                      # (N,T,U)

    J1 = u * c2[:, :, None]
    J2 = u * s2[:, :, None]
    yQy = np.einsum("ni,nij,nj->n", y, Ci, y)
    # Gaussian log-likelihood written through (P, b): -(1/2)(yQy - 2 u b + u^2 P)
    ll = (-0.5 * m_obs * LOG2PI - 0.5 * logdet)[:, None, None] - 0.5 * (yQy[:, None, None] - 2 * u * b[:, :, None]
                                                         + u**2 * P[:, :, None])
    e = lambda k: Ec[:, k, None, None]  # noqa: E731
    a = lambda k: sA[:, k, None, None]  # noqa: E731
    cc = lambda k: cen[:, k, None, None]  # noqa: E731
    lp = (np.log(2.0) + _log_g(J1, e(0), a(0), cc(0)) + _log_g(J2, e(1), a(1), cc(1)))
    logw = ll + lp + np.log(wt_u) + np.log(wt_t)[:, :, None]
    flat = logw.reshape(N, -1)
    logL = logsumexp(flat, axis=1)
    p = np.exp(flat - logL[:, None])
    m1 = (p * _m_of_J(J1, e(0), a(0), cc(0)).reshape(N, -1)).sum(1)
    m2 = (p * _m_of_J(J2, e(1), a(1), cc(1)).reshape(N, -1)).sum(1)
    return logL, np.stack([m1 - sA[:, 0] * Ec[:, 0], m2 - sA[:, 1] * Ec[:, 1]], axis=1)


def pair_posterior(y, C, W, Ec, sA, cen, q: Optional[TwinQuadrature] = None):
    """Pair log-likelihood (N,) and Tweedie coefficients (N,2).

    y (N,2), C (N,2,2), W (N,2,2), Ec (N,2) model amplitudes, sA (N,2), cen (N,2) bool.
    """
    q = q or TwinQuadrature()
    y, C, W, Ec, sA = (np.asarray(x, np.float64) for x in (y, C, W, Ec, sA))
    cen = np.asarray(cen, bool)
    out_l, out_c = [], []
    for i in range(0, y.shape[0], q.batch):
        s = slice(i, i + q.batch)
        l, c = _pair_batch(y[s], C[s], W[s], Ec[s], sA[s], cen[s], q)
        out_l.append(l)
        out_c.append(c)
    if not out_l:
        return np.zeros(0), np.zeros((0, 2))
    return np.concatenate(out_l), np.concatenate(out_c)


def incomplete_pair_posterior(y1, s1, w_row, Ec, sA, cen, q: Optional[TwinQuadrature] = None):
    """Twin pair with one mate unmeasured: y1 = w_row . (J1, J2) + e, e ~ N(0, s1^2).

    The unmeasured mate's intensity is a nuisance integrated over its own sigma_A prior
    (its model Fc is always available), so the likelihood is the same two-dimensional
    integral with a 1x2 forward model. Given the angle the likelihood is still Gaussian in
    u; the angular profile is flat (any split fits), so the window is the whole arc and the
    prior decides the split. Returns log L and coefficients for both mates; the second is
    the prior-plus-mixture estimate of the unmeasured reflection.
    """
    y1, s1 = np.asarray(y1, np.float64), np.asarray(s1, np.float64)
    W = np.asarray(w_row, np.float64)[:, None, :]
    return pair_posterior(y1[:, None], (s1**2)[:, None, None], W, Ec, sA, cen, q)


def single_posterior(y, s, Ec, sA, cen, q: Optional[TwinQuadrature] = None):
    """Untwinned (self-mate) log-likelihood and coefficient by 1-D quadrature in A = sqrt(J)."""
    q = q or TwinQuadrature()
    y, s, Ec, sA = (np.asarray(x, np.float64) for x in (y, s, Ec, sA))
    cen = np.asarray(cen, bool)
    u_cap = 2.0 * (sA * Ec) ** 2 + 60.0
    lo = np.sqrt(np.clip(y - q.k_sd * s, 0.0, u_cap))
    hi = np.sqrt(np.clip(y + q.k_sd * s, 0.0, u_cap))
    hi = np.maximum(hi, lo + 1e-9)
    A, wA = _windowed_nodes(lo, hi, q.n_single)
    J = A**2
    e, a, c = Ec[:, None], sA[:, None], cen[:, None]
    # dJ = 2 A dA; log_g already carries sqrt(J) = A
    logw = (-0.5 * (LOG2PI + 2 * np.log(s[:, None])) - 0.5 * ((y[:, None] - J) / s[:, None]) ** 2
            + np.log(2.0) + _log_g(J, e, a, c) + np.log(wA))
    logL = logsumexp(logw, axis=1)
    p = np.exp(logw - logL[:, None])
    return logL, (p * _m_of_J(J, e, a, c)).sum(1) - sA * Ec


def brute_force_pair(y, C, W, Ec, sA, cen, n: int = 1500, j_max: Optional[float] = None):
    """Reference: dense product trapezoid over amplitudes (A1, A2) for one pair (slow)."""
    y, C, W, Ec, sA, cen = (np.asarray(x) for x in (y, C, W, Ec, sA, cen))
    j_max = j_max or float(max(2 * (sA @ Ec) ** 2 + 60.0,
                               1.2 * (abs(y).max() + 10 * np.sqrt(C.diagonal().max())) / max(W.min(), 0.05)))
    a = np.linspace(0, np.sqrt(j_max), n)
    tw = np.full(n, a[1] - a[0])
    tw[[0, -1]] *= 0.5                                       # trapezoid; centric integrand is finite at A = 0
    A1, A2 = np.meshgrid(a, a, indexing="ij")
    J1, J2 = A1**2, A2**2
    x = np.stack([W[r, 0] * J1 + W[r, 1] * J2 for r in range(W.shape[0])], -1) - y
    C = C + 1e-6 * np.trace(C) * np.eye(C.shape[0])
    Ci = np.linalg.inv(C)
    ll = -0.5 * C.shape[0] * LOG2PI - 0.5 * np.log(np.linalg.det(C)) - 0.5 * np.einsum("...i,ij,...j->...", x, Ci, x)
    # p(J) dJ = p(J) 2 A dA  ->  log_g + log 2 per axis
    lp = _log_g(J1, Ec[0], sA[0], cen[0]) + _log_g(J2, Ec[1], sA[1], cen[1]) + 2 * np.log(2.0)
    with np.errstate(divide="ignore"):
        lw = ll + lp + np.log(tw)[:, None] + np.log(tw)[None, :]
    L = logsumexp(lw)
    p = np.exp(lw - L)
    c1 = (p * _m_of_J(J1, Ec[0], sA[0], cen[0])).sum() - sA[0] * Ec[0]
    c2 = (p * _m_of_J(J2, Ec[1], sA[1], cen[1])).sum() - sA[1] * Ec[1]
    return float(L), np.array([c1, c2])


# ---------------------------------------------------------------- twin pairing and data model
def twin_mates(miller_array, twin_law: str) -> np.ndarray:
    """Index of the twin mate for each reflection (itself if self-twinned, -1 if unmeasured)."""
    from cctbx import sgtbx

    tw = miller_array.change_basis(sgtbx.change_of_basis_op(twin_law)).map_to_asu()
    pairs = np.asarray(miller_array.match_indices(tw).pairs())
    mate = np.full(miller_array.size(), -1, dtype=np.int64)
    mate[pairs[:, 1]] = pairs[:, 0]   # tw[k] is the image of reflection k
    return mate


def twin_matrix(alpha: float, ratio: np.ndarray) -> np.ndarray:
    """W per pair; ratio = (eps Sigma)_h' / (eps Sigma)_h."""
    r = np.asarray(ratio, np.float64)
    W = np.empty((r.size, 2, 2))
    W[:, 0, 0] = 1 - alpha
    W[:, 0, 1] = alpha * r
    W[:, 1, 0] = alpha / r
    W[:, 1, 1] = 1 - alpha
    return W


@dataclass
class TwinData:
    """Pairs (i, j) in reflection indexing plus self-twinned singles, in normalized units."""

    i: np.ndarray
    j: np.ndarray
    single: np.ndarray
    y: np.ndarray          # (P,2) observed normalized intensities of the pair
    C: np.ndarray          # (P,2,2)
    W: np.ndarray          # (P,2,2)
    y_s: np.ndarray        # singles
    s_s: np.ndarray
    alpha: float
    meta: dict = field(default_factory=dict)


def pairs_from_mates(mate: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = mate.size
    idx = np.arange(n)
    single = idx[mate == idx]
    ok = (mate >= 0) & (mate != idx) & (idx < np.where(mate >= 0, mate, -1))
    i = idx[ok]
    return i, mate[i], single


def simulate_twinned(Z, sZ, scale, mate, alpha, independent_noise: bool = True, seed: int = 0) -> TwinData:
    """Twinned data from untwinned measurements.

    y = W z + e, with z the measured normalized intensities. W z alone is an invertible
    transform of the untwinned data (no information lost, algebraic detwinning exact), so
    each twinned observation also gets its own independent error e_h, of the size a twinned
    measurement would carry: var e_h = (1-a)^2 sZ_h^2 + a^2 sZ_h'^2 (in h's units). The
    likelihood uses the exact covariance C = W diag(sZ^2) W^T + diag(var e). Unpaired
    reflections (mate unmeasured) are dropped; self-twinned ones get the same extra error.
    """
    rng = np.random.default_rng(seed)
    i, j, single = pairs_from_mates(mate)
    W = twin_matrix(alpha, scale[j] / scale[i])
    z = np.stack([Z[i], Z[j]], 1)
    D = np.zeros((i.size, 2, 2))
    D[:, 0, 0], D[:, 1, 1] = sZ[i] ** 2, sZ[j] ** 2
    y = np.einsum("nij,nj->ni", W, z)
    C = W @ D @ np.transpose(W, (0, 2, 1))
    y_s, s_s = Z[single].copy(), sZ[single].copy()
    if independent_noise:
        ve = np.einsum("nij,njj->ni", W**2, D)               # (1-a)^2 s_h^2 + (a w)^2 s_h'^2, per row
        y = y + np.sqrt(ve) * rng.standard_normal(ve.shape)
        C[:, 0, 0] += ve[:, 0]
        C[:, 1, 1] += ve[:, 1]
        y_s = y_s + s_s * rng.standard_normal(s_s.shape)
        s_s = np.sqrt(2.0) * s_s
    return TwinData(i, j, single, y, C, W, y_s, s_s, alpha,
                    meta={"n_pairs": int(i.size), "n_single": int(single.size),
                          "n_dropped": int(Z.size - 2 * i.size - single.size),
                          "independent_noise": bool(independent_noise)})


# ---------------------------------------------------------------- sigma_A per shell
def twin_free_masks(td: TwinData, r_free: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Twin-consistent free set: a pair is free if either mate carries a free flag.

    A refinement against twinned data would flag whole pairs; flags inherited from an
    untwinned refinement leave the work mate of a free reflection seen by the model, so
    this set is free in one mate and slightly optimistic in the other.
    """
    r_free = np.asarray(r_free, bool)
    return r_free[td.i] | r_free[td.j], r_free[td.single]


def fit_sigma_a(td: TwinData, Ec, cen, shell, n_shells, q: Optional[TwinQuadrature] = None,
                grid: Optional[np.ndarray] = None, pair_mask: Optional[np.ndarray] = None,
                single_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """sigma_A per shell maximising the twinned (pair + single) likelihood on a logit grid.

    Mates share a shell (merohedral twins keep d), so each pair is assigned the shell of
    its first member; a parabola in logit sigma_A refines the grid maximum. ``pair_mask``
    and ``single_mask`` restrict the fit (e.g. to the free set from ``twin_free_masks``).
    """
    grid = np.asarray(grid if grid is not None else 1 / (1 + np.exp(-np.linspace(-1.0, 4.6, 23))))
    lg = np.log(grid / (1 - grid))
    pm = np.ones(td.i.size, bool) if pair_mask is None else np.asarray(pair_mask, bool)
    sm = np.ones(td.single.size, bool) if single_mask is None else np.asarray(single_mask, bool)
    ii, jj, ss = td.i[pm], td.j[pm], td.single[sm]
    sh_p, sh_s = shell[ii], shell[ss]
    E2, C2 = np.stack([Ec[ii], Ec[jj]], 1), np.stack([cen[ii], cen[jj]], 1)
    tot = np.zeros((n_shells, grid.size))
    for g, sa in enumerate(grid):
        lp, _ = pair_posterior(td.y[pm], td.C[pm], td.W[pm], E2, np.full_like(E2, sa), C2, q)
        ls, _ = single_posterior(td.y_s[sm], td.s_s[sm], Ec[ss], np.full(ss.size, sa), cen[ss], q)
        tot[:, g] = np.bincount(sh_p, lp, n_shells) + np.bincount(sh_s, ls, n_shells)
    out = np.empty(n_shells)
    for s in range(n_shells):
        k = int(np.argmax(tot[s]))
        if 0 < k < grid.size - 1:
            y0, y1, y2 = tot[s, k - 1:k + 2]
            den = y0 - 2 * y1 + y2
            dx = 0.5 * (y0 - y2) / den if den < 0 else 0.0
            x = lg[k] + dx * (lg[1] - lg[0])
        else:
            x = lg[k]
        out[s] = 1 / (1 + np.exp(-x))
    return out


def sigma_a_curve(sa_shell: np.ndarray, shell: np.ndarray, s2: np.ndarray, s2_eval: np.ndarray) -> np.ndarray:
    """Per-shell sigma_A (shells over ``s2`` = d*^2) as a curve: linear in logit sigma_A
    between shell centres, constant beyond the ends; evaluated at ``s2_eval``."""
    centres = np.array([np.median(s2[shell == k]) for k in range(sa_shell.size)])
    lg = np.log(sa_shell / (1 - sa_shell))
    o = np.argsort(centres)
    x = np.interp(s2_eval, centres[o], lg[o])
    return 1 / (1 + np.exp(-x))


# ---------------------------------------------------------------- Stein response (2x2 per shell)
def _draw_delta(Ec, sA, cen, rng):
    v = 1 - sA**2
    z1, z2 = rng.standard_normal(Ec.shape), rng.standard_normal(Ec.shape)
    re = np.where(cen, np.sqrt(v) * z1, np.sqrt(v / 2) * z1)
    im = np.where(cen, 0.0, np.sqrt(v / 2) * z2)
    return re, (sA * Ec + re) ** 2 + im**2


@dataclass
class TwinResponse:
    R: np.ndarray            # (n_shells,2,2) pair response
    R_single: np.ndarray     # (n_shells,) self-twinned response
    eig: np.ndarray          # (n_shells,2) sum / difference eigenvalues of the symmetrised R
    floored: np.ndarray      # (n_shells,) bool: difference eigenvalue hit the floor


def stein_response_twin(td: TwinData, Ec, sA_refl, cen, shell, n_shells, n_draws: int = 4, seed: int = 0,
                        floor: float = 0.05, q: Optional[TwinQuadrature] = None) -> TwinResponse:
    """R_jk = E[c_j Re Delta_k] / v_k by simulation, pooled per shell (acentrics and centrics apart
    would be finer; mates are exchangeable, so R is symmetrised to [[a, b], [b, a]])."""
    rng = np.random.default_rng(seed)
    E2 = np.stack([Ec[td.i], Ec[td.j]], 1)
    S2 = np.stack([sA_refl[td.i], sA_refl[td.j]], 1)
    C2 = np.stack([cen[td.i], cen[td.j]], 1)
    sh = shell[td.i]
    ev, U = np.linalg.eigh(td.C)
    L = U * np.sqrt(np.maximum(ev, 0.0))[:, None, :]          # C = L L^T, also for rank-one C
    num = np.zeros((n_shells, 2, 2))
    num_s = np.zeros(n_shells)
    den_s = np.zeros(n_shells)
    cnt = np.zeros(n_shells)
    Es, Ss, Cs, shs = Ec[td.single], sA_refl[td.single], cen[td.single], shell[td.single]
    for _ in range(n_draws):
        re, J = _draw_delta(E2, S2, C2, rng)
        y = np.einsum("nij,nj->ni", td.W, J) + np.einsum("nij,nj->ni", L, rng.standard_normal(J.shape))
        _, c = pair_posterior(y, td.C, td.W, E2, S2, C2, q)
        v = 1 - S2**2
        x = c[:, :, None] * (re / v)[:, None, :]                  # (N,2,2): c_j ReDelta_k / v_k
        for a in range(2):
            for b in range(2):
                num[:, a, b] += np.bincount(sh, x[:, a, b], n_shells)
        cnt += np.bincount(sh, minlength=n_shells)
        re_s, J_s = _draw_delta(Es, Ss, Cs, rng)
        y_s = J_s + td.s_s * rng.standard_normal(J_s.shape)
        _, c_s = single_posterior(y_s, td.s_s, Es, Ss, Cs, q)
        num_s += np.bincount(shs, c_s * re_s / (1 - Ss**2), n_shells)
        den_s += np.bincount(shs, minlength=n_shells)
    R = num / np.maximum(cnt, 1)[:, None, None]
    a = 0.5 * (R[:, 0, 0] + R[:, 1, 1])
    b = 0.5 * (R[:, 0, 1] + R[:, 1, 0])
    eig = np.stack([a + b, a - b], 1)
    floored = eig[:, 1] < floor
    eig_f = np.maximum(eig, floor)
    Rs = np.empty_like(R)
    Rs[:, 0, 0] = Rs[:, 1, 1] = 0.5 * (eig_f[:, 0] + eig_f[:, 1])
    Rs[:, 0, 1] = Rs[:, 1, 0] = 0.5 * (eig_f[:, 0] - eig_f[:, 1])
    R_single = np.where(den_s > 0, num_s / np.maximum(den_s, 1), 0.5)
    return TwinResponse(Rs, np.maximum(R_single, floor), eig, floored)


# ---------------------------------------------------------------- full coefficient set
@dataclass
class TwinCoefficients:
    c: np.ndarray            # raw Tweedie coefficient per reflection (nan where unpaired)
    stein: np.ndarray        # R^{-1} c per reflection
    sigma_a_shell: np.ndarray
    response: TwinResponse
    stats: dict


def twin_map_coefficients(td: TwinData, Ec, cen, shell, n_shells, n_draws: int = 4, seed: int = 0,
                          floor: float = 0.05, q: Optional[TwinQuadrature] = None,
                          sigma_a_shell: Optional[np.ndarray] = None,
                          sigma_a_refl: Optional[np.ndarray] = None) -> TwinCoefficients:
    """sigma_A fit (unless given per shell or per reflection), Tweedie for both mates, 2x2 Stein."""
    n = Ec.size
    if sigma_a_refl is not None:
        sA = np.asarray(sigma_a_refl, np.float64)
        sa_sh = np.array([sA[shell == k].mean() for k in range(n_shells)])
    else:
        sa_sh = sigma_a_shell if sigma_a_shell is not None else fit_sigma_a(td, Ec, cen, shell, n_shells, q)
        sA = sa_sh[shell]
    E2 = np.stack([Ec[td.i], Ec[td.j]], 1)
    S2 = np.stack([sA[td.i], sA[td.j]], 1)
    C2 = np.stack([cen[td.i], cen[td.j]], 1)
    _, cp = pair_posterior(td.y, td.C, td.W, E2, S2, C2, q)
    _, cs = single_posterior(td.y_s, td.s_s, Ec[td.single], sA[td.single], cen[td.single], q)
    resp = stein_response_twin(td, Ec, sA, cen, shell, n_shells, n_draws, seed, floor, q)
    c = np.full(n, np.nan)
    st = np.full(n, np.nan)
    c[td.i], c[td.j], c[td.single] = cp[:, 0], cp[:, 1], cs
    Rinv = np.linalg.inv(resp.R)[shell[td.i]]
    u = np.einsum("nij,nj->ni", Rinv, cp)
    st[td.i], st[td.j] = u[:, 0], u[:, 1]
    st[td.single] = cs / resp.R_single[shell[td.single]]
    stats = {"sigma_a_shell": sa_sh.round(4).tolist(),
             "R_sum": resp.eig[:, 0].round(4).tolist(), "R_diff": resp.eig[:, 1].round(4).tolist(),
             "R_single": resp.R_single.round(4).tolist(), "n_floored": int(resp.floored.sum()), **td.meta}
    return TwinCoefficients(c, st, sa_sh, resp, stats)


# ---------------------------------------------------------------- classical detwinning (baselines)
def algebraic_detwin(td: TwinData, n: int) -> tuple[np.ndarray, np.ndarray]:
    """J = W^{-1} y with propagated errors (normalized units); diverges as alpha -> 1/2."""
    Wi = np.linalg.inv(td.W)
    J = np.einsum("nij,nj->ni", Wi, td.y)
    V = Wi @ td.C @ np.transpose(Wi, (0, 2, 1))
    Z, S = np.full(n, np.nan), np.full(n, np.nan)
    Z[td.i], Z[td.j] = J[:, 0], J[:, 1]
    S[td.i], S[td.j] = np.sqrt(V[:, 0, 0]), np.sqrt(V[:, 1, 1])
    Z[td.single], S[td.single] = td.y_s, td.s_s
    return Z, S


def proportional_detwin(td: TwinData, Jc: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Partition each observation by the model's share: J_h = y_h * Jc_h / (W Jc)_h.

    Jc = model-expected normalized intensity per reflection (sigma_A^2 Ec^2 + 1 - sigma_A^2
    is the expectation under the prior; |D Fc|^2 alone is the classic rule). Errors scale
    by the same factor.
    """
    jc = np.stack([Jc[td.i], Jc[td.j]], 1)
    pred = np.einsum("nij,nj->ni", td.W, jc)
    share = np.stack([td.W[:, 0, 0] * jc[:, 0], td.W[:, 1, 1] * jc[:, 1]], 1) / np.maximum(pred, 1e-12)
    J = td.y * share / np.stack([td.W[:, 0, 0], td.W[:, 1, 1]], 1)
    sd = np.sqrt(np.stack([td.C[:, 0, 0], td.C[:, 1, 1]], 1)) * share / np.stack([td.W[:, 0, 0], td.W[:, 1, 1]], 1)
    Z, S = np.full(n, np.nan), np.full(n, np.nan)
    Z[td.i], Z[td.j] = J[:, 0], J[:, 1]
    S[td.i], S[td.j] = sd[:, 0], sd[:, 1]
    Z[td.single], S[td.single] = td.y_s, td.s_s
    return Z, S
