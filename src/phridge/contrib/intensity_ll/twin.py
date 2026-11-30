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
    if pairs.size:
        mate[pairs[:, 1]] = pairs[:, 0]   # tw[k] is the image of reflection k
    return mate


def extend_with_mates(miller_array, twin_law: str):
    """Measured set with the unmeasured twin mates appended.

    Returns (extended miller set, mate over the extended set, n_measured). Measured
    reflections keep their order and come first; appended mates point back to the
    measured reflection they pair with. Their F_model comes from the model like any
    other index, which is all the incomplete-pair likelihood needs.
    """
    from cctbx import miller, sgtbx
    from cctbx.array_family import flex

    n = miller_array.size()
    mate = twin_mates(miller_array, twin_law)
    tw = miller_array.change_basis(sgtbx.change_of_basis_op(twin_law)).map_to_asu()
    miss = np.flatnonzero(mate < 0)
    idx = tw.indices().select(flex.size_t(miss.astype(np.uint64)))
    extra = miller.set(miller_array.crystal_symmetry(), idx, anomalous_flag=miller_array.anomalous_flag())
    absent = np.asarray(extra.sys_absent_flags().data(), bool)
    if absent.any():
        raise ValueError(f"{int(absent.sum())} unmeasured twin mates are systematic absences")
    ext = miller_array.set().concatenate(extra)
    mate_ext = np.concatenate([mate, miss]).astype(np.int64)
    mate_ext[miss] = n + np.arange(miss.size)
    return ext, mate_ext, n


def twin_matrix(alpha: float, ratio: np.ndarray) -> np.ndarray:
    """W per pair; ratio = (eps Sigma)_h' / (eps Sigma)_h."""
    r = np.asarray(ratio, np.float64)
    W = np.empty((r.size, 2, 2))
    W[:, 0, 0] = 1 - alpha
    W[:, 0, 1] = alpha * r
    W[:, 1, 0] = alpha / r
    W[:, 1, 1] = 1 - alpha
    return W


_E = lambda: field(default_factory=lambda: np.zeros(0, np.int64))  # noqa: E731
_F = lambda *shape: field(default_factory=lambda: np.zeros((0, *shape)))  # noqa: E731


@dataclass
class TwinData:
    """Twinned observations in normalized units, indexed into an (extended) reflection set.

    Three classes: complete pairs (i, j) with y (P,2) and covariance C (P,2,2); incomplete
    pairs with measured member k, unmeasured mate km, y_k = w_k . (J_k, J_km) + e; and
    self-twinned singles. ``observed`` marks reflections that have their own observation.
    """

    i: np.ndarray
    j: np.ndarray
    single: np.ndarray
    y: np.ndarray
    C: np.ndarray
    W: np.ndarray
    y_s: np.ndarray
    s_s: np.ndarray
    alpha: float
    n: int = 0
    k: np.ndarray = _E()
    km: np.ndarray = _E()
    y_k: np.ndarray = _F()
    s_k: np.ndarray = _F()
    w_k: np.ndarray = _F(2)
    meta: dict = field(default_factory=dict)

    @property
    def observed(self) -> np.ndarray:
        o = np.zeros(self.n, bool)
        o[self.i] = o[self.j] = o[self.single] = o[self.k] = True
        return o

    def n_obs(self) -> int:
        return int(2 * self.i.size + self.k.size + self.single.size)


def pairs_from_mates(mate: np.ndarray, n_meas: Optional[int] = None):
    """(i, j) complete pairs, singles, and (k, km) incomplete pairs from a mate array.

    Reflections with index >= n_meas (appended mates) or with mate -1 have no observation
    of their own.
    """
    n = mate.size
    n_meas = n if n_meas is None else n_meas
    idx = np.arange(n)
    meas = idx < n_meas
    single = idx[meas & (mate == idx)]
    ok = meas & (mate >= 0) & (mate != idx) & (mate < n_meas) & (idx < np.where(mate >= 0, mate, -1))
    i = idx[ok]
    inc = meas & (mate >= n_meas)
    return i, mate[i], single, idx[inc], mate[inc]


def from_observations(Z, sZ, scale, mate, alpha, n_meas: Optional[int] = None) -> TwinData:
    """Measured twinned data (independent errors) on an extended set from ``extend_with_mates``.

    Z, sZ cover the measured reflections (first n_meas); scale (eps Sigma) and mate cover
    the extended set.
    """
    n = mate.size
    n_meas = Z.size if n_meas is None else n_meas
    i, j, single, k, km = pairs_from_mates(mate, n_meas)
    W = twin_matrix(alpha, scale[j] / scale[i])
    C = np.zeros((i.size, 2, 2))
    C[:, 0, 0], C[:, 1, 1] = sZ[i] ** 2, sZ[j] ** 2
    w_k = np.stack([np.full(k.size, 1 - alpha), alpha * scale[km] / scale[k]], 1)
    return TwinData(i, j, single, np.stack([Z[i], Z[j]], 1), C, W, Z[single], sZ[single], alpha, n=n,
                    k=k, km=km, y_k=Z[k], s_k=sZ[k], w_k=w_k,
                    meta={"n_pairs": int(i.size), "n_single": int(single.size), "n_incomplete": int(k.size)})


def simulate_twinned(Z, sZ, scale, mate, alpha, independent_noise: bool = True, seed: int = 0,
                     drop_fraction: float = 0.0) -> TwinData:
    """Twinned data from untwinned measurements.

    y = W z + e, with z the measured normalized intensities. W z alone is an invertible
    transform of the untwinned data (no information lost, algebraic detwinning exact), so
    each twinned observation also gets its own independent error e_h, of the size a twinned
    measurement would carry: var e_h = (1-a)^2 sZ_h^2 + a^2 sZ_h'^2 (in h's units). The
    likelihood uses the exact covariance C = W diag(sZ^2) W^T + diag(var e).

    ``drop_fraction`` of the complete pairs lose one member's observation at random
    (incompleteness): they become incomplete pairs; the dropped reflection keeps its F_model
    but has no observation. Pairs whose mate was never measured are dropped.
    """
    rng = np.random.default_rng(seed)
    n = Z.size
    i, j, single, _, _ = pairs_from_mates(mate)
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
    drop = rng.random(i.size) < drop_fraction
    keep_first = rng.random(i.size) < 0.5
    sel = drop
    k = np.where(keep_first, i, j)[sel]
    km = np.where(keep_first, j, i)[sel]
    row = np.where(keep_first[sel], 0, 1)
    y_k = y[sel, row]
    s_k = np.sqrt(C[sel, row, row])
    w_k = np.stack([W[sel, row, row], W[sel, row, 1 - row]], 1)
    td = TwinData(i[~sel], j[~sel], single, y[~sel], C[~sel], W[~sel], y_s, s_s, alpha, n=n,
                  k=k, km=km, y_k=y_k, s_k=s_k, w_k=w_k)
    td.meta = {"n_pairs": int((~sel).sum()), "n_single": int(single.size), "n_incomplete": int(sel.sum()),
               "n_dropped": int(n - 2 * i.size - single.size), "independent_noise": bool(independent_noise)}
    return td


# ---------------------------------------------------------------- evaluation over all classes
@dataclass
class TwinEval:
    logL_pair: np.ndarray
    c_pair: np.ndarray
    logL_inc: np.ndarray
    c_inc: np.ndarray
    logL_single: np.ndarray
    c_single: np.ndarray


def evaluate(td: TwinData, Ec, sA, cen, q: Optional[TwinQuadrature] = None, masks=None) -> TwinEval:
    """Log-likelihood and Tweedie coefficients for every unit (pairs, incomplete, singles).

    Ec, sA, cen are per reflection on the extended set. ``masks`` = (pair, incomplete, single)
    boolean selections restrict the evaluation.
    """
    pm, km_, sm = masks if masks is not None else (slice(None),) * 3
    i, j, k, km, sg = td.i[pm], td.j[pm], td.k[km_], td.km[km_], td.single[sm]
    st = lambda a, b, x: np.stack([x[a], x[b]], 1)  # noqa: E731
    lp, cp = pair_posterior(td.y[pm], td.C[pm], td.W[pm], st(i, j, Ec), st(i, j, sA), st(i, j, cen), q)
    if k.size:
        li, ci = incomplete_pair_posterior(td.y_k[km_], td.s_k[km_], td.w_k[km_], st(k, km, Ec), st(k, km, sA),
                                           st(k, km, cen), q)
    else:
        li, ci = np.zeros(0), np.zeros((0, 2))
    ls, cs = single_posterior(td.y_s[sm], td.s_s[sm], Ec[sg], sA[sg], cen[sg], q)
    return TwinEval(lp, cp, li, ci, ls, cs)


# ---------------------------------------------------------------- sigma_A per shell
def twin_free_masks(td: TwinData, r_free: np.ndarray):
    """Twin-consistent free set: a unit is free if any member carries a free flag.

    Returns (pair, incomplete, single) masks. ``r_free`` covers the extended set (appended
    mates False). A refinement against twinned data would flag whole pairs; flags
    inherited from an untwinned refinement leave the work mate of a free reflection seen
    by the model, so this set is slightly optimistic.
    """
    r = np.asarray(r_free, bool)
    return r[td.i] | r[td.j], r[td.k] | r[td.km], r[td.single]


def fit_sigma_a(td: TwinData, Ec, cen, shell, n_shells, q: Optional[TwinQuadrature] = None,
                grid: Optional[np.ndarray] = None, masks=None) -> np.ndarray:
    """sigma_A per shell maximising the twinned likelihood (all three classes) on a logit grid.

    Mates share a shell (merohedral twins keep d); each unit takes the shell of its first
    (measured) member. A parabola in logit sigma_A refines the grid maximum. ``masks`` from
    ``twin_free_masks`` restricts the fit to the free set.
    """
    grid = np.asarray(grid if grid is not None else 1 / (1 + np.exp(-np.linspace(-1.0, 4.6, 23))))
    lg = np.log(grid / (1 - grid))
    pm, km_, sm = masks if masks is not None else (np.ones(td.i.size, bool), np.ones(td.k.size, bool),
                                                   np.ones(td.single.size, bool))
    sh = np.concatenate([shell[td.i[pm]], shell[td.k[km_]], shell[td.single[sm]]])
    tot = np.zeros((n_shells, grid.size))
    for g, sa in enumerate(grid):
        ev = evaluate(td, Ec, np.full(Ec.size, sa), cen, q, (pm, km_, sm))
        tot[:, g] = np.bincount(sh, np.concatenate([ev.logL_pair, ev.logL_inc, ev.logL_single]), n_shells)
    out = np.empty(n_shells)
    for s_ in range(n_shells):
        kk = int(np.argmax(tot[s_]))
        x = lg[kk]
        if 0 < kk < grid.size - 1:
            y0, y1, y2 = tot[s_, kk - 1:kk + 2]
            den = y0 - 2 * y1 + y2
            if den < 0:
                x = lg[kk] + 0.5 * (y0 - y2) / den * (lg[1] - lg[0])
        out[s_] = 1 / (1 + np.exp(-x))
    return out


def sigma_a_curve(sa_shell: np.ndarray, shell: np.ndarray, s2: np.ndarray, s2_eval: np.ndarray) -> np.ndarray:
    """Per-shell sigma_A (shells over ``s2`` = d*^2) as a curve: linear in logit sigma_A
    between shell centres, constant beyond the ends; evaluated at ``s2_eval``."""
    centres = np.array([np.median(s2[shell == k]) for k in range(sa_shell.size)])
    lg = np.log(sa_shell / (1 - sa_shell))
    o = np.argsort(centres)
    x = np.interp(s2_eval, centres[o], lg[o])
    return 1 / (1 + np.exp(-x))


# ---------------------------------------------------------------- Stein response
def _draw_delta(Ec, sA, cen, rng):
    v = 1 - sA**2
    z1, z2 = rng.standard_normal(Ec.shape), rng.standard_normal(Ec.shape)
    re = np.where(cen, np.sqrt(v) * z1, np.sqrt(v / 2) * z1)
    im = np.where(cen, 0.0, np.sqrt(v / 2) * z2)
    return re, (sA * Ec + re) ** 2 + im**2


def _floored_inverse(R: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of each 2x2 R with singular values floored; also returns the singular values."""
    U, sv, Vt = np.linalg.svd(R)
    inv = np.transpose(Vt, (0, 2, 1)) @ (U.transpose(0, 2, 1) / np.maximum(sv, floor)[:, :, None])
    return inv, sv


@dataclass
class TwinResponse:
    R: np.ndarray            # (n_shells,2,2) complete-pair response, symmetrised and floored
    R_inc: np.ndarray        # (n_shells,2,2) incomplete-pair response (measured, unmeasured)
    R_single: np.ndarray     # (n_shells,) self-twinned response
    eig: np.ndarray          # (n_shells,2) sum / difference eigenvalues of the complete-pair R
    sv_inc: np.ndarray       # (n_shells,2) singular values of R_inc
    floored: np.ndarray      # (n_shells,) bool: difference eigenvalue hit the floor


def stein_response_twin(td: TwinData, Ec, sA_refl, cen, shell, n_shells, n_draws: int = 4, seed: int = 0,
                        floor: float = 0.05, q: Optional[TwinQuadrature] = None) -> TwinResponse:
    """R_jk = E[c_j Re Delta_k] / v_k by simulation from the prior and noise model, per shell.

    Complete pairs: mates are exchangeable, so R is symmetrised to [[a, b], [b, a]] with
    eigenvalues a + b (sum) and a - b (difference). Incomplete pairs: full 2x2, rows and
    columns ordered (measured, unmeasured). Singles: scalar.
    """
    rng = np.random.default_rng(seed)
    st = lambda a, b, x: np.stack([x[a], x[b]], 1)  # noqa: E731
    E2, S2, C2 = st(td.i, td.j, Ec), st(td.i, td.j, sA_refl), st(td.i, td.j, cen)
    Ek, Sk, Ck = st(td.k, td.km, Ec), st(td.k, td.km, sA_refl), st(td.k, td.km, cen)
    Es, Ss, Cs = Ec[td.single], sA_refl[td.single], cen[td.single]
    sh, shk, shs = shell[td.i], shell[td.k], shell[td.single]
    ev, U = np.linalg.eigh(td.C) if td.i.size else (np.zeros((0, 2)), np.zeros((0, 2, 2)))
    L = U * np.sqrt(np.maximum(ev, 0.0))[:, None, :]          # C = L L^T, also for rank-one C
    num, num_k = np.zeros((n_shells, 2, 2)), np.zeros((n_shells, 2, 2))
    num_s = np.zeros(n_shells)
    cnt, cnt_k, cnt_s = (np.zeros(n_shells) for _ in range(3))

    def acc(target, c, re, v, shl):
        x = c[:, :, None] * (re / v)[:, None, :]
        for a in range(2):
            for b in range(2):
                target[:, a, b] += np.bincount(shl, x[:, a, b], n_shells)

    for _ in range(n_draws):
        re, J = _draw_delta(E2, S2, C2, rng)
        y = np.einsum("nij,nj->ni", td.W, J) + np.einsum("nij,nj->ni", L, rng.standard_normal(J.shape))
        _, c = pair_posterior(y, td.C, td.W, E2, S2, C2, q)
        acc(num, c, re, 1 - S2**2, sh)
        cnt += np.bincount(sh, minlength=n_shells)
        if td.k.size:
            re_k, J_k = _draw_delta(Ek, Sk, Ck, rng)
            y_k = (td.w_k * J_k).sum(1) + td.s_k * rng.standard_normal(td.k.size)
            _, c_k = incomplete_pair_posterior(y_k, td.s_k, td.w_k, Ek, Sk, Ck, q)
            acc(num_k, c_k, re_k, 1 - Sk**2, shk)
            cnt_k += np.bincount(shk, minlength=n_shells)
        re_s, J_s = _draw_delta(Es, Ss, Cs, rng)
        y_s = J_s + td.s_s * rng.standard_normal(J_s.shape)
        _, c_s = single_posterior(y_s, td.s_s, Es, Ss, Cs, q)
        num_s += np.bincount(shs, c_s * re_s / (1 - Ss**2), n_shells)
        cnt_s += np.bincount(shs, minlength=n_shells)
    R = num / np.maximum(cnt, 1)[:, None, None]
    a = 0.5 * (R[:, 0, 0] + R[:, 1, 1])
    b = 0.5 * (R[:, 0, 1] + R[:, 1, 0])
    eig = np.stack([a + b, a - b], 1)
    eig_f = np.maximum(eig, floor)
    Rs = np.empty_like(R)
    Rs[:, 0, 0] = Rs[:, 1, 1] = 0.5 * (eig_f[:, 0] + eig_f[:, 1])
    Rs[:, 0, 1] = Rs[:, 1, 0] = 0.5 * (eig_f[:, 0] - eig_f[:, 1])
    R_k = np.where(cnt_k[:, None, None] > 0, num_k / np.maximum(cnt_k, 1)[:, None, None], np.diag([0.5, floor]))
    _, sv_k = _floored_inverse(R_k, floor)
    R_single = np.where(cnt_s > 0, num_s / np.maximum(cnt_s, 1), 0.5)
    return TwinResponse(Rs, R_k, np.maximum(R_single, floor), eig, sv_k, eig[:, 1] < floor)


# ---------------------------------------------------------------- full coefficient set
@dataclass
class TwinCoefficients:
    c: np.ndarray            # raw Tweedie coefficient per reflection (extended set; nan where none)
    stein: np.ndarray        # R^{-1} c per reflection
    sigma_a_shell: np.ndarray
    response: TwinResponse
    stats: dict


def twin_map_coefficients(td: TwinData, Ec, cen, shell, n_shells, n_draws: int = 4, seed: int = 0,
                          floor: float = 0.05, q: Optional[TwinQuadrature] = None,
                          sigma_a_shell: Optional[np.ndarray] = None,
                          sigma_a_refl: Optional[np.ndarray] = None,
                          incomplete: str = "marginal") -> TwinCoefficients:
    """sigma_A fit (unless given), Tweedie for every member of every unit, Stein per class.

    Unmeasured mates of incomplete pairs also get coefficients (prior plus the mixed
    observation); ``td.observed`` tells them apart. ``incomplete``: "joint" inverts the full
    2x2 response (no leakage of the mate's deviation into the measured member, but the small
    singular value amplifies noise); "marginal" divides the measured member by R_kk
    (unbiased for its own deviation, zero-mean leakage from the mate) and keeps the joint
    inverse for the unmeasured mate.
    """
    if incomplete not in ("joint", "marginal"):
        raise ValueError("incomplete must be 'joint' or 'marginal'")
    n = Ec.size
    if sigma_a_refl is not None:
        sA = np.asarray(sigma_a_refl, np.float64)
        sa_sh = np.array([sA[shell == k].mean() if (shell == k).any() else np.nan for k in range(n_shells)])
    else:
        sa_sh = sigma_a_shell if sigma_a_shell is not None else fit_sigma_a(td, Ec, cen, shell, n_shells, q)
        sA = sa_sh[shell]
    ev = evaluate(td, Ec, sA, cen, q)
    resp = stein_response_twin(td, Ec, sA, cen, shell, n_shells, n_draws, seed, floor, q)
    c, st = np.full(n, np.nan), np.full(n, np.nan)
    c[td.i], c[td.j] = ev.c_pair[:, 0], ev.c_pair[:, 1]
    u = np.einsum("nij,nj->ni", np.linalg.inv(resp.R)[shell[td.i]], ev.c_pair)
    st[td.i], st[td.j] = u[:, 0], u[:, 1]
    if td.k.size:
        c[td.k], c[td.km] = ev.c_inc[:, 0], ev.c_inc[:, 1]
        Rinv_k, _ = _floored_inverse(resp.R_inc, floor)
        uk = np.einsum("nij,nj->ni", Rinv_k[shell[td.k]], ev.c_inc)
        st[td.k], st[td.km] = uk[:, 0], uk[:, 1]
        if incomplete == "marginal":
            st[td.k] = ev.c_inc[:, 0] / np.maximum(resp.R_inc[shell[td.k], 0, 0], floor)
    c[td.single] = ev.c_single
    st[td.single] = ev.c_single / resp.R_single[shell[td.single]]
    stats = {"sigma_a_shell": np.round(sa_sh, 4).tolist(),
             "R_sum": resp.eig[:, 0].round(4).tolist(), "R_diff": resp.eig[:, 1].round(4).tolist(),
             "R_inc_sv": resp.sv_inc.round(4).tolist(), "R_single": resp.R_single.round(4).tolist(),
             "n_floored": int(resp.floored.sum()), **td.meta}
    return TwinCoefficients(c, st, sa_sh, resp, stats)


# ---------------------------------------------------------------- target and gradient
def score_from_coefficients(c: np.ndarray, sA: np.ndarray, cen: np.ndarray) -> np.ndarray:
    """d log L / d E_C from the Tweedie coefficient (Fisher identity on the Rice prior):

    acentric 2 sigma_A c / (1 - sigma_A^2), centric sigma_A c / (1 - sigma_A^2).
    """
    return np.where(cen, 1.0, 2.0) * sA * c / (1 - sA**2)


@dataclass
class TwinTarget:
    value: float                 # -sum log L / N_obs over work units
    value_free: float            # the same over free units
    d_target_d_f_model: np.ndarray   # complex, d/dRe + i d/dIm, extended set (work units only)
    n_obs_work: int
    n_obs_free: int


def twin_target(td: TwinData, f_model: np.ndarray, scale: np.ndarray, sA: np.ndarray, cen: np.ndarray,
                r_free: Optional[np.ndarray] = None, q: Optional[TwinQuadrature] = None) -> TwinTarget:
    """Twinned intensity target and its gradient with respect to complex F_model.

    The pair likelihood depends on F_model only through |F_model|, and
    d log L / d E_C is a multiple of the Tweedie coefficient, so the gradient comes from
    the same quadrature as the map coefficients. Unmeasured mates of incomplete pairs get
    gradient too: their F_model enters the likelihood of the measured member. Units are
    work or free by the twin-consistent rule of ``twin_free_masks``; the value is a mean
    per observation (pairs count twice), as the single-crystal target is per reflection.
    """
    f_model = np.asarray(f_model, np.complex128)
    amp = np.abs(f_model)
    sq = np.sqrt(scale)
    Ec = amp / sq
    ev = evaluate(td, Ec, sA, cen, q)
    r = np.zeros(td.n, bool) if r_free is None else np.asarray(r_free, bool)
    pf, kf, sf = twin_free_masks(td, r)
    w_obs = np.concatenate([np.where(pf, 0, 2), np.where(kf, 0, 1), np.where(sf, 0, 1)])
    f_obs = np.concatenate([np.where(pf, 2, 0), np.where(kf, 1, 0), np.where(sf, 1, 0)])
    lls = np.concatenate([ev.logL_pair, ev.logL_inc, ev.logL_single])
    n_w, n_f = int(w_obs.sum()), int(f_obs.sum())
    value = -float((lls * (w_obs > 0)).sum()) / max(n_w, 1)
    value_free = -float((lls * (f_obs > 0)).sum()) / max(n_f, 1) if n_f else float("nan")
    g = np.zeros(td.n)     # d(-sum_work log L)/dE_C
    for idx, c, work in ((td.i, ev.c_pair[:, 0], ~pf), (td.j, ev.c_pair[:, 1], ~pf),
                         (td.k, ev.c_inc[:, 0], ~kf), (td.km, ev.c_inc[:, 1], ~kf),
                         (td.single, ev.c_single, ~sf)):
        np.add.at(g, idx[work], -score_from_coefficients(c[work], sA[idx[work]], cen[idx[work]]))
    dT_damp = g / sq / max(n_w, 1)
    phase = np.where(amp > 0, f_model / np.maximum(amp, 1e-300), 0.0)
    return TwinTarget(value, value_free, dT_damp * phase, n_w, n_f)


# ---------------------------------------------------------------- classical detwinning (baselines)
def algebraic_detwin(td: TwinData, n: int) -> tuple[np.ndarray, np.ndarray]:
    """J = W^{-1} y with propagated errors (normalized units); diverges as alpha -> 1/2.
    Incomplete pairs cannot be inverted and are left empty."""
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

    Jc = model-expected normalized intensity per reflection (|D Fc|^2 in normalized units
    is the classic rule). Errors scale by the same factor. Incomplete pairs partition the
    measured observation the same way.
    """
    jc = np.stack([Jc[td.i], Jc[td.j]], 1)
    pred = np.einsum("nij,nj->ni", td.W, jc)
    dW = np.stack([td.W[:, 0, 0], td.W[:, 1, 1]], 1)
    share = dW * jc / np.maximum(pred, 1e-12)
    J = td.y * share / dW
    sd = np.sqrt(np.stack([td.C[:, 0, 0], td.C[:, 1, 1]], 1)) * share / dW
    Z, S = np.full(n, np.nan), np.full(n, np.nan)
    Z[td.i], Z[td.j] = J[:, 0], J[:, 1]
    S[td.i], S[td.j] = sd[:, 0], sd[:, 1]
    if td.k.size:
        pk = (td.w_k * np.stack([Jc[td.k], Jc[td.km]], 1)).sum(1)
        f = Jc[td.k] / np.maximum(pk, 1e-12)
        Z[td.k], S[td.k] = td.y_k * f, td.s_k * f
    Z[td.single], S[td.single] = td.y_s, td.s_s
    return Z, S
