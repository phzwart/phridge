"""Common mean plus a low-rank orthogonal series of per-crystal perturbations, exact intensity likelihood.

N crystals of one ground state, one fixed model, intensities put on a common normalised scale
(stage 1 of ``ground_state``). Along the model phase, crystal n sees the amplitude

    x_nh = z_h + sum_k a_nk t_hk ,

with z_h the common mean and t_h in R^K the reflection's coordinates on K shared perturbation
directions. Observations are independent given x:

    E_nh ~ CN(rho_n x_nh e^{i phi_c}, 1 - rho_n^2),   I_nh = |E_nh|^2 + Gaussian error,

(optionally untied, E_nh ~ CN(D_n x_nh e^{i phi_c}, beta_n), per crystal and shell, with the
geometric mean of D over the crystals fixed at one so that z carries the common scale)

so each cell contributes the single-crystal Rice likelihood l_nh(x_nh) (``mli``), and the
crystals are coupled only through the shared z_h and t_h. Priors per reflection:

    z_h ~ N(sigma_g e_c, v_z),    t_h ~ N(0, lam_s I_K)   (s: resolution shell).

Identifiability: A = (a_nk) has orthonormal columns orthogonal to the all-ones vector, so the
perturbations average to zero over the crystals and z is their common mean; the final
rotation (SVD of T A^T) orders the series by variance and makes the perturbation maps
orthogonal (Parseval). lam_s and rho_n,s are fitted by empirical Bayes.

Fitting is block Newton with per-block line search: per reflection in (z_h, t_h) (a (1+K)-dim
system), per crystal in a_n (K-dim), then the exact reparametrisation back to the constraint
set. The Laplace curvature per reflection gives the posterior covariance used for the
empirical-Bayes updates and for held-out prediction.

Maps from one fit, per reflection, as (1+K)-vectors along the model phase:

* Tweedie: the posterior mean (Laplace) minus the prior mean, theta_hat - theta_0.
* Stein: one Fisher-scoring step from theta_hat on the likelihood alone with the shell-mean
  Fisher matrix, theta_hat + F_s^{-1} P (theta_hat - theta_0): the prior shrinkage undone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, Field

_CHUNK = 250_000


class SeriesOptions(BaseModel):
    """Numerical settings for the low-rank series fit."""

    model_config = {"extra": "forbid"}

    n_outer: int = Field(4, ge=1, description="empirical-Bayes rounds (lambda, rho)")
    n_inner: int = Field(3, ge=1, description="block-Newton sweeps per round")
    update_rho: bool = True
    free_scale: bool = Field(False, description="untie D and beta (E ~ CN(D x, beta)) per crystal and shell")


@dataclass
class Cells:
    """Observed (reflection, crystal) cells, sorted by reflection."""

    h: np.ndarray
    n: np.ndarray
    Zo: np.ndarray
    sZ: np.ndarray
    cen: np.ndarray
    shell: np.ndarray            # per cell
    starts: np.ndarray           # reduceat offsets per reflection
    order_n: np.ndarray          # permutation sorting cells by crystal
    starts_n: np.ndarray
    n_refl: int
    n_cryst: int

    @classmethod
    def build(cls, Zo, sZ, obs, cen, shell, mask=None) -> "Cells":
        use = obs if mask is None else (obs & mask)
        h, n = np.nonzero(use)
        nr, nc = obs.shape
        assert np.all(np.bincount(h, minlength=nr) > 0), "every reflection needs an observed cell"
        starts = np.searchsorted(h, np.arange(nr))
        order_n = np.argsort(n, kind="stable")
        starts_n = np.searchsorted(n[order_n], np.arange(nc))
        return cls(h, n, Zo[h, n].astype(np.float64), np.maximum(sZ[h, n], 1e-6).astype(np.float64),
                   cen[h].astype(bool), shell[h], starts, order_n, starts_n, nr, nc)

    def sum_h(self, v):
        return np.add.reduceat(v, self.starts, axis=0)

    def sum_n(self, v):
        return np.add.reduceat(v[self.order_n], self.starts_n, axis=0)


def _offsets(scale, sl, m):
    if len(scale) == 4:
        return np.asarray(scale[2][sl], np.float64), np.asarray(scale[3][sl], np.float64)
    return np.zeros(m), np.zeros(m)


def _lik_args(D, beta, cells: Cells, sl):
    """Untied mean/variance E ~ CN(D x, beta) mapped onto the tied primitive by rescaling the intensity."""
    import torch

    s2 = np.asarray(D[sl], np.float64) ** 2 + np.asarray(beta[sl], np.float64)
    sA = np.clip(np.asarray(D[sl], np.float64) / np.sqrt(s2), 1e-4, 0.99995)
    return (torch.as_tensor(sA), torch.as_tensor(cells.Zo[sl] / s2), torch.as_tensor(cells.sZ[sl] / s2),
            torch.as_tensor(cells.cen[sl])), -np.log(s2)


def cell_loglik(x, scale, cells: Cells, derivs: int = 0):
    """l, dl/dx, d2l/dx2 for every cell at amplitude x (any sign: the likelihood depends on |x|).

    ``scale`` = (D, beta) or (D, beta, u_re, u_im) per cell: E ~ CN(D (x + u) e^{i phi_c}, beta), with
    u = u_re + i u_im a known complex offset in the model-phase frame (explicit model and solvent
    terms). The tied Rice case is D = rho, beta = 1 - rho^2, u = 0.
    """
    import torch

    from phridge.contrib.intensity_ll.mli import log_likelihood_normal

    D, beta = scale[0], scale[1]
    m = len(x)
    out = [np.empty(m) for _ in range(derivs + 1)]
    for i0 in range(0, m, _CHUNK):
        sl = slice(i0, min(m, i0 + _CHUNK))
        xt = torch.as_tensor(np.asarray(x[sl], np.float64))
        ure, uim = (torch.as_tensor(v) for v in _offsets(scale, sl, sl.stop - sl.start))
        args, jac = _lik_args(D, beta, cells, sl)

        def amp(xx):
            return torch.sqrt((xx + ure) ** 2 + uim**2 + 1e-10)

        if derivs == 0:
            with torch.no_grad():
                out[0][sl] = log_likelihood_normal(amp(xt), *args).numpy() + jac
            continue
        xt.requires_grad_(True)
        ll = log_likelihood_normal(amp(xt), *args)
        g, = torch.autograd.grad(ll.sum(), xt, create_graph=derivs > 1)
        out[0][sl] = ll.detach().numpy() + jac
        out[1][sl] = g.detach().numpy()
        if derivs > 1:
            out[2][sl] = torch.autograd.grad(g.sum(), xt)[0].numpy()
    return out if derivs else out[0]


def scale_derivs(x, D, beta, cells: Cells):
    """Per-cell l and its first and diagonal second derivatives in (log D, log beta)."""
    import torch

    from phridge.contrib.intensity_ll.mli import log_likelihood_normal

    m = len(x)
    l, gu, gv, huu, hvv, huv = (np.empty(m) for _ in range(6))
    for i0 in range(0, m, _CHUNK):
        sl = slice(i0, min(m, i0 + _CHUNK))
        u = torch.as_tensor(np.log(D[sl])).requires_grad_(True)
        v = torch.as_tensor(np.log(beta[sl])).requires_grad_(True)
        Dt, bt = torch.exp(u), torch.exp(v)
        s2 = Dt * Dt + bt
        sA = (Dt / torch.sqrt(s2)).clamp(1e-4, 0.99995)
        xt = torch.as_tensor(np.asarray(x[sl], np.float64))
        ll = log_likelihood_normal(torch.sqrt(xt * xt + 1e-10), sA, torch.as_tensor(cells.Zo[sl]) / s2,
                                   torch.as_tensor(cells.sZ[sl]) / s2, torch.as_tensor(cells.cen[sl])) - torch.log(s2)
        a, b = torch.autograd.grad(ll.sum(), (u, v), create_graph=True)
        a2u, a2v = torch.autograd.grad(a.sum(), (u, v), retain_graph=True)
        b2v, = torch.autograd.grad(b.sum(), v)
        l[sl], gu[sl], gv[sl] = ll.detach().numpy(), a.detach().numpy(), b.detach().numpy()
        huu[sl], huv[sl], hvv[sl] = a2u.numpy(), a2v.numpy(), b2v.numpy()
    return l, gu, gv, huu, hvv, huv


@dataclass
class Explicit:
    """Reflection-level quantities for the explicit model and bulk-solvent terms.

    In the frame of the common model phase phi_c = arg Fbar (Fbar the crystal-averaged model, protein
    plus mean bulk solvent) and in normalised units: ec = |Fbar| / sqrt(eps Sigma);
    m = F_mask e^{-i phi_c} / sqrt(eps Sigma) = m_re + i m_im; s2 = |s|^2;
    q = s_x^2 + s_y^2 - 2 s_z^2 (traceless tetragonal anisotropy direction).

    The common mean z carries the common solvent; crystal n adds only its deviation
    (kappa_n(s) - kappa_bar(s)) m with kappa_bar the crystal mean, so the explicit model contains
    the plain model as the case of equal solvent parameters.
    """

    ec: np.ndarray
    m_re: np.ndarray
    m_im: np.ndarray
    s2: np.ndarray
    q: np.ndarray
    g_re: np.ndarray | None = None      # B-weighted model term dF_c/dgamma (B_j -> B_j (1 + gamma)), same frame
    g_im: np.ndarray | None = None
    fit_alpha: bool = True              # alpha (model multiple) is near-degenerate with D per shell; False fixes it at 0

    def g(self, h):
        if self.g_re is None:
            return np.zeros(len(h)), np.zeros(len(h))
        return self.g_re[h], self.g_im[h]


NU_KEYS = ("logD", "logb", "alpha", "ksol", "bsol", "baniso", "gamma")


def init_nuisance(n_shell: int, n_cryst: int, rho0: np.ndarray, ksol0: np.ndarray, bsol0: np.ndarray) -> dict:
    return {"logD": np.log(np.asarray(rho0, np.float64)), "logb": np.log(1 - np.asarray(rho0, np.float64) ** 2),
            "alpha": np.zeros(n_cryst), "ksol": np.asarray(ksol0, np.float64).copy(),
            "bsol": np.asarray(bsol0, np.float64).copy(), "baniso": np.zeros(n_cryst), "gamma": np.zeros(n_cryst)}


def explicit_terms(nu: dict, ex: Explicit, h: np.ndarray, n: np.ndarray, shell_h: np.ndarray):
    """Per-cell (D, beta, u_re, u_im) for crystal n, reflection h:

    D_nh = D_{n,s} exp(-b_n q_h / 4),  u_nh = alpha_n ec_h + k_n exp(-B_n s_h^2 / 4) m_h.
    """
    s = shell_h[h]
    D = np.exp(nu["logD"][s, n] - 0.25 * nu["baniso"][n] * ex.q[h])
    beta = np.exp(nu["logb"][s, n])
    kap = nu["ksol"][n] * np.exp(-0.25 * nu["bsol"][n] * ex.s2[h]) - kappa_bar(nu, ex.s2[h])
    gre, gim = ex.g(h)
    gam = nu.get("gamma", np.zeros(len(nu["alpha"])))[n]
    return (D, beta, nu["alpha"][n] * ex.ec[h] + kap * ex.m_re[h] + gam * gre,
            kap * ex.m_im[h] + gam * gim)


def kappa_bar(nu: dict, s2: np.ndarray) -> np.ndarray:
    """Crystal-mean bulk-solvent factor at |s|^2 (the part carried by z)."""
    return np.mean(nu["ksol"][None, :] * np.exp(-0.25 * np.outer(s2, nu["bsol"])), 1)


@dataclass
class SeriesFit:
    z: np.ndarray                 # (n_refl,) common mean, normalised units along the model phase
    T: np.ndarray                 # (n_refl, K) series coordinates
    A: np.ndarray                 # (n_cryst, K) orthonormal, centred crystal coefficients
    D: np.ndarray                 # (n_shell, n_cryst) amplitude scale of the mean, per crystal and shell
    beta: np.ndarray              # (n_shell, n_cryst) crystal-specific variance (tied: 1 - D^2)
    lam: np.ndarray               # (n_shell,) prior variance of the series coordinates
    z0: np.ndarray                # prior mean of z
    vz: np.ndarray                # prior variance of z
    cov: np.ndarray               # (n_refl, 1+K, 1+K) Laplace posterior covariance
    history: list = field(default_factory=list)
    nu: dict | None = None        # explicit nuisance parameters (see ``explicit_terms``)
    ex: Explicit | None = None

    def cell_scale(self, h: np.ndarray, n: np.ndarray, shell: np.ndarray):
        if self.nu is not None:
            return explicit_terms(self.nu, self.ex, h, n, shell)
        return self.D[shell[h], n], self.beta[shell[h], n]

    @property
    def K(self) -> int:
        return self.A.shape[1]

    def theta(self):
        return np.concatenate([self.z[:, None], self.T], 1)


def _design(A, cells: Cells):
    return np.concatenate([np.ones((len(cells.n), 1)), A[cells.n]], 1)


def _x(z, T, A, cells: Cells):
    return z[cells.h] + np.einsum("ik,ik->i", T[cells.h], A[cells.n]) if A.shape[1] else z[cells.h]


def _prior_prec(fit_lam, vz, shell_h, K):
    P = np.zeros((len(shell_h), 1 + K))
    P[:, 0] = 1 / vz
    if K:
        P[:, 1:] = (1 / fit_lam[shell_h])[:, None]
    return P


def _objective_h(l_cells, z, T, z0, vz, lam, shell_h, cells):
    lp = -0.5 * (z - z0) ** 2 / vz
    if T.shape[1]:
        lp = lp - 0.5 * np.sum(T**2, 1) / lam[shell_h]
    return cells.sum_h(l_cells) + lp


def _constrain(z, T, A):
    """Exact reparametrisation onto A^T 1 = 0, A^T A = I (x unchanged)."""
    if A.shape[1] == 0:
        return z, T, A
    abar = A.mean(0)
    z = z + T @ abar
    A = A - abar
    Q, R = np.linalg.qr(A)
    sgn = np.sign(np.diag(R))
    sgn[sgn == 0] = 1
    Q, R = Q * sgn, R * sgn[:, None]
    return z, T @ R.T, Q


def _theta_step(z, T, A, rho_c, cells, z0, vz, lam, shell_h):
    K = A.shape[1]
    x = _x(z, T, A, cells)
    l, g, hh = cell_loglik(x, rho_c, cells, derivs=2)
    w = np.maximum(-hh, 1e-3)
    C = _design(A, cells)
    P = _prior_prec(lam, vz, shell_h, K)
    th = np.concatenate([z[:, None], T], 1)
    th0 = np.zeros_like(th)
    th0[:, 0] = z0
    grad = cells.sum_h(g[:, None] * C) - P * (th - th0)
    H = cells.sum_h(w[:, None, None] * C[:, :, None] * C[:, None, :])
    H[:, np.arange(1 + K), np.arange(1 + K)] += P
    d = np.linalg.solve(H, grad[..., None])[..., 0]
    f0 = _objective_h(l, z, T, z0, vz, lam, shell_h, cells)
    best, best_a = f0.copy(), np.zeros(len(z))
    for a in (1.0, 0.5, 0.2):
        tz, tT = z + a * d[:, 0], T + a * d[:, 1:]
        f = _objective_h(cell_loglik(_x(tz, tT, A, cells), rho_c, cells), tz, tT, z0, vz, lam, shell_h, cells)
        better = f > best
        best[better], best_a[better] = f[better], a
    return z + best_a * d[:, 0], T + best_a[:, None] * d[:, 1:], float(best.sum())


def _a_step(z, T, A, rho_c, cells):
    K = A.shape[1]
    x = _x(z, T, A, cells)
    l, g, hh = cell_loglik(x, rho_c, cells, derivs=2)
    w = np.maximum(-hh, 1e-3)
    Tc = T[cells.h]
    grad = cells.sum_n(g[:, None] * Tc)
    H = cells.sum_n(w[:, None, None] * Tc[:, :, None] * Tc[:, None, :]) + 1e-9 * np.eye(K)
    d = np.linalg.solve(H, grad[..., None])[..., 0]
    f0 = cells.sum_n(l)
    best, best_a = f0.copy(), np.zeros(len(A))
    for a in (1.0, 0.5, 0.2):
        tA = A + a * d
        f = cells.sum_n(cell_loglik(_x(z, T, tA, cells), rho_c, cells))
        better = f > best
        best[better], best_a[better] = f[better], a
    return A + best_a[:, None] * d


def _laplace_cov(z, T, A, rho_c, cells, vz, lam, shell_h):
    K = A.shape[1]
    _, _, hh = cell_loglik(_x(z, T, A, cells), rho_c, cells, derivs=2)
    w = np.maximum(-hh, 1e-3)
    C = _design(A, cells)
    H = cells.sum_h(w[:, None, None] * C[:, :, None] * C[:, None, :])
    H[:, np.arange(1 + K), np.arange(1 + K)] += _prior_prec(lam, vz, shell_h, K)
    return np.linalg.inv(H)


RHO_GRID = 1 - np.logspace(-4.3, -0.7, 16)


def _rho_update(z, T, A, cells, n_shell):
    x = _x(z, T, A, cells)
    key = cells.shell * cells.n_cryst + cells.n
    best = np.full(n_shell * cells.n_cryst, -np.inf)
    rho = np.full(n_shell * cells.n_cryst, RHO_GRID[0])
    for r in RHO_GRID:
        s = np.bincount(key, weights=cell_loglik(x, (np.full(len(x), r), np.full(len(x), 1 - r * r)), cells),
                        minlength=len(best))
        better = s > best
        best[better], rho[better] = s[better], r
    return rho.reshape(n_shell, cells.n_cryst)


def _scale_update(z, T, A, D, beta, cells, n_shell, n_newton: int = 3):
    """Newton in (log D, log beta) per crystal and shell; geometric mean of D over crystals fixed at 1
    per shell (the common scale lives in z). Returns D, beta, and the per-shell factor moved into z."""
    x = _x(z, T, A, cells)
    key = cells.shell * cells.n_cryst + cells.n
    nk = n_shell * cells.n_cryst
    Df, bf = D.reshape(-1).copy(), beta.reshape(-1).copy()

    def tot(Dk, bk):
        return np.bincount(key, weights=cell_loglik(x, (Dk[key], bk[key]), cells), minlength=nk)

    for _ in range(n_newton):
        l, gu, gv, huu, hvv, huv = scale_derivs(x, Df[key], bf[key], cells)
        G = np.stack([np.bincount(key, gu, nk), np.bincount(key, gv, nk)], 1)
        H = -np.stack([np.stack([np.bincount(key, huu, nk), np.bincount(key, huv, nk)], 1),
                       np.stack([np.bincount(key, huv, nk), np.bincount(key, hvv, nk)], 1)], 1)
        ev = np.linalg.eigvalsh(H)
        H = H + np.maximum(1e-6 - ev.min(1), 0)[:, None, None] * np.eye(2)
        d = np.clip(np.linalg.solve(H, G[..., None])[..., 0], -1.0, 1.0)
        f0 = np.bincount(key, l, nk)
        best, ba = f0.copy(), np.zeros(nk)
        for a in (1.0, 0.5, 0.2):
            f = tot(Df * np.exp(a * d[:, 0]), np.maximum(bf * np.exp(a * d[:, 1]), 1e-7))
            better = f > best
            best[better], ba[better] = f[better], a
        Df, bf = Df * np.exp(ba * d[:, 0]), np.maximum(bf * np.exp(ba * d[:, 1]), 1e-7)
    D, beta = Df.reshape(n_shell, -1), bf.reshape(n_shell, -1)
    gm = np.exp(np.log(D).mean(1))
    return D / gm[:, None], beta, gm


def _nuisance_update(z, T, A, nu, ex: Explicit, cells: Cells, n_shell: int, max_iter: int = 40) -> dict:
    """Maximise sum l over all per-crystal nuisance parameters with the series held fixed.

    Constraints: log D centred over crystals per shell (the common scale lives in z) and alpha
    centred over crystals (the common amount of model lives in z). k_sol in (0, 0.8), B_sol in
    (5, 200) A^2.
    """
    import torch

    from phridge.contrib.intensity_ll.mli import log_likelihood_normal

    T_ = torch.float64
    x = torch.as_tensor(_x(z, T, A, cells))
    h, n = cells.h, cells.n
    sh = torch.as_tensor(cells.shell)
    nt = torch.as_tensor(n)
    q, s2 = torch.as_tensor(ex.q[h]), torch.as_tensor(ex.s2[h])
    ec, mre, mim = torch.as_tensor(ex.ec[h]), torch.as_tensor(ex.m_re[h]), torch.as_tensor(ex.m_im[h])
    gre, gim = (torch.as_tensor(v) for v in ex.g(h))
    Zo, sZ, cen = torch.as_tensor(cells.Zo), torch.as_tensor(cells.sZ), torch.as_tensor(cells.cen)

    def logit(v, lo, hi):
        f = np.clip((v - lo) / (hi - lo), 1e-4, 1 - 1e-4)
        return np.log(f / (1 - f))

    p = {"logD": torch.tensor(nu["logD"], dtype=T_, requires_grad=True),
         "logb": torch.tensor(nu["logb"], dtype=T_, requires_grad=True),
         "alpha": torch.tensor(nu["alpha"], dtype=T_, requires_grad=True),
         "lk": torch.tensor(logit(nu["ksol"], 0.0, 0.8), dtype=T_, requires_grad=True),
         "lb": torch.tensor(logit(nu["bsol"], 5.0, 200.0), dtype=T_, requires_grad=True),
         "ba": torch.tensor(nu["baniso"] / 10.0, dtype=T_, requires_grad=True),
         "gam": torch.tensor(nu.get("gamma", np.zeros(len(nu["alpha"]))), dtype=T_, requires_grad=True)}

    def unpack():
        logD = p["logD"] - p["logD"].mean(1, keepdim=True)
        alpha = p["alpha"] - p["alpha"].mean()
        gam = p["gam"] - p["gam"].mean()
        return (logD, p["logb"], alpha, 0.8 * torch.sigmoid(p["lk"]), 5.0 + 195.0 * torch.sigmoid(p["lb"]),
                10.0 * p["ba"], gam)

    m = len(x)
    if not ex.fit_alpha:
        p["alpha"] = torch.zeros_like(p["alpha"])          # fixed, not optimised
    opt = torch.optim.LBFGS([v for v in p.values() if v.requires_grad], max_iter=max_iter,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        total = 0.0
        for i0 in range(0, m, _CHUNK):
            sl = slice(i0, min(m, i0 + _CHUNK))
            logD, logb, alpha, ks, bs, ba, gam = unpack()
            D = torch.exp(logD[sh[sl], nt[sl]] - 0.25 * ba[nt[sl]] * q[sl])
            b = torch.exp(logb[sh[sl], nt[sl]])
            kap = ks[nt[sl]] * torch.exp(-0.25 * bs[nt[sl]] * s2[sl]) - \
                (ks[None, :] * torch.exp(-0.25 * s2[sl][:, None] * bs[None, :])).mean(1)
            ure = alpha[nt[sl]] * ec[sl] + kap * mre[sl] + gam[nt[sl]] * gre[sl]
            uim = kap * mim[sl] + gam[nt[sl]] * gim[sl]
            r = torch.sqrt((x[sl] + ure) ** 2 + uim**2 + 1e-10)
            v2 = D * D + b
            sA = (D / torch.sqrt(v2)).clamp(1e-4, 0.99995)
            ll = log_likelihood_normal(r, sA, Zo[sl] / v2, sZ[sl] / v2, cen[sl]) - torch.log(v2)
            loss = -ll.sum() / m
            loss.backward()
            total += float(loss.detach())
        return torch.tensor(total, dtype=T_)

    opt.step(closure)
    with torch.no_grad():
        out = unpack()
    return {k: v.detach().numpy().copy() for k, v in zip(NU_KEYS, out)}


def init_series(cells: Cells, z0, rho_c, K, n_shell):
    """Warm start: single-crystal Fisher-scoring residuals about z0, row-centred, truncated SVD."""
    x0 = z0[cells.h]
    _, g, hh = cell_loglik(x0, rho_c, cells, derivs=2)
    r = np.clip(g / np.maximum(-hh, 1e-2), -3, 3)
    R = np.zeros((cells.n_refl, cells.n_cryst))
    M = np.zeros_like(R)
    R[cells.h, cells.n] = r
    M[cells.h, cells.n] = 1
    R = np.where(M > 0, R - (R.sum(1) / M.sum(1))[:, None], 0.0)
    if K == 0:
        return np.zeros((cells.n_refl, 0)), np.zeros((cells.n_cryst, 0))
    Rc = R - R.mean(1, keepdims=True)
    _, _, Vt = np.linalg.svd(Rc, full_matrices=False)
    A = Vt[:K].T
    A = A - A.mean(0)
    A, _ = np.linalg.qr(A)
    return 0.5 * R @ A, A


def fit_series(Zo: np.ndarray, sZ: np.ndarray, obs: np.ndarray, cen: np.ndarray, shell: np.ndarray,
               ec: np.ndarray, sigma_g: np.ndarray, rho0: np.ndarray, K: int, *, mask: np.ndarray | None = None,
               options: SeriesOptions | None = None, verbose: bool = False, explicit: Explicit | None = None,
               nu0: dict | None = None) -> SeriesFit:
    """Fit common mean + K-term orthogonal series. ``mask`` (n_refl, n_cryst) restricts training cells."""
    o = options or SeriesOptions()
    n_shell = int(shell.max()) + 1
    cells = Cells.build(Zo, sZ, obs, cen, shell, mask)
    z0 = sigma_g[shell] * ec
    vz = np.where(cen, 1 - sigma_g[shell] ** 2, 0.5 * (1 - sigma_g[shell] ** 2))
    vz = np.maximum(vz, 1e-4)
    D, beta = rho0.copy(), 1 - rho0**2
    nu = None
    if explicit is not None:
        z0 = sigma_g[shell] * explicit.ec
        nu = {k: np.array(v, np.float64, copy=True) for k, v in nu0.items()}

    def sc():
        if nu is not None:
            return explicit_terms(nu, explicit, cells.h, cells.n, shell)
        return D[cells.shell, cells.n], beta[cells.shell, cells.n]

    z = z0.copy()
    if (o.free_scale or nu is not None) and o.update_rho:
        # scales first, with the mean alone: otherwise a series term along z takes a crystal's scale
        T0, A0 = np.zeros((len(z), 0)), np.zeros((cells.n_cryst, 0))
        for _ in range(3):
            for _ in range(2):
                z, _, _ = _theta_step(z, T0, A0, sc(), cells, z0, vz, np.ones(n_shell), shell)
            if nu is not None:
                nu = _nuisance_update(z, T0, A0, nu, explicit, cells, n_shell)
            else:
                D, beta, gm = _scale_update(z, T0, A0, D, beta, cells, n_shell)
                z = z * gm[shell]
    T, A = init_series(cells, z, sc(), K, n_shell)
    lam = np.array([max(float(np.mean(T[shell == s] ** 2)) if K else 1.0, 1e-4) for s in range(n_shell)])
    hist = []
    for it in range(o.n_outer):
        c_ = sc()
        for _ in range(o.n_inner):
            z, T, f = _theta_step(z, T, A, c_, cells, z0, vz, lam, shell)
            if K:
                A = _a_step(z, T, A, c_, cells)
                z, T, A = _constrain(z, T, A)
            hist.append(f)
            if verbose:
                print(f"  K={K} outer {it} objective {f:.2f}", flush=True)
        cov = _laplace_cov(z, T, A, c_, cells, vz, lam, shell)
        if K:
            lam = np.array([max(float(np.mean(np.sum(T[shell == s] ** 2, 1) +
                                              np.trace(cov[shell == s][:, 1:, 1:], axis1=1, axis2=2)) / K), 1e-5)
                            for s in range(n_shell)])
        if o.update_rho and it < o.n_outer - 1:
            if nu is not None:
                nu = _nuisance_update(z, T, A, nu, explicit, cells, n_shell)
            elif o.free_scale:
                D, beta, gm = _scale_update(z, T, A, D, beta, cells, n_shell)
                z, T = z * gm[shell], T * gm[shell][:, None]
                if K:
                    lam = lam * gm**2
            else:
                rho = _rho_update(z, T, A, cells, n_shell)
                D, beta = rho, 1 - rho**2
    c_ = sc()
    z, T, _ = _theta_step(z, T, A, c_, cells, z0, vz, lam, shell)
    cov = _laplace_cov(z, T, A, c_, cells, vz, lam, shell)
    if nu is not None:
        D, beta = np.exp(nu["logD"]), np.exp(nu["logb"])
    fit = SeriesFit(z, T, A, D, beta, lam, z0, vz, cov, hist, nu=nu, ex=explicit)
    return orthogonalise(fit)


def orthogonalise(fit: SeriesFit) -> SeriesFit:
    """Rotate within the K-space so the series is ordered by variance and the maps are orthogonal."""
    if fit.K == 0:
        return fit
    U, S, Vt = np.linalg.svd(fit.T, full_matrices=False)
    R = Vt.T                                   # T R has orthogonal columns; A R stays orthonormal
    fit.T, fit.A = fit.T @ R, fit.A @ R
    J = np.eye(1 + fit.K)
    J[1:, 1:] = R
    fit.cov = J.T @ fit.cov @ J
    sgn = np.where(np.abs(fit.A).max(0) > 0, np.sign(fit.A[np.argmax(np.abs(fit.A), 0), np.arange(fit.K)]), 1)
    fit.T, fit.A = fit.T * sgn, fit.A * sgn
    D = np.diag(np.concatenate([[1.0], sgn]))
    fit.cov = D @ fit.cov @ D
    return fit


def heldout_loglik(fit: SeriesFit, Zo, sZ, obs, cen, shell, held, n_gh: int = 9) -> np.ndarray:
    """Log predictive density of held-out cells: x_nh ~ N(c_n . theta_hat_h, c_n^T Cov_h c_n)."""
    h, n = np.nonzero(held & obs)
    c = np.concatenate([np.ones((len(h), 1)), fit.A[n]], 1)
    th = fit.theta()
    m = np.einsum("ik,ik->i", c, th[h])
    s = np.sqrt(np.maximum(np.einsum("ij,ijk,ik->i", c, fit.cov[h], c), 1e-12))
    u, w = np.polynomial.hermite.hermgauss(n_gh)
    fake = Cells(h, n, Zo[h, n].astype(np.float64), np.maximum(sZ[h, n], 1e-6), cen[h].astype(bool), shell[h],
                 np.array([0]), np.arange(len(h)), np.array([0]), 1, 1)
    sc = fit.cell_scale(h, n, shell)
    L = np.stack([cell_loglik(m + np.sqrt(2) * s * ui, sc, fake) for ui in u], 1)
    return np.log(np.sum(np.exp(L - L.max(1, keepdims=True)) * w, 1) / np.sqrt(np.pi)) + L.max(1)


def tweedie_stein(fit: SeriesFit, Zo, sZ, obs, cen, shell):
    """Per-reflection (1+K)-vector map coefficients (normalised units, along the model phase).

    Tweedie: theta_hat - theta_0 (posterior mean minus prior mean).
    Stein:   theta_hat + F_s^{-1} P (theta_hat - theta_0) - theta_0, with F_s the shell mean of the
             likelihood-only Fisher matrix at theta_hat: the prior shrinkage removed.
    """
    n_shell = int(shell.max()) + 1
    cells = Cells.build(Zo, sZ, obs, cen, shell)
    K = fit.K
    sc = fit.cell_scale(cells.h, cells.n, shell)
    _, _, hh = cell_loglik(_x(fit.z, fit.T, fit.A, cells), sc, cells, derivs=2)
    w = np.maximum(-hh, 1e-3)
    C = _design(fit.A, cells)
    F = cells.sum_h(w[:, None, None] * C[:, :, None] * C[:, None, :])
    Fs = np.stack([F[shell == s].mean(0) for s in range(n_shell)])
    th0 = np.zeros((len(fit.z), 1 + K))
    th0[:, 0] = fit.z0
    tw = fit.theta() - th0
    P = _prior_prec(fit.lam, fit.vz, shell, K)
    st = tw + np.linalg.solve(Fs[shell], (P * tw)[..., None])[..., 0]
    return tw, st


def free_crystal_loglik(fit: SeriesFit, Zo_n: np.ndarray, sZ_n: np.ndarray, obs_n: np.ndarray, cen: np.ndarray,
                        shell: np.ndarray, fit_rows: np.ndarray, eval_rows: np.ndarray, use_series: bool = True,
                        n_gh: int = 9, max_iter: int = 60) -> dict:
    """Predictive log likelihood of a crystal that took no part in ``fit``.

    The crystal's own parameters, D and beta per shell and (if ``use_series``) its K coefficients a,
    are fitted on ``fit_rows`` by maximising the predictive likelihood with the shared quantities
    integrated over their posterior, x = z + a.t ~ N(c.theta_hat, c^T Cov c), c = (1, a); the same
    predictive density is then evaluated on ``eval_rows``. Returns per-cell means and the parameters.
    """
    import torch

    from phridge.contrib.intensity_ll.mli import log_likelihood_normal

    K = fit.K if use_series else 0
    n_shell = int(shell.max()) + 1
    u_gh, w_gh = np.polynomial.hermite.hermgauss(n_gh)
    th = torch.as_tensor(fit.theta()[:, : 1 + K])
    cov = torch.as_tensor(fit.cov[:, : 1 + K, : 1 + K])

    ex = fit.ex

    def rows(m):
        r = np.nonzero(m & obs_n)[0]
        out = (r, torch.as_tensor(Zo_n[r]), torch.as_tensor(np.maximum(sZ_n[r], 1e-6)), torch.as_tensor(cen[r]),
               torch.as_tensor(shell[r]))
        if ex is not None:
            out = out + tuple(torch.as_tensor(v[r]) for v in (ex.ec, ex.m_re, ex.m_im, ex.s2, ex.q)) + \
                (torch.as_tensor(kappa_bar(fit.nu, ex.s2[r])),) + tuple(torch.as_tensor(v) for v in ex.g(r))
        return out

    def pred(params, data):
        r, Zo, sZ, cc, sh = data[:5]
        logD, logb, a = params[:3]
        c = torch.cat([torch.ones(1, dtype=torch.float64), a]) if K else torch.ones(1, dtype=torch.float64)
        m = th[r] @ c
        s = torch.sqrt(torch.clamp(torch.einsum("j,ijk,k->i", c, cov[r], c), min=1e-12))
        D, b = torch.exp(logD[sh]), torch.exp(logb[sh])
        ure = torch.zeros_like(m)
        uim = torch.zeros_like(m)
        if ex is not None and state["explicit"]:
            ec, mre, mim, s2_, q, kbar, gre, gim = data[5:]
            alpha, lk, lb, ba, gam = params[3:]
            D = D * torch.exp(-2.5 * ba * q)
            kap = 0.8 * torch.sigmoid(lk) * torch.exp(-0.25 * (5.0 + 195.0 * torch.sigmoid(lb)) * s2_) - kbar
            ure = alpha * ec + kap * mre + gam * gre
            uim = kap * mim + gam * gim
        s2 = D * D + b
        sA = (D / torch.sqrt(s2)).clamp(1e-4, 0.99995)
        out = []
        for ui, wi in zip(u_gh, w_gh):
            x = m + np.sqrt(2.0) * s * ui
            out.append(log_likelihood_normal(torch.sqrt((x + ure) ** 2 + uim**2 + 1e-10), sA, Zo / s2, sZ / s2, cc)
                       - torch.log(s2)
                       + np.log(wi / np.sqrt(np.pi)))
        return torch.logsumexp(torch.stack(out, 1), 1)

    logD = torch.zeros(n_shell, dtype=torch.float64, requires_grad=True)
    logb = torch.full((n_shell,), np.log(1e-3), dtype=torch.float64, requires_grad=True)
    a = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    params = [logD, logb, a]
    if ex is not None:
        k0 = float(np.clip(np.median(fit.nu["ksol"]) / 0.8, 1e-3, 1 - 1e-3))
        b0 = float(np.clip((np.median(fit.nu["bsol"]) - 5.0) / 195.0, 1e-3, 1 - 1e-3))
        params += [torch.zeros((), dtype=torch.float64, requires_grad=ex.fit_alpha),
                   torch.tensor(np.log(k0 / (1 - k0)), dtype=torch.float64, requires_grad=True),
                   torch.tensor(np.log(b0 / (1 - b0)), dtype=torch.float64, requires_grad=True),
                   torch.zeros((), dtype=torch.float64, requires_grad=True),
                   torch.zeros((), dtype=torch.float64, requires_grad=True)]
    dfit, deval = rows(fit_rows), rows(eval_rows)

    def run(free_params, rounds=2):
        for _ in range(rounds):
            opt = torch.optim.LBFGS(free_params, max_iter=max_iter, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                loss = -pred(params, dfit).mean()
                loss.backward()
                return loss

            opt.step(closure)
        with torch.no_grad():
            return float(pred(params, dfit).mean())

    # stage A: crystal scale, noise and series coefficients, explicit terms off
    state = {"explicit": False}
    base = [p_ for p_ in params[:3] if p_.numel()]
    fit_a = run(base)
    stages = {"A": fit_a}
    chosen = "A"
    if ex is not None:
        snap = [p_.detach().clone() for p_ in params]
        with torch.no_grad():
            ev_a = float(pred(params, deval).mean())
        # stage B: explicit terms on, warm start from stage A
        state["explicit"] = True
        fit_b = run(base + [p_ for p_ in params[3:] if p_.requires_grad])
        stages["B"] = fit_b
        with torch.no_grad():
            ev_b = float(pred(params, deval).mean())
        stages.update({"A_eval": ev_a, "B_eval": ev_b})
        if fit_b >= fit_a:
            chosen = "B"
        else:
            with torch.no_grad():
                for p_, v in zip(params, snap):
                    p_.copy_(v)
            state["explicit"] = False
    with torch.no_grad():
        ev = pred(params, deval)
        tr = pred(params, dfit)
    return {"eval_mean": float(ev.mean()), "fit_mean": float(tr.mean()), "n_eval": int(len(deval[0])),
            "stages": stages, "chosen": chosen,
            "a": a.detach().numpy().tolist(), "D": torch.exp(logD).detach().numpy().tolist(),
            "beta": torch.exp(logb).detach().numpy().tolist(),
            "explicit": ({"alpha": float(params[3]), "ksol": float(0.8 * torch.sigmoid(params[4])),
                          "bsol": float(5 + 195 * torch.sigmoid(params[5])), "baniso": float(10 * params[6]),
                          "gamma": float(params[7])}
                         if ex is not None else None)}
