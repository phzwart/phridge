"""Ensemble series with random-effects coefficients and automatic relevance (docs/ensemble_series_workflow.md).

Per crystal n and reflection h, along the model phase:

    x_nh = z_h + t_h^T a_n,   a_n ~ N(0, Psi),  Psi = diag(psi_1..psi_K),
    z_h ~ N(sigma_g e_c, v_z),  t_h ~ N(0, I),

with the single-crystal Rice likelihood l_nh(x) (untied D, beta per crystal and shell). The
coefficients are integrated out by Laplace: per crystal a Newton step for a_n gives its posterior
mean and covariance V_n; the basis step for (z_h, t_h) uses the expected log likelihood to second
order, E_q[l(x)] ~ l(x_hat) + 1/2 l'' t^T V_n t (the E[a a^T] = a a^T + V term of factor-analysis EM);
psi_k = mean_n (a_nk^2 + V_n,kk) is the empirical-Bayes (ARD) update.

Implementation: during the fit a_n ~ N(0, I) and the relevance prior sits on the basis columns,
t_h ~ N(0, diag lam) (MacKay fixed point), with each coefficient's second moment renormalised to its
unit prior every round (otherwise t -> 0 and a -> infinity); on output the scale is moved back so
that a_n ~ N(0, Psi) with Psi = diag(lam) and t has unit prior.

Known limitation: the basis is a point estimate and beta is co-estimated, so unsupported columns
absorb per-crystal noise (beta is underestimated) and the relevance prior shrinks them only to about
the noise level. The rank is therefore chosen on held-out data, as the workflow prescribes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, Field

from phridge.contrib.intensity_ll.low_rank_series import (Cells, _prior_prec, _scale_update, _x, cell_loglik,
                                                          init_series)

W_FLOOR = 1e-3


class REOptions(BaseModel):
    """Numerical settings for the random-effects series fit."""

    model_config = {"extra": "forbid"}

    n_outer: int = Field(6, ge=1)
    n_inner: int = Field(2, ge=1)
    psi_floor: float = Field(1e-8, gt=0)
    update_scale: bool = True


@dataclass
class REFit:
    z: np.ndarray          # (nr,)
    T: np.ndarray          # (nr, K) basis, unit prior
    A: np.ndarray          # (N, K) posterior means of the coefficients
    V: np.ndarray          # (N, K, K) posterior covariances
    psi: np.ndarray        # (K,) coefficient variances (ARD)
    D: np.ndarray          # (n_shell, N)
    beta: np.ndarray       # (n_shell, N)
    z0: np.ndarray
    vz: np.ndarray
    cov: np.ndarray        # (nr, 1+K, 1+K) Laplace covariance of (z_h, t_h)
    history: list = field(default_factory=list)

    @property
    def K(self) -> int:
        return self.T.shape[1]

    def theta(self):
        return np.concatenate([self.z[:, None], self.T], 1)

    def explained(self) -> np.ndarray:
        """Variance of each term in x across crystals, averaged over reflections: psi_k * mean_h t_hk^2."""
        return self.psi * np.mean(self.T**2, 0)


def _a_step_re(z, T, A, psi, sc, cells, n_newton=2):
    K = T.shape[1]
    Pinv = 1.0 / psi
    for _ in range(n_newton):
        x = _x(z, T, A, cells)
        l, g, hh = cell_loglik(x, sc, cells, derivs=2)
        w = np.maximum(-hh, W_FLOOR)
        Tc = T[cells.h]
        grad = cells.sum_n(g[:, None] * Tc) - A * Pinv
        H = cells.sum_n(w[:, None, None] * Tc[:, :, None] * Tc[:, None, :]) + np.diag(Pinv)
        d = np.linalg.solve(H, grad[..., None])[..., 0]
        f0 = cells.sum_n(l) - 0.5 * np.sum(A**2 * Pinv, 1)
        best, ba = f0.copy(), np.zeros(len(A))
        for al in (1.0, 0.5, 0.2):
            tA = A + al * d
            f = cells.sum_n(cell_loglik(_x(z, T, tA, cells), sc, cells)) - 0.5 * np.sum(tA**2 * Pinv, 1)
            better = f > best
            best[better], ba[better] = f[better], al
        A = A + ba[:, None] * d
    _, _, hh = cell_loglik(_x(z, T, A, cells), sc, cells, derivs=2)
    w = np.maximum(-hh, W_FLOOR)
    Tc = T[cells.h]
    H = cells.sum_n(w[:, None, None] * Tc[:, :, None] * Tc[:, None, :]) + np.diag(Pinv)
    return A, np.linalg.inv(H), float(best.sum())


def _basis_terms(z, T, A, V, sc, cells, z0, vz, shell_h, lam):
    """Per-reflection gradient and Hessian of the expected log likelihood + prior in (z_h, t_h), t_h ~ N(0, diag lam)."""
    K = T.shape[1]
    x = _x(z, T, A, cells)
    l, g, hh = cell_loglik(x, sc, cells, derivs=2)
    w = np.maximum(-hh, W_FLOOR)
    C = np.concatenate([np.ones((len(cells.n), 1)), A[cells.n]], 1)
    P = _prior_prec(np.ones(int(shell_h.max()) + 1), vz, shell_h, K)
    P[:, 1:] = 1.0 / lam[None, :]
    th = np.concatenate([z[:, None], T], 1)
    th0 = np.zeros_like(th)
    th0[:, 0] = z0
    Vc = V[cells.n]                                            # (cells, K, K)
    wV = cells.sum_h(w[:, None, None] * Vc)                    # sum_n w V_n per reflection
    grad = cells.sum_h(g[:, None] * C) - P * (th - th0)
    grad[:, 1:] -= np.einsum("hij,hj->hi", wV, T)
    H = cells.sum_h(w[:, None, None] * C[:, :, None] * C[:, None, :])
    H[:, 1:, 1:] += wV
    H[:, np.arange(1 + K), np.arange(1 + K)] += P
    return l, w, grad, H, P, th0, wV


def _objective_basis(l, z, T, z0, vz, wV, shell_h, cells, lam):
    lp = -0.5 * (z - z0) ** 2 / vz - 0.5 * np.sum(T**2 / lam[None, :], 1)
    return cells.sum_h(l) + lp - 0.5 * np.einsum("hi,hij,hj->h", T, wV, T)


def _basis_step(z, T, A, V, sc, cells, z0, vz, shell_h, lam):
    l, w, grad, H, P, th0, wV = _basis_terms(z, T, A, V, sc, cells, z0, vz, shell_h, lam)
    d = np.linalg.solve(H, grad[..., None])[..., 0]
    f0 = _objective_basis(l, z, T, z0, vz, wV, shell_h, cells, lam)
    best, ba = f0.copy(), np.zeros(len(z))
    for al in (1.0, 0.5, 0.2):
        tz, tT = z + al * d[:, 0], T + al * d[:, 1:]
        f = _objective_basis(cell_loglik(_x(tz, tT, A, cells), sc, cells), tz, tT, z0, vz, wV, shell_h, cells, lam)
        better = f > best
        best[better], ba[better] = f[better], al
    return z + ba * d[:, 0], T + ba[:, None] * d[:, 1:], float(best.sum())


def _basis_cov(z, T, A, V, sc, cells, z0, vz, shell_h, lam):
    _, _, _, H, _, _, _ = _basis_terms(z, T, A, V, sc, cells, z0, vz, shell_h, lam)
    return np.linalg.inv(H)


def laplace_marginal(z, T, A, V, psi, sc, cells) -> float:
    """sum_n [ sum_h l(x_hat) - 1/2 a^T Psi^-1 a - 1/2 log det(Psi H_n) ], H_n = V_n^-1 (the crystal marginals)."""
    l = cell_loglik(_x(z, T, A, cells), sc, cells)
    quad = 0.5 * np.sum(A**2 / psi, 1)
    _, ld = np.linalg.slogdet(V)
    return float(np.sum(cells.sum_n(l) - quad + 0.5 * ld - 0.5 * np.sum(np.log(psi))))


def fit_re_series(Zo: np.ndarray, sZ: np.ndarray, obs: np.ndarray, cen: np.ndarray, shell: np.ndarray,
                  ec: np.ndarray, sigma_g: np.ndarray, rho0: np.ndarray, K: int, *, mask: np.ndarray | None = None,
                  options: REOptions | None = None, verbose: bool = False) -> REFit:
    o = options or REOptions()
    n_shell = int(shell.max()) + 1
    cells = Cells.build(Zo, sZ, obs, cen, shell, mask)
    z0 = sigma_g[shell] * ec
    vz = np.maximum(np.where(cen, 1 - sigma_g[shell] ** 2, 0.5 * (1 - sigma_g[shell] ** 2)), 1e-4)
    D, beta = rho0.copy(), 1 - rho0**2

    def sc():
        return D[cells.shell, cells.n], beta[cells.shell, cells.n]

    from phridge.contrib.intensity_ll.low_rank_series import _theta_step
    z = z0.copy()
    T0, A0 = np.zeros((len(z), 0)), np.zeros((cells.n_cryst, 0))
    if o.update_scale:
        for _ in range(3):
            for _ in range(2):
                z, _, _ = _theta_step(z, T0, A0, sc(), cells, z0, vz, np.ones(n_shell), shell)
            D, beta, gm = _scale_update(z, T0, A0, D, beta, cells, n_shell)
            z = z * gm[shell]
    # initial basis from the truncated SVD of single-crystal residuals; coefficients unit variance
    Tr, Ar = init_series(cells, z, sc(), K, n_shell)
    U, S, Wt = np.linalg.svd(Tr @ Ar.T, full_matrices=False)
    N = cells.n_cryst
    A = Wt[:K].T * np.sqrt(N)
    T = U[:, :K] * S[:K] / np.sqrt(N)
    lam = np.maximum(np.mean(T**2, 0), 1e-6)
    ones = np.ones(K)
    V = np.repeat(np.eye(K)[None] * 0.1, N, 0)
    hist = []
    for it in range(o.n_outer):
        for _ in range(o.n_inner):
            A, V, _ = _a_step_re(z, T, A, ones, sc(), cells)
            z, T, _ = _basis_step(z, T, A, V, sc(), cells, z0, vz, shell, lam)
        A, V, _ = _a_step_re(z, T, A, ones, sc(), cells)
        # fix the scale: each coefficient's second moment equals its unit prior (else t -> 0, a -> infinity)
        sk = np.sqrt(np.mean(A**2 + np.diagonal(V, axis1=1, axis2=2), 0))
        A, T = A / sk, T * sk
        V = V / sk[None, :, None] / sk[None, None, :]
        lam = lam * sk**2
        cov = _basis_cov(z, T, A, V, sc(), cells, z0, vz, shell, lam)
        # ARD on the basis columns (the side with one value per reflection), MacKay fixed point:
        # gamma_k = sum_h (1 - var_hk / lam_k) well-determined values, lam_k = sum_h t_hk^2 / gamma_k
        var_t = np.diagonal(cov, axis1=1, axis2=2)[:, 1:]
        gamma = np.maximum(np.sum(1 - var_t / lam[None, :], 0), 1e-6)
        lam = np.maximum(np.sum(T**2, 0) / gamma, o.psi_floor)
        if o.update_scale and it < o.n_outer - 1:
            D, beta, gm = _scale_update(z, T, A, D, beta, cells, n_shell)
            z, T = z * gm[shell], T * gm[shell][:, None]
            lam = lam * np.mean(gm**2)
        lm = laplace_marginal(z, T, A, V, ones, sc(), cells)
        hist.append(lm)
        if verbose:
            print(f"  RE outer {it}: Laplace marginal (a-part) {lm:.1f}  lambda {np.round(lam, 5).tolist()}", flush=True)
    A, V, _ = _a_step_re(z, T, A, ones, sc(), cells)
    cov = _basis_cov(z, T, A, V, sc(), cells, z0, vz, shell, lam)
    # report with unit-variance basis: t' = t / sqrt(lam), a' = sqrt(lam) a ~ N(0, diag lam) = N(0, Psi_a)
    r = np.sqrt(lam)
    T, A = T / r, A * r
    V = V * r[None, :, None] * r[None, None, :]
    J = np.concatenate([[1.0], 1 / r])
    cov = cov * J[None, :, None] * J[None, None, :]
    psi = lam
    order = np.argsort(psi * np.mean(T**2, 0))[::-1]
    T, A, psi, V = T[:, order], A[:, order], psi[order], V[:, order][:, :, order]
    Jo = np.concatenate([[0], 1 + order])
    cov = cov[:, Jo][:, :, Jo]
    return REFit(z, T, A, V, psi, D, beta, z0, vz, cov, hist)


def heldout_loglik_re(fit: REFit, Zo, sZ, obs, cen, shell, held, n_gh: int = 9) -> np.ndarray:
    """Held-out cells: x ~ N(z + t^T a_hat, c^T Cov_h c + t_h^T V_n t_h)."""
    h, n = np.nonzero(held & obs)
    c = np.concatenate([np.ones((len(h), 1)), fit.A[n]], 1)
    m = np.einsum("ik,ik->i", c, fit.theta()[h])
    s2 = np.einsum("ij,ijk,ik->i", c, fit.cov[h], c) + np.einsum("ij,ijk,ik->i", fit.T[h], fit.V[n], fit.T[h])
    s = np.sqrt(np.maximum(s2, 1e-12))
    cells = Cells(h, n, Zo[h, n].astype(np.float64), np.maximum(sZ[h, n], 1e-6), cen[h].astype(bool), shell[h],
                  np.array([0]), np.arange(len(h)), np.array([0]), 1, 1)
    sc = (fit.D[shell[h], n], fit.beta[shell[h], n])
    u, w = np.polynomial.hermite.hermgauss(n_gh)
    L = np.stack([cell_loglik(m + np.sqrt(2) * s * ui, sc, cells) for ui in u], 1)
    mx = L.max(1, keepdims=True)
    return np.log(np.sum(np.exp(L - mx) * w, 1) / np.sqrt(np.pi)) + mx[:, 0]


def free_crystal_re(fit: REFit, Zo_n, sZ_n, obs_n, cen, shell, fit_rows, eval_rows, use_series: bool = True,
                    n_gh: int = 9, max_iter: int = 60) -> dict:
    """A crystal outside the fit: D, beta per shell and a (prior N(0, Psi)) on fit_rows; predictive on eval_rows
    with x ~ N(z + t^T a_hat, c^T Cov c + t^T V t), V the Laplace covariance of a."""
    import torch

    from phridge.contrib.intensity_ll.mli import log_likelihood_normal

    K = fit.K if use_series else 0
    n_shell = int(shell.max()) + 1
    u_gh, w_gh = np.polynomial.hermite.hermgauss(n_gh)
    th = torch.as_tensor(fit.theta()[:, : 1 + K])
    cov = torch.as_tensor(fit.cov[:, : 1 + K, : 1 + K])
    Tt = torch.as_tensor(fit.T[:, :K])
    pinv = torch.as_tensor(1.0 / fit.psi[:K])

    def rows(m):
        r = np.nonzero(m & obs_n)[0]
        return (r, torch.as_tensor(Zo_n[r]), torch.as_tensor(np.maximum(sZ_n[r], 1e-6)), torch.as_tensor(cen[r]),
                torch.as_tensor(shell[r]))

    def pred(logD, logb, a, data, Va=None):
        r, Zo, sZ, cc, sh = data
        c = torch.cat([torch.ones(1, dtype=torch.float64), a])
        m = th[r] @ c
        v = torch.einsum("j,ijk,k->i", c, cov[r], c)
        if Va is not None and K:
            v = v + torch.einsum("ij,jk,ik->i", Tt[r], Va, Tt[r])
        s = torch.sqrt(torch.clamp(v, min=1e-12))
        D, b = torch.exp(logD[sh]), torch.exp(logb[sh])
        s2 = D * D + b
        sA = (D / torch.sqrt(s2)).clamp(1e-4, 0.99995)
        out = [log_likelihood_normal(torch.sqrt((m + np.sqrt(2.0) * s * ui) ** 2 + 1e-10), sA, Zo / s2, sZ / s2, cc)
               - torch.log(s2) + np.log(wi / np.sqrt(np.pi)) for ui, wi in zip(u_gh, w_gh)]
        return torch.logsumexp(torch.stack(out, 1), 1)

    logD = torch.zeros(n_shell, dtype=torch.float64, requires_grad=True)
    logb = torch.full((n_shell,), np.log(1e-3), dtype=torch.float64, requires_grad=True)
    a = torch.zeros(K, dtype=torch.float64, requires_grad=True)
    dfit, deval = rows(fit_rows), rows(eval_rows)

    def objective():
        o = -pred(logD, logb, a, dfit).sum()
        if K:
            o = o + 0.5 * torch.sum(a * a * pinv)
        return o

    params = [logD, logb] + ([a] if K else [])
    for _ in range(2):
        opt = torch.optim.LBFGS(params, max_iter=max_iter, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = objective() / len(dfit[0])
            loss.backward()
            return loss

        opt.step(closure)
    Va = None
    if K:
        a_det = a.detach().clone()
        H = torch.autograd.functional.hessian(
            lambda aa: -pred(logD.detach(), logb.detach(), aa, dfit).sum() + 0.5 * torch.sum(aa * aa * pinv), a_det)
        H = 0.5 * (H + H.T)
        ev, evec = torch.linalg.eigh(H)
        Va = (evec / torch.clamp(ev, min=1e-6)) @ evec.T
    with torch.no_grad():
        ev_ = pred(logD, logb, a, deval, Va)
    return {"eval_mean": float(ev_.mean()), "n_eval": int(len(deval[0])), "a": a.detach().numpy().tolist(),
            "a_sd": (np.sqrt(np.diag(Va.numpy())).tolist() if Va is not None else []),
            "D": torch.exp(logD).detach().numpy().tolist(), "beta": torch.exp(logb).detach().numpy().tolist()}


def augment_with_wobble(fit: REFit, W: np.ndarray) -> REFit:
    """Frozen basis plus wobble modes as extra random-effect columns with unit prior.

    ``W`` (nr, J): modes of the common mean's spread across refits on resampled crystals, scaled so that
    b ~ N(0, I) reproduces that spread; x gains w_h^T b, coupling all reflections of a crystal. The basis
    vectors' own spread enters x multiplied by the coefficients, which are small, and is left out.
    """
    J = W.shape[1]
    T = np.concatenate([fit.T, W], 1)
    psi = np.concatenate([fit.psi, np.ones(J)])
    K = fit.K
    cov = np.zeros((fit.cov.shape[0], 1 + K + J, 1 + K + J))
    cov[:, : 1 + K, : 1 + K] = fit.cov
    V = np.zeros((fit.V.shape[0], K + J, K + J))
    V[:, :K, :K] = fit.V
    V[:, K:, K:] = np.eye(J)
    return REFit(fit.z, T, np.concatenate([fit.A, np.zeros((len(fit.A), J))], 1), V, psi, fit.D, fit.beta,
                 fit.z0, fit.vz, cov, list(fit.history))


def crystal_fit_re(fit: REFit, Zo_n, sZ_n, obs_n, cen, shell, rows, delta: np.ndarray | None = None,
                   n_gh: int = 7, max_iter: int = 50, init: dict | None = None, n_rounds: int = 2) -> dict:
    """One crystal against a frozen basis: D, beta per shell, coefficients a ~ N(0, Psi) and, with ``delta``
    (complex, model-phase frame), an occupancy q in [0, 1] for the offset q * delta.

    Objective: sum_rows log int exp l(x + q delta) N(x; z + t^T a, c^T Cov c) dx - 1/2 a^T Psi^-1 a.
    Returns the objective at the optimum (for likelihood ratios), a, its Laplace sd, D, beta, q.
    """
    import torch

    from phridge.contrib.intensity_ll.mli import log_likelihood_normal

    K = fit.K
    n_shell = int(shell.max()) + 1
    u_gh, w_gh = np.polynomial.hermite.hermgauss(n_gh)
    r = np.nonzero(rows & obs_n)[0]
    th = torch.as_tensor(fit.theta()[r])
    cov = torch.as_tensor(fit.cov[r])
    Zo, sZ = torch.as_tensor(Zo_n[r]), torch.as_tensor(np.maximum(sZ_n[r], 1e-6))
    cc, sh = torch.as_tensor(cen[r]), torch.as_tensor(shell[r])
    pinv = torch.as_tensor(1.0 / fit.psi)
    dre = torch.as_tensor(delta.real[r]) if delta is not None else None
    dim = torch.as_tensor(delta.imag[r]) if delta is not None else None
    T64 = torch.float64
    logD = torch.tensor(np.log(init["D"]) if init else np.zeros(n_shell), dtype=T64, requires_grad=True)
    logb = torch.tensor(np.log(init["beta"]) if init else np.full(n_shell, np.log(1e-3)), dtype=T64,
                        requires_grad=True)
    a = torch.tensor(np.array(init["a"]) if init else np.zeros(K), dtype=T64, requires_grad=True)
    lq = torch.tensor(-3.0, dtype=T64, requires_grad=True)

    def objective(logD_, logb_, a_, lq_):
        c = torch.cat([torch.ones(1, dtype=T64), a_])
        m = th @ c
        s = torch.sqrt(torch.clamp(torch.einsum("j,ijk,k->i", c, cov, c), min=1e-12))
        D, b = torch.exp(logD_[sh]), torch.exp(logb_[sh])
        s2 = D * D + b
        sA = (D / torch.sqrt(s2)).clamp(1e-4, 0.99995)
        if dre is not None:
            q = torch.sigmoid(lq_)
            ure, uim = q * dre, q * dim
        else:
            ure = uim = torch.zeros_like(m)
        out = [log_likelihood_normal(torch.sqrt((m + np.sqrt(2.0) * s * ui + ure) ** 2 + uim**2 + 1e-10), sA,
                                     Zo / s2, sZ / s2, cc) - torch.log(s2) + np.log(wi / np.sqrt(np.pi))
               for ui, wi in zip(u_gh, w_gh)]
        return torch.logsumexp(torch.stack(out, 1), 1).sum() - 0.5 * torch.sum(a_ * a_ * pinv)

    params = [logD, logb, a] + ([lq] if delta is not None else [])
    for _ in range(n_rounds):
        opt = torch.optim.LBFGS(params, max_iter=max_iter, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = -objective(logD, logb, a, lq) / len(r)
            loss.backward()
            return loss

        opt.step(closure)
    a_det = a.detach().clone()
    H = torch.autograd.functional.hessian(lambda aa: -objective(logD.detach(), logb.detach(), aa, lq.detach()), a_det)
    H = 0.5 * (H + H.T)
    ev, evec = torch.linalg.eigh(H)
    Va = ((evec / torch.clamp(ev, min=1e-9)) @ evec.T).numpy()
    with torch.no_grad():
        obj = float(objective(logD, logb, a, lq))
    return {"objective": obj, "a": a.detach().numpy(), "Va": Va, "D": torch.exp(logD).detach().numpy(),
            "beta": torch.exp(logb).detach().numpy(),
            "q": float(torch.sigmoid(lq)) if delta is not None else 0.0, "n": int(len(r))}


def crystal_score(fit: REFit, Zo_n, sZ_n, obs_n, cen, shell, rows, params: dict, n_gh: int = 7) -> np.ndarray:
    """Per-reflection score of the crystal objective for a complex offset u (model-phase frame) at u = 0,
    at given D, beta, a: returns c = dl/du_re + i dl/du_im on all rows (0 where not used)."""
    import torch

    from phridge.contrib.intensity_ll.mli import log_likelihood_normal

    u_gh, w_gh = np.polynomial.hermite.hermgauss(n_gh)
    r = np.nonzero(rows & obs_n)[0]
    T64 = torch.float64
    th = torch.as_tensor(fit.theta()[r])
    cov = torch.as_tensor(fit.cov[r])
    Zo, sZ = torch.as_tensor(Zo_n[r]), torch.as_tensor(np.maximum(sZ_n[r], 1e-6))
    cc, sh = torch.as_tensor(cen[r]), torch.as_tensor(shell[r])
    c = torch.as_tensor(np.concatenate([[1.0], params["a"]]))
    m = th @ c
    s = torch.sqrt(torch.clamp(torch.einsum("j,ijk,k->i", c, cov, c), min=1e-12))
    D, b = torch.as_tensor(params["D"])[sh], torch.as_tensor(params["beta"])[sh]
    s2 = D * D + b
    sA = (D / torch.sqrt(s2)).clamp(1e-4, 0.99995)
    ure = torch.zeros(len(r), dtype=T64, requires_grad=True)
    uim = torch.zeros(len(r), dtype=T64, requires_grad=True)
    out = [log_likelihood_normal(torch.sqrt((m + np.sqrt(2.0) * s * ui + ure) ** 2 + uim**2 + 1e-10), sA,
                                 Zo / s2, sZ / s2, cc) - torch.log(s2) + np.log(wi / np.sqrt(np.pi))
           for ui, wi in zip(u_gh, w_gh)]
    torch.logsumexp(torch.stack(out, 1), 1).sum().backward()
    g = np.zeros(len(Zo_n), complex)
    g[r] = ure.grad.numpy() + 1j * uim.grad.numpy()
    return g
