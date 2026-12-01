"""Joint intensity likelihood of N ground-state crystals against one fixed model.

Stage 1, per crystal n (model coordinates and solvent mask fixed): an overall scale and an
anisotropic B on the model side, flat bulk solvent, and sigma_A per resolution shell,

    F_model,n(h) = k_n exp(-1/4 s^T B_n s) [F_c(h) + k_sol,n exp(-B_sol,n s^2 / 4) F_mask(h)],

fitted against the crystal's intensities with the single-crystal Rice likelihood
(Gaussian intensity errors). B_n is symmetrised over the Laue group. D_n follows from sigma_A
and the two Wilson scales.

Stage 2, all crystals together. Intensities are put on the model's absolute scale with
G_n(h) = k_n exp(-1/4 s^T B_n s) and normalised by a common Wilson scale. One shared latent
amplitude per reflection, the ground-state structure factor Z, carries what all crystals
have in common; each crystal adds its own deviation:

    Z ~ CN(sigma_g e_c, 1 - sigma_g^2)            (e_c: normalised model, shell sigma_g)
    E_n | Z ~ CN(rho_n Z, 1 - rho_n^2)            (rho_n: per crystal and shell)

so that a single crystal on its own sees sigma_A,n = rho_n sigma_g. Given |Z| = r the data
are independent across crystals and depend on r only (the intensity loses the phase), so the
phase integral is analytic (von Mises about the model phase) and one quadrature over r per
reflection gives the joint marginal likelihood, its posterior, and the multivariate Tweedie
coefficient

    E[Z | I_1 .. I_N] - sigma_g e_c,

the ground-state difference: what the model misses in every crystal, estimated from all of
them. sigma_g and rho_n are fitted per shell by EM on r (the complete-data variable).
Centric reflections use the real-valued analogue (two signs instead of a phase circle).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field


class GroundStateOptions(BaseModel):
    """Numerical settings for the joint ground-state likelihood."""

    model_config = {"extra": "forbid"}

    n_scan: int = Field(48, ge=8, description="coarse r grid per reflection, to place the window")
    n_fine: int = Field(40, ge=8, description="Gauss-Legendre nodes in r inside the window")
    window_logl: float = Field(30.0, gt=0, description="window: r where the log posterior is within this of its max")
    rho_grid: int = Field(17, ge=5, description="grid points for the per-crystal rho M-step (logit scale)")
    sigma_g_grid: int = Field(17, ge=5)
    em_iterations: int = Field(6, ge=1)
    chunk: int = Field(400, ge=1, description="reflections per likelihood batch")


# ------------------------------------------------------------------ single-crystal pieces
def _loglik_given_r(r: np.ndarray, rho: np.ndarray, Zo: np.ndarray, sZ: np.ndarray, cen: np.ndarray) -> np.ndarray:
    """log p(I_n | |Z| = r) for broadcastable arrays; the crystal's own spread integrated out.

    Uses the Rice-with-Gaussian-noise likelihood of ``mli`` with E_C -> r and sigma_A -> rho.
    """
    import torch

    from phridge.contrib.intensity_ll.mli import log_likelihood_normal

    shape = np.broadcast(r, rho, Zo, sZ, cen).shape
    t = lambda a: torch.as_tensor(np.broadcast_to(a, shape).reshape(-1).astype(np.float64))  # noqa: E731
    with torch.no_grad():
        ll = log_likelihood_normal(t(r), t(rho).clamp(1e-4, 0.9999), t(Zo), t(sZ).clamp(min=1e-6),
                                   torch.as_tensor(np.broadcast_to(cen, shape).reshape(-1)))
    return ll.numpy().reshape(shape)


def _log_prior_r(r: np.ndarray, a: np.ndarray, v: np.ndarray, cen: np.ndarray) -> np.ndarray:
    """log density of r = |Z| under Z ~ CN(a, v) (acentric, Rice) or N(a, v) real (centric)."""
    from scipy.special import i0e

    r = np.maximum(r, 1e-12)
    x = 2 * a * r / v
    acen = np.log(2 * r / v) - (r - a) ** 2 / v + np.log(i0e(x))           # log I0(x) - x folded in
    z1, z2 = (r - a) / np.sqrt(v), (r + a) / np.sqrt(v)
    cenl = np.logaddexp(-0.5 * z1**2, -0.5 * z2**2) - 0.5 * np.log(2 * np.pi * v)
    return np.where(cen, cenl, acen)


def _phase_mean(r: np.ndarray, a: np.ndarray, v: np.ndarray, cen: np.ndarray) -> np.ndarray:
    """E[Z e^{-i phi_c} | |Z| = r]: the in-phase mean given the radius (real, along the model phase)."""
    from scipy.special import i0e, i1e

    x = 2 * a * r / v
    acen = r * i1e(x) / np.maximum(i0e(x), 1e-300)
    cenm = r * np.tanh(a * r / v)
    return np.where(cen, cenm, acen)


def _gl(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    return x, w


@dataclass
class JointPosterior:
    """Per-reflection results of the joint likelihood."""

    logl: np.ndarray                 # joint marginal log likelihood
    z_inphase: np.ndarray            # E[Z e^{-i phi_c} | data]  (real)
    z_inphase_var: np.ndarray        # Var of the in-phase component (r-quadrature part)
    r_mean: np.ndarray
    nodes: Optional[np.ndarray] = None        # (n_refl, n_fine) r nodes
    post: Optional[np.ndarray] = None         # (n_refl, n_fine) normalised posterior weights
    extra: dict = field(default_factory=dict)


def joint_posterior(Zo: np.ndarray, sZ: np.ndarray, obs: np.ndarray, ec: np.ndarray, cen: np.ndarray,
                    sigma_g: np.ndarray, rho: np.ndarray, opts: Optional[GroundStateOptions] = None,
                    keep_nodes: bool = False) -> JointPosterior:
    """Joint posterior over r = |Z| for every reflection.

    Zo, sZ, obs, rho: (n_refl, n_cryst) normalised intensities, their errors, an observed mask and
    the per-crystal correlation; ec: (n_refl,) |normalised model|; sigma_g: (n_refl,).
    """
    o = opts or GroundStateOptions()
    n, _ = Zo.shape
    a = sigma_g * ec
    v = 1 - sigma_g**2
    out_ll, out_m, out_v, out_r = (np.empty(n) for _ in range(4))
    keep_r = np.empty((n, o.n_fine)) if keep_nodes else None
    keep_p = np.empty((n, o.n_fine)) if keep_nodes else None
    gx, gw = _gl(o.n_fine)
    for s0 in range(0, n, o.chunk):
        sl = slice(s0, min(n, s0 + o.chunk))
        Zc, Sc, Oc, Rc = Zo[sl], sZ[sl], obs[sl], rho[sl]
        ac, vc, cc = a[sl], v[sl], cen[sl]
        # coarse scan over the prior's support (the posterior cannot leave it): |a| +- 8 sqrt(v)
        sdv = np.sqrt(vc)
        rlo = np.maximum(np.abs(ac) - 8 * sdv, 0.0)
        rhi = np.abs(ac) + 8 * sdv + 1e-3
        grid = rlo[:, None] + np.linspace(0, 1, o.n_scan)[None, :] * (rhi - rlo)[:, None]
        grid = np.maximum(grid, 1e-6)
        lp = _log_prior_r(grid, ac[:, None], vc[:, None], cc[:, None])
        ll = np.where(Oc[:, None, :], _loglik_given_r(grid[:, :, None], Rc[:, None, :], Zc[:, None, :], Sc[:, None, :],
                                                       cc[:, None, None]), 0.0).sum(2)
        tot = lp + ll
        mx = tot.max(1, keepdims=True)
        inside = tot > mx - o.window_logl
        idx = np.arange(o.n_scan)[None, :]
        lo_i = np.where(inside, idx, o.n_scan).min(1)
        hi_i = np.where(inside, idx, -1).max(1)
        lo = grid[np.arange(grid.shape[0]), np.maximum(lo_i - 1, 0)]
        hi = grid[np.arange(grid.shape[0]), np.minimum(hi_i + 1, o.n_scan - 1)]
        lo = np.where(lo_i <= 1, rlo, lo)
        # fine Gauss-Legendre in the window
        rn = 0.5 * (hi - lo)[:, None] * (gx[None, :] + 1) + lo[:, None]
        wn = 0.5 * (hi - lo)[:, None] * gw[None, :]
        lpf = _log_prior_r(rn, ac[:, None], vc[:, None], cc[:, None])
        llf = np.where(Oc[:, None, :], _loglik_given_r(rn[:, :, None], Rc[:, None, :], Zc[:, None, :], Sc[:, None, :],
                                                        cc[:, None, None]), 0.0).sum(2)
        tf = lpf + llf + np.log(np.maximum(wn, 1e-300))
        m2 = tf.max(1, keepdims=True)
        w = np.exp(tf - m2)
        zsum = w.sum(1)
        out_ll[sl] = np.log(zsum) + m2[:, 0]
        p = w / zsum[:, None]
        g = _phase_mean(rn, ac[:, None], vc[:, None], cc[:, None])
        out_m[sl] = (p * g).sum(1)
        out_v[sl] = (p * g**2).sum(1) - out_m[sl] ** 2
        out_r[sl] = (p * rn).sum(1)
        if keep_nodes:
            keep_r[sl], keep_p[sl] = rn, p
    return JointPosterior(out_ll, out_m, out_v, out_r, keep_r, keep_p)


def _logit(x):
    return np.log(x / (1 - x))


def _expit(x):
    return 1 / (1 + np.exp(-x))


def fit_joint(Zo: np.ndarray, sZ: np.ndarray, obs: np.ndarray, ec: np.ndarray, cen: np.ndarray, shell: np.ndarray,
              n_shells: int, sigma_a_single: np.ndarray, opts: Optional[GroundStateOptions] = None,
              verbose: bool = True) -> dict:
    """EM for sigma_g (per shell) and rho (per crystal and shell) on the joint likelihood.

    sigma_a_single: (n_shells, n_cryst) single-crystal sigma_A, used to start: sigma_g at the
    largest, rho = sigma_A / sigma_g.
    """
    o = opts or GroundStateOptions()
    n_cryst = Zo.shape[1]
    sg = np.clip(np.nanmax(sigma_a_single, axis=1) ** 0.5, 0.3, 0.99)        # start: rho ~ sqrt(sigma_A)
    rho = np.clip(sigma_a_single / sg[:, None], 0.05, 0.995)
    history = []
    for it in range(o.em_iterations):
        post = joint_posterior(Zo, sZ, obs, ec, cen, sg[shell], rho[shell], o, keep_nodes=True)
        history.append(float(post.logl.sum()))
        if verbose:
            print(f"  EM {it}: joint log L {history[-1]:.1f}  sigma_g {np.round(sg, 3).tolist()}", flush=True)
        rn, p = post.nodes, post.post
        for s_ in range(n_shells):
            q = shell == s_
            if not q.any():
                continue
            # sigma_g: expected complete-data prior log density over r
            cand = _expit(np.linspace(_logit(max(sg[s_] - 0.3, 0.05)), _logit(min(sg[s_] + 0.08, 0.995)), o.sigma_g_grid))
            val = [float((p[q] * _log_prior_r(rn[q], (c * ec[q])[:, None], np.full((q.sum(), 1), 1 - c**2),
                                                  cen[q][:, None])).sum()) for c in cand]
            sg[s_] = cand[int(np.argmax(val))]
            # rho per crystal: expected log p(I_n | r, rho)
            lg = np.linspace(_logit(0.05), _logit(0.995), o.rho_grid)
            for k in range(n_cryst):
                ob = q & obs[:, k]
                if ob.sum() < 20:
                    continue
                vals = []
                for x in lg:
                    ll = _loglik_given_r(rn[ob], np.full((ob.sum(), 1), _expit(x)), Zo[ob, k][:, None], sZ[ob, k][:, None],
                                         cen[ob][:, None])
                    vals.append(float((p[ob] * ll).sum()))
                j = int(np.argmax(vals))
                xbest = lg[j]
                if 0 < j < len(lg) - 1:
                    y0, y1, y2 = vals[j - 1:j + 2]
                    den = y0 - 2 * y1 + y2
                    if den < 0:
                        xbest = lg[j] + 0.5 * (y0 - y2) / den * (lg[1] - lg[0])
                rho[s_, k] = _expit(xbest)
    post = joint_posterior(Zo, sZ, obs, ec, cen, sg[shell], rho[shell], o)
    history.append(float(post.logl.sum()))
    return {"sigma_g": sg, "rho": rho, "posterior": post, "loglik_history": history}


# ------------------------------------------------------------------ stage 1: per-crystal nuisance
def laue_rotations_cartesian(crystal_symmetry) -> np.ndarray:
    """Cartesian rotation matrices of the Laue group, for symmetrising an anisotropic B."""
    uc = crystal_symmetry.unit_cell()
    A = np.asarray(uc.orthogonalization_matrix(), np.float64).reshape(3, 3)
    Ai = np.linalg.inv(A)
    rots = []
    for op in crystal_symmetry.space_group().build_derived_laue_group().all_ops():
        r = np.asarray(op.r().as_double(), np.float64).reshape(3, 3)
        rots.append(A @ r @ Ai)
    return np.array(rots)


def fit_crystal_nuisance(I: np.ndarray, sI: np.ndarray, eps: np.ndarray, cen: np.ndarray, s_cart: np.ndarray,
                         fc: np.ndarray, fmask: np.ndarray, work: np.ndarray, shell: np.ndarray, n_shells: int,
                         rot_cart: np.ndarray, sigma_wilson: np.ndarray, max_iter: int = 60) -> dict:
    """Overall k, Laue-symmetric B tensor, k_sol, B_sol and sigma_A per shell for one crystal.

    Model and mask fixed. Maximises the single-crystal Rice likelihood (Gaussian intensity errors)
    on the work set. Returns the parameters, the scale G(h) = k exp(-1/4 s^T B s) and D per shell.
    """
    import torch

    from phridge.contrib.intensity_ll.mli import log_likelihood_normal, normalize

    T = lambda a, dt=torch.float64: torch.as_tensor(np.asarray(a), dtype=dt)  # noqa: E731
    I_t, sI_t, eps_t, sw_t = T(I), T(sI), T(eps), T(sigma_wilson)
    cen_t = torch.as_tensor(np.asarray(cen, bool))
    s_t = T(s_cart)
    s2_t = (s_t**2).sum(1)
    fc_t, fm_t = T(fc, torch.complex128), T(fmask, torch.complex128)
    R_t = T(rot_cart)
    sh_t = torch.as_tensor(np.asarray(shell), dtype=torch.long)
    w_t = torch.as_tensor(np.asarray(work, bool))

    k0 = float(np.sqrt(max(np.sum(I * np.abs(fc) ** 2) / max(np.sum(np.abs(fc) ** 4), 1e-12), 1e-8)))
    log_k = torch.tensor(np.log(k0), dtype=torch.float64, requires_grad=True)
    b6 = torch.zeros(6, dtype=torch.float64, requires_grad=True)
    lks = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    lbs = torch.tensor(-0.5, dtype=torch.float64, requires_grad=True)     # B_sol = 10 + 140 sigmoid
    lsa = torch.full((n_shells,), 1.4, dtype=torch.float64, requires_grad=True)     # sigma_A ~ 0.8

    def bmat():
        B = torch.stack([torch.stack([b6[0], b6[3], b6[4]]), torch.stack([b6[3], b6[1], b6[5]]),
                         torch.stack([b6[4], b6[5], b6[2]])])
        return (R_t.transpose(1, 2) @ B @ R_t).mean(0)

    def fmodel():
        B = bmat()
        q = (s_t * (s_t @ B.T)).sum(1)
        ks, bs = torch.sigmoid(lks), 10.0 + 140.0 * torch.sigmoid(lbs)
        return torch.exp(log_k) * torch.exp(-0.25 * q) * (fc_t + ks * torch.exp(-bs * s2_t / 4) * fm_t)

    def nll():
        sa = torch.sigmoid(lsa)[sh_t]
        Ec, _, Zo, sZ = normalize(torch.abs(fmodel()), I_t, sI_t, eps_t, sw_t, sa)
        ll = log_likelihood_normal(Ec[w_t], sa[w_t], Zo[w_t], sZ[w_t].clamp(min=1e-6), cen_t[w_t])
        return -ll.mean()

    for params in ([log_k, b6, lks, lbs], [log_k, b6, lks, lbs, lsa]):
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = nll()
            loss.backward()
            return loss

        opt.step(closure)
    with torch.no_grad():
        B = bmat().numpy()
        q = np.einsum("ni,ij,nj->n", s_cart, B, s_cart)
        G = float(torch.exp(log_k)) * np.exp(-0.25 * q)
        fmod = fmodel().numpy()
        sa_sh = torch.sigmoid(lsa).numpy()
        final = float(nll())
    D = np.array([sa_sh[s_] * np.sqrt(np.mean(eps[shell == s_] * sigma_wilson[shell == s_]) /
                                      max(np.mean(np.abs(fmod[shell == s_]) ** 2), 1e-30)) if np.any(shell == s_) else np.nan
                  for s_ in range(n_shells)])
    ev = np.linalg.eigvalsh(B)
    return {"k": float(np.exp(log_k.item())), "b_cart": B, "b_iso": float(np.trace(B) / 3), "b_aniso_spread": float(ev.max() - ev.min()),
            "k_sol": float(torch.sigmoid(lks)), "b_sol": float(10 + 140 * torch.sigmoid(lbs)), "sigma_a_shell": sa_sh, "D_shell": D,
            "G": G, "f_model": fmod, "nll_work_mean": final}


# ------------------------------------------------------------------ random components (factor analysis)
def crystal_residuals(Zo: np.ndarray, sZ: np.ndarray, obs: np.ndarray, z_shared: np.ndarray, rho: np.ndarray,
                      cen: np.ndarray) -> np.ndarray:
    """Per-crystal Tweedie residual about the shared ground state, along the model phase.

    For crystal n the prior is E_n ~ CN(rho_n Z_hat, 1 - rho_n^2) with Z_hat the shared posterior
    mean (in-phase, real); the residual is E[in-phase E_n | I_n] - rho_n Z_hat. NaN where unobserved.
    """
    from phridge.contrib.intensity_ll.twin import single_posterior

    n, k = Zo.shape
    X = np.full((n, k), np.nan)
    sgn = np.where(z_shared < 0, -1.0, 1.0)
    for j in range(k):
        o = obs[:, j]
        _, c = single_posterior(Zo[o, j], np.maximum(sZ[o, j], 1e-6), np.abs(z_shared[o]), rho[o, j], cen[o])
        X[o, j] = c * sgn[o]
    return X


@dataclass
class FactorFit:
    loadings: np.ndarray          # (n_cryst, K)
    psi: np.ndarray               # (n_cryst,) unique variances
    loglik: float
    history: list = field(default_factory=list)


def factor_analysis_em(X: np.ndarray, K: int, n_iter: int = 200, tol: float = 1e-6, seed: int = 0) -> FactorFit:
    """Gaussian factor analysis by EM: x_h = L f_h + e_h, f_h ~ N(0, I_K) random per reflection,
    e_h ~ N(0, diag psi). X: (n_refl, n_cryst), complete rows, centred and whitened by the caller."""
    n, p = X.shape
    S = X.T @ X / n
    rng = np.random.default_rng(seed)
    psi = np.diag(S).copy()
    if K == 0:
        return FactorFit(np.zeros((p, 0)), psi, _fa_loglik(S, np.zeros((p, 0)), psi, n))
    evals, evecs = np.linalg.eigh(S)
    L = evecs[:, ::-1][:, :K] * np.sqrt(np.maximum(evals[::-1][:K] - np.median(evals), 1e-3))
    L += 1e-3 * rng.standard_normal(L.shape)
    hist = []
    for _ in range(n_iter):
        Pi = 1 / psi
        M = np.eye(K) + (L.T * Pi) @ L
        Minv = np.linalg.inv(M)
        B = Minv @ (L.T * Pi)                 # E[f | x] = B x
        Ef = X @ B.T                          # (n, K)
        Eff = n * Minv + Ef.T @ Ef            # sum_h E[f f^T]
        L = (X.T @ Ef) @ np.linalg.inv(Eff)
        psi = np.maximum(np.diag(S - L @ (Ef.T @ X) / n), 1e-6)
        ll = _fa_loglik(S, L, psi, n)
        hist.append(ll)
        if len(hist) > 1 and abs(hist[-1] - hist[-2]) < tol * abs(hist[-1]):
            break
    return FactorFit(L, psi, hist[-1], hist)


def _fa_loglik(S: np.ndarray, L: np.ndarray, psi: np.ndarray, n: int) -> float:
    C = L @ L.T + np.diag(psi)
    sign, logdet = np.linalg.slogdet(C)
    return float(-0.5 * n * (S.shape[0] * np.log(2 * np.pi) + logdet + np.trace(np.linalg.solve(C, S))))


def fa_heldout_loglik(X: np.ndarray, fit: FactorFit) -> float:
    """Gaussian log likelihood of held-out rows under N(0, L L^T + diag psi)."""
    return _fa_loglik(X.T @ X / X.shape[0], fit.loadings, fit.psi, X.shape[0])


def factor_scores(X: np.ndarray, fit: FactorFit) -> np.ndarray:
    """E[f | x] per reflection (n_refl, K): the components in reflection space."""
    K = fit.loadings.shape[1]
    if K == 0:
        return np.zeros((X.shape[0], 0))
    Pi = 1 / fit.psi
    M = np.eye(K) + (fit.loadings.T * Pi) @ fit.loadings
    return X @ (np.linalg.solve(M, fit.loadings.T * Pi)).T
