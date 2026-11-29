"""Cross-fitted sigma_A and nu, their posterior, and a held-out audit of the Stein response.

The deposited model was refined against the work reflections, so nuisance parameters
are fitted on free reflections only. The free set is split into K folds, stratified by
resolution shell and centricity. On each training split the joint posterior of
(sigma_A per shell, nu) is evaluated on a grid in (logit sigma_A, log nu), with flat
priors in those coordinates; the held-out fold audits the fit:

* score form   R_score = E[c^2] / a
* curvature    R_curv  = a E[-d^2 log L / dE_C^2] / (4 sigma_A^2)   (centric: / sigma_A^2)

Under a correct model the two agree (information-matrix equality). Integration over
the posterior uses Gauss–Hermite nodes in logit sigma_A (per shell) and log nu, placed
from the grid posterior's mean and standard deviation; conditional on a node the prior
is Gaussian, so the Tweedie coefficient and the Stein identities hold node by node.

Everything here works in normalized units (E_C, Z_o, sigma_Z), as returned by
``mli.normalize``; sigma_A enters only through the grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import numpy as np
import torch
from pydantic import BaseModel, Field

Tensor = torch.Tensor
INF_NU = float("inf")


class NuisanceCVOptions(BaseModel):
    """Options for the cross-fitted nuisance posterior and audit."""

    model_config = {"extra": "forbid"}

    n_folds: int = Field(default=5, ge=2, description="Folds of the free set.")
    seed: int = Field(default=0, description="Seed for the fold assignment.")
    sigma_a_grid: list[float] = Field(
        default_factory=lambda: [float(x) for x in np.round(1 / (1 + np.exp(-np.linspace(-0.5, 4.5, 18))), 5)],
        description="sigma_A grid (uniform in logit sigma_A).",
    )
    nu_grid: list[float] = Field(
        default_factory=lambda: [3.0, 5.0, 8.0, 15.0, 40.0, INF_NU],
        description="nu grid (uniform-ish in log nu); inf is Gaussian noise.",
    )
    n_nodes: int = Field(default=3, ge=1, le=7, description="Gauss–Hermite nodes per integrated dimension.")
    quadrature: dict[str, Any] = Field(default_factory=dict, description="Forwarded to the mli likelihood.")
    batch: int = Field(default=20000, ge=100, description="Reflections per likelihood batch (memory).")


# ---------------------------------------------------------------- folds
def free_folds(r_free: np.ndarray, shell: np.ndarray, centric: np.ndarray, n_folds: int, seed: int = 0) -> np.ndarray:
    """Fold id 0..K-1 for free reflections, -1 for work; stratified by shell and centricity."""
    r_free, shell, centric = np.asarray(r_free, bool), np.asarray(shell), np.asarray(centric, bool)
    fold = np.full(r_free.size, -1, dtype=np.int64)
    rng = np.random.default_rng(seed)
    for s in np.unique(shell):
        for c in (False, True):
            idx = np.nonzero(r_free & (shell == s) & (centric == c))[0]
            rng.shuffle(idx)
            fold[idx] = np.arange(idx.size) % n_folds
    return fold


# ---------------------------------------------------------------- likelihood helpers
def _loglik(Ec: Tensor, sA: Tensor, Zo: Tensor, sZ: Tensor, cen: Tensor, nu: float, q: dict[str, Any]) -> Tensor:
    from phridge.contrib.intensity_ll.mli import log_likelihood_normal, log_likelihood_t

    keys_n = {"snr_strong", "n_hermite", "n_legendre", "k_window"}
    if not np.isfinite(nu):
        return log_likelihood_normal(Ec, sA, Zo, sZ, cen, **{k: v for k, v in q.items() if k in keys_n})
    return log_likelihood_t(Ec, sA, Zo, sZ, cen, nu, **{k: v for k, v in q.items() if k in keys_n | {"n_u"}})


def _batched(fn, n: int, batch: int) -> Tensor:
    return torch.cat([fn(slice(i, min(i + batch, n))) for i in range(0, n, batch)])


def grid_loglik(
    Ec: Tensor, Zo: Tensor, sZ: Tensor, centric: Tensor, opts: NuisanceCVOptions
) -> np.ndarray:
    """Per-reflection log L on the (sigma_A, nu) grid: array (N, n_sA, n_nu)."""
    from phridge.contrib.intensity_ll import mli

    saved = dict(mli._WARM)
    try:
        n = Ec.shape[0]
        out = np.empty((n, len(opts.sigma_a_grid), len(opts.nu_grid)))
        with torch.no_grad():
            for j, sa in enumerate(opts.sigma_a_grid):
                for k, nu in enumerate(opts.nu_grid):
                    def f(sl: slice) -> Tensor:
                        e = Ec[sl]
                        return _loglik(e, torch.full_like(e, sa), Zo[sl], sZ[sl], centric[sl], nu, opts.quadrature)
                    out[:, j, k] = _batched(f, n, opts.batch).cpu().numpy()
    finally:
        mli._WARM.clear()
        mli._WARM.update(saved)
    return out


# ---------------------------------------------------------------- posterior on the grid
@dataclass
class GridPosterior:
    """Per-shell posterior over the (sigma_A, nu) grid, for one nu mode."""

    shells: np.ndarray  # shell ids
    weights: np.ndarray  # (n_shell, n_sA, n_nu), normalised per shell
    sigma_a_grid: np.ndarray
    nu_grid: np.ndarray
    nu_mode: str
    info: dict[str, Any] = field(default_factory=dict)

    def sigma_a_moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Mean and sd of logit sigma_A per shell."""
        lg = np.log(self.sigma_a_grid / (1 - self.sigma_a_grid))
        w = self.weights.sum(axis=2)
        m = (w * lg).sum(1)
        return m, np.sqrt(np.maximum((w * lg**2).sum(1) - m**2, 0.0))

    def nu_moments(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per shell: mean and sd of log nu over finite nu, and the mass at nu = inf."""
        fin = np.isfinite(self.nu_grid)
        w = self.weights.sum(axis=1)
        p_inf = w[:, ~fin].sum(1)
        lnu = np.log(self.nu_grid[fin])
        wf = w[:, fin] / np.maximum(w[:, fin].sum(1, keepdims=True), 1e-300)
        m = (wf * lnu).sum(1)
        return m, np.sqrt(np.maximum((wf * lnu**2).sum(1) - m**2, 0.0)), p_inf


def grid_posterior(
    L: np.ndarray, shell: np.ndarray, sel: np.ndarray, sigma_a_grid: list[float], nu_grid: list[float],
    nu_mode: Literal["gaussian", "global", "per_shell"],
) -> GridPosterior:
    """Posterior from summed log L over the reflections in ``sel``.

    ``gaussian`` restricts to nu = inf; ``global`` shares one nu across shells
    (sigma_A marginalised per shell, then multiplied across shells); ``per_shell``
    gives each shell its own nu.
    """
    nu = np.asarray(nu_grid, float)
    sa = np.asarray(sigma_a_grid, float)
    shells = np.unique(shell)
    S = np.stack([L[sel & (shell == s)].sum(0) for s in shells])  # (n_shell, n_sA, n_nu)
    if nu_mode == "gaussian":
        if np.isfinite(nu).all():
            raise ValueError("nu_mode='gaussian' needs nu = inf in nu_grid")
        S = np.where(~np.isfinite(nu)[None, None, :], S, -np.inf)
    if nu_mode == "global":
        # p(nu) ∝ prod_s sum_sA exp(S_s); p(sA_s | nu) ∝ exp(S_s(sA, nu))
        m = S.max(axis=(1, 2), keepdims=True)
        marg = np.log(np.exp(S - m).sum(1)) + m[:, 0, :]  # (n_shell, n_nu)
        lp_nu = marg.sum(0)
        p_nu = np.exp(lp_nu - lp_nu.max())
        p_nu /= p_nu.sum()
        cond = np.exp(S - S.max(1, keepdims=True))
        cond /= cond.sum(1, keepdims=True)
        W = cond * p_nu[None, None, :]
    else:
        W = np.exp(S - S.max(axis=(1, 2), keepdims=True))
    W = np.nan_to_num(W)
    W /= W.sum(axis=(1, 2), keepdims=True)
    edge = float(np.mean((W.sum(2)[:, 0] + W.sum(2)[:, -1]) > 0.05))
    return GridPosterior(shells=shells, weights=W, sigma_a_grid=sa, nu_grid=nu, nu_mode=nu_mode,
                         info={"frac_shells_mass_at_sigma_a_edge": edge})


def nodes(post: GridPosterior, integrate: bool, n_nodes: int) -> list[tuple[float, np.ndarray, float]]:
    """(weight, sigma_A per shell, nu) nodes.

    ``integrate=False`` gives a single node at the posterior mean (logit sigma_A,
    log nu; nu = inf when most mass sits there). With ``integrate`` the nodes are
    Gauss–Hermite in logit sigma_A per shell times, for finite nu, Gauss–Hermite in
    log nu (global mode: shared; per-shell mode: the shell mean of log nu is used and
    its spread enters through the nodes of a global sd, a simplification).
    """
    m_s, sd_s = post.sigma_a_moments()
    if post.nu_mode == "gaussian":
        nu_nodes = [(1.0, INF_NU)]
    else:
        m_n, sd_n, p_inf = post.nu_moments()
        if post.nu_mode == "global":
            m_n, sd_n, p_inf = m_n[:1], sd_n[:1], p_inf[:1]
        mn, sdn, pinf = float(np.mean(m_n)), float(np.mean(sd_n)), float(np.mean(p_inf))
        if not integrate:
            nu_nodes = [(1.0, INF_NU if pinf > 0.5 else float(np.exp(mn)))]
        else:
            x, w = np.polynomial.hermite_e.hermegauss(n_nodes)
            w = w / w.sum()
            nu_nodes = [((1 - pinf) * wi, float(np.exp(mn + sdn * xi))) for xi, wi in zip(x, w)]
            if pinf > 1e-3:
                nu_nodes.append((pinf, INF_NU))
    if not integrate:
        sa_nodes = [(1.0, 1 / (1 + np.exp(-m_s)))]
    else:
        x, w = np.polynomial.hermite_e.hermegauss(n_nodes)
        w = w / w.sum()
        sa_nodes = [(wi, 1 / (1 + np.exp(-(m_s + sd_s * xi)))) for xi, wi in zip(x, w)]
    return [(ws * wn, sa, nu) for ws, sa in sa_nodes for wn, nu in nu_nodes]


# ---------------------------------------------------------------- node-wise coefficient and curvature
def coefficient_and_curvature(
    Ec: Tensor, sA: Tensor, Zo: Tensor, sZ: Tensor, centric: Tensor, nu: float, opts: NuisanceCVOptions
) -> tuple[Tensor, Tensor]:
    """Tweedie coefficient c = <E m> - sigma_A E_C and curvature -d^2 log L / dE_C^2, per reflection."""
    from phridge.contrib.intensity_ll import mli
    from phridge.contrib.intensity_ll.maps import posterior_moments

    saved = dict(mli._WARM)
    try:
        q = opts.quadrature
        keys = {"snr_strong", "n_hermite", "n_legendre", "k_window", "n_u"}

        def f(sl: slice) -> Tensor:
            e, a_, z_, s_, c_ = Ec[sl], sA[sl], Zo[sl], sZ[sl], centric[sl]
            with torch.no_grad():
                pm = posterior_moments(e, a_, z_, s_, c_, None if not np.isfinite(nu) else nu,
                                       **{k: v for k, v in q.items() if k in keys})
            c = pm.Em_mean - a_ * e
            x = e.clone().requires_grad_(True)
            ll = _loglik(x, a_, z_, s_, c_, nu, q)
            (g1,) = torch.autograd.grad(ll.sum(), x, create_graph=True)
            (g2,) = torch.autograd.grad(g1.sum(), x)
            return torch.stack([c.detach(), -g2.detach()])

        n = Ec.shape[0]
        out = torch.cat([f(slice(i, min(i + opts.batch, n))) for i in range(0, n, opts.batch)], dim=1)
    finally:
        mli._WARM.clear()
        mli._WARM.update(saved)
    return out[0], out[1]


def integrated_audit_terms(
    Ec: Tensor, Zo: Tensor, sZ: Tensor, centric: Tensor, shell: np.ndarray, node_list: list, shells: np.ndarray,
    opts: NuisanceCVOptions,
) -> dict[str, np.ndarray]:
    """Node-averaged c, a, and curvature-form response numerator per reflection."""
    shell_pos = {int(s): i for i, s in enumerate(shells)}
    pos = np.array([shell_pos[int(s)] for s in shell])
    cen_np = centric.cpu().numpy()
    c_bar = np.zeros(Ec.shape[0])
    a_bar = np.zeros(Ec.shape[0])
    rc_bar = np.zeros(Ec.shape[0])
    for w, sa_shell, nu in node_list:
        sa = torch.as_tensor(sa_shell[pos], dtype=Ec.dtype)
        c, k = coefficient_and_curvature(Ec, sa, Zo, sZ, centric, nu, opts)
        a = (1 - sa**2).numpy()
        san = sa.numpy()
        c_bar += w * c.numpy()
        a_bar += w * a
        rc_bar += w * np.where(cen_np, a * k.numpy() / san**2, a * k.numpy() / (4 * san**2))
    return {"c": c_bar, "a": a_bar, "r_curv": rc_bar}


def shell_audit(terms: dict[str, np.ndarray], shell: np.ndarray, centric: np.ndarray, sel: np.ndarray) -> list[dict]:
    """Per-shell score and curvature forms (acentric) with standard errors, over ``sel``."""
    rows = []
    score = terms["c"] ** 2 / terms["a"]
    for s in np.unique(shell):
        m = sel & (shell == s) & ~np.asarray(centric, bool)
        k = int(m.sum())
        if k < 2:
            continue
        rs, rc = score[m], terms["r_curv"][m]
        rows.append({"shell": int(s), "n": k, "R_score": float(rs.mean()), "R_curv": float(rc.mean()),
                     "se_score": float(rs.std() / np.sqrt(k)), "se_curv": float(rc.std() / np.sqrt(k))})
    return rows
