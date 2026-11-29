"""Maximum-entropy reconstruction of the unmodelled density against the intensity likelihood.

Following the maximum-entropy treatment of the unknown part of a structure (Bricogne;
Roversi, Blanc, Vonrhein, Evans and Bricogne), the density missing from the model is a
non-negative field rho on the unit-cell grid, added to the model's structure factors,

    F(h) = F_model(h) + k * F_rho(h),

with F_rho the structure factors of the space-group-symmetrised rho and k the model's
overall scale. rho minimises

    J(rho) = NLL_work(F) + alpha * sum_x [ rho log(rho / m) - rho + m ] dV

where NLL is the ``ml_i`` intensity likelihood with the current sigma_A (so the model-error
variance stays in the prior), and m is the prior prejudice: a level ``m0`` in a shell
between ``r_inner`` and ``r_outer`` around the model atoms, where waters, ligands and
alternate conformers can sit, and ``m0 * floor`` elsewhere, blurred by the Wilson B. Where
the data carry no information rho relaxes to m; it never goes negative. alpha is chosen by
the gain in free-set log-likelihood (``select_alpha``).

The fitted F_rho can serve two ways: as a detection map (rho itself), and as part of the
prior mean of the Stein construction (mu' = F_model + k F_rho), which needs cross-fitting
so the density used at a reflection was not fitted to it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch
from pydantic import BaseModel, Field

Tensor = torch.Tensor


class MaxEntOptions(BaseModel):
    """Options for the maximum-entropy reconstruction."""

    model_config = {"extra": "forbid"}

    m0: float = Field(default=0.02, gt=0.0, description="Prejudice level inside the envelope shell (e/A^3).")
    floor: float = Field(default=1e-3, gt=0.0, lt=1.0, description="Prejudice outside the shell, relative to m0.")
    r_inner: float = Field(default=1.6, ge=0.0, description="Shell starts this far from model atoms (A).")
    r_outer: float = Field(default=6.0, gt=0.0, description="Shell ends this far from model atoms (A).")
    resolution_factor: float = Field(default=1.0 / 3.0, gt=0.0, le=0.5, description="Grid spacing over d_min.")
    max_iter: int = Field(default=60, ge=1, description="L-BFGS iterations.")
    blur_b: Optional[float] = Field(default=None, ge=0.0, description="Prejudice blur B (A^2); None = Wilson B.")
    rho_max: float = Field(default=10.0, gt=0.0, description="Upper bound on rho (e/A^3); keeps exp(u) finite.")


@dataclass
class Prejudice:
    m: np.ndarray  # (nx, ny, nz) prejudice density
    shell: np.ndarray  # bool, inside the envelope shell
    n_real: tuple[int, int, int]
    volume: float


@dataclass
class MaxEntResult:
    rho: np.ndarray  # fitted density on the grid
    f_rho: np.ndarray  # (N,) complex structure factors of the symmetrised rho, electrons
    alpha: float
    nll_work: float
    nll_free: float
    nll_work_start: float
    nll_free_start: float
    electrons_added: float
    info: dict[str, Any] = field(default_factory=dict)


def symmetry_ops(cs) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(np.array(op.r().as_double()).reshape(3, 3), np.array(op.t().as_double()))
            for op in cs.space_group().all_ops()]


def grid_for(cs, d_min: float, resolution_factor: float) -> tuple[int, int, int]:
    from cctbx import maptbx

    g = maptbx.crystal_gridding(unit_cell=cs.unit_cell(), d_min=d_min, resolution_factor=resolution_factor,
                                space_group_info=cs.space_group_info())
    return tuple(int(x) for x in g.n_real())


def _expanded_sites(sites_cart: np.ndarray, cs) -> np.ndarray:
    """All symmetry copies and the 26 neighbouring lattice images, Cartesian."""
    uc = cs.unit_cell()
    frac = np.array([uc.fractionalize(tuple(x)) for x in sites_cart])
    orth = np.array(uc.orthogonalization_matrix()).reshape(3, 3)
    out = []
    for R, t in symmetry_ops(cs):
        f = frac @ R.T + t
        f -= np.floor(f)
        for shift in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).reshape(3, -1).T:
            out.append((f + shift) @ orth.T)
    return np.concatenate(out)


def grid_cart(cs, n_real: tuple[int, int, int]) -> np.ndarray:
    orth = np.array(cs.unit_cell().orthogonalization_matrix()).reshape(3, 3)
    axes = [np.arange(n) / n for n in n_real]
    f = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return f @ orth.T


def distance_to_sites(sites_cart: np.ndarray, cs, n_real: tuple[int, int, int]) -> np.ndarray:
    """Distance from every grid point to the nearest atom (all symmetry copies), A."""
    from scipy.spatial import cKDTree

    tree = cKDTree(_expanded_sites(sites_cart, cs))
    d, _ = tree.query(grid_cart(cs, n_real), k=1, distance_upper_bound=50.0)
    return d.reshape(n_real)


def build_prejudice(sites_cart: np.ndarray, cs, d_min: float, wilson_b: float, opts: MaxEntOptions) -> Prejudice:
    n_real = grid_for(cs, d_min, opts.resolution_factor)
    dist = distance_to_sites(sites_cart, cs, n_real)
    shell = (dist > opts.r_inner) & (dist < opts.r_outer)
    m = np.where(shell, opts.m0, opts.m0 * opts.floor).astype(np.float64)
    b = wilson_b if opts.blur_b is None else opts.blur_b
    if b > 0:  # Gaussian blur by exp(-B s^2 / 4) in reciprocal space
        recip = np.array(cs.unit_cell().fractionalization_matrix()).reshape(3, 3)
        freqs = np.meshgrid(*[np.fft.fftfreq(n) * n for n in n_real], indexing="ij")
        hkl = np.stack(freqs, -1)
        s = hkl @ recip  # reciprocal-space vectors (1/A)
        s2 = (s**2).sum(-1)
        m = np.real(np.fft.ifftn(np.fft.fftn(m) * np.exp(-b * s2 / 4)))
        m = np.maximum(m, opts.m0 * opts.floor)
    return Prejudice(m=m, shell=shell, n_real=n_real, volume=float(cs.unit_cell().volume()))


class SymmetrisedSF:
    """Structure factors of the space-group average of a P1 grid density at given hkl."""

    def __init__(self, hkl: np.ndarray, cs, n_real: tuple[int, int, int]):
        self.n_real = n_real
        self.volume = float(cs.unit_cell().volume())
        idx, ph = [], []
        for R, t in symmetry_ops(cs):
            hr = hkl @ R  # (h R) . x + h . t
            idx.append(np.mod(np.rint(hr).astype(np.int64), np.array(n_real)))
            ph.append(np.exp(2j * np.pi * (hkl @ t)))
        self.idx = torch.as_tensor(np.stack(idx))  # (n_ops, N, 3)
        self.phase = torch.as_tensor(np.stack(ph))  # (n_ops, N)

    def __call__(self, rho: Tensor) -> Tensor:
        f = torch.fft.ifftn(rho.to(torch.complex128)) * self.volume  # sum rho e^{+2 pi i h.x} dV
        vals = f[self.idx[..., 0], self.idx[..., 1], self.idx[..., 2]]  # (n_ops, N)
        return (vals * self.phase).mean(0)


def fit(
    sf: SymmetrisedSF,
    prej: Prejudice,
    f_model: np.ndarray,
    k_scale: float,
    target: Any,
    obs: Any,
    work: np.ndarray,
    free: np.ndarray,
    alpha: float,
    opts: MaxEntOptions,
    u_init: Optional[Tensor] = None,
) -> tuple[MaxEntResult, Tensor]:
    """Minimise J(rho) with rho = exp(u) by L-BFGS; returns the result and u (for warm starts)."""
    from phridge.contrib.intensity_ll import mli

    saved = dict(mli._WARM)
    try:
        fm = torch.as_tensor(f_model, dtype=torch.complex128)
        m = torch.as_tensor(prej.m)
        logm = torch.log(m)
        dv = prej.volume / float(np.prod(prej.n_real))
        w = torch.as_tensor(work)
        fr = torch.as_tensor(free)
        u = (logm.clone() if u_init is None else u_init.clone()).requires_grad_(True)

        def nll(F: Tensor, sel: Tensor) -> Tensor:
            return target.per_reflection(F, obs)[sel].sum()

        with torch.no_grad():
            n_w0 = float(nll(fm, w))
            n_f0 = float(nll(fm, fr))
        opt = torch.optim.LBFGS([u], lr=1.0, max_iter=opts.max_iter, history_size=10, line_search_fn="strong_wolfe")

        u_max = float(np.log(opts.rho_max))

        def closure():
            opt.zero_grad()
            uc = torch.clamp(u, max=u_max)
            rho = torch.exp(uc)
            F = fm + k_scale * sf(rho)
            ent = (rho * (uc - logm) - rho + m).sum() * dv
            loss = nll(F, w) + alpha * ent
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            u.clamp_(max=u_max)
            rho = torch.exp(u)
            f_rho = sf(rho)
            F = fm + k_scale * f_rho
            res = MaxEntResult(
                rho=rho.numpy(), f_rho=f_rho.numpy(), alpha=float(alpha),
                nll_work=float(nll(F, w)), nll_free=float(nll(F, fr)),
                nll_work_start=n_w0, nll_free_start=n_f0,
                electrons_added=float(((rho - m) * dv).sum()),
            )
    finally:
        mli._WARM.clear()
        mli._WARM.update(saved)
    return res, u.detach()


def select_alpha(
    sf: SymmetrisedSF, prej: Prejudice, f_model: np.ndarray, k_scale: float, target: Any, obs: Any,
    work: np.ndarray, free: np.ndarray, alphas: list[float], opts: MaxEntOptions,
) -> tuple[MaxEntResult, list[dict[str, float]]]:
    """Fit from the largest alpha down (warm starts); keep the alpha with the best free NLL."""
    best, trace, u = None, [], None
    for a in sorted(alphas, reverse=True):
        r, u = fit(sf, prej, f_model, k_scale, target, obs, work, free, a, opts, u_init=u)
        trace.append({"alpha": a, "d_nll_work": r.nll_work - r.nll_work_start,
                      "d_nll_free": r.nll_free - r.nll_free_start, "electrons_added": r.electrons_added})
        if not (np.isfinite(r.nll_free) and np.isfinite(r.electrons_added)):
            continue
        if best is None or r.nll_free < best.nll_free:
            best = r
    return best, trace
