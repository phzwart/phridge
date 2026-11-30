"""Map coefficients from the intensity likelihood (``ml_i``) — posterior, not F_obs, based.

There is no |F_obs| in an intensity target. What replaces it is the posterior of the
true amplitude for each reflection,

    p(E | Z_o, E_C) ∝ p_prior(E | E_C, sigma_A) · p_noise(Z_o | E², sigma_Z[, nu]),

and every map coefficient below is a posterior average on the same quadrature nodes
that ``mli`` uses for log L (so the maps are exactly consistent with the gradient the
refinement sees). Fisher's identity gives the score in closed form:

    acentric:  d log L / d E_C = (2 sigma_A / a) ( <E m(E)> - sigma_A E_C ),   m = I1/I0(2 sigma_A E_C E / a)
    centric:   d log L / d E_C = (  sigma_A / a) ( <E m(E)> - sigma_A E_C ),   m = tanh( sigma_A E_C E / a)

with a = 1 - sigma_A² and <.> the posterior average. In F units (F = sqrt(eps Sigma) E,
D|F_c| = sqrt(eps Sigma) sigma_A E_C) the four maps are

    difference   (mFo-DFc analogue)      sqrt(eps Sigma) ( <E m> - sigma_A E_C ) e^{i phi_c}
    model        (2mFo-DFc analogue)     sqrt(eps Sigma) ( 2<E m> - sigma_A E_C ) e^{i phi_c}   [centric: <E m>]
    gradient     d log L / d F_c^*       (2 sigma_A / a) ( <E m> - sigma_A E_C ) / sqrt(eps Sigma) e^{i phi_c}
    newton       gradient / (curv_+ + mu)  the damped diagonal Newton step; curvature = -d² log L / d|F_c|²

For Student-t noise (Gamma scale mixture) the posterior also yields the robust weight
<lambda | Z_o> (~ (nu+1)/(nu + r²) for well-measured reflections) and the exact derivative
of log L with respect to nu,

    d log L / d nu = ½[log(nu/2) + 1 - psi(nu/2)] + ½ <log lambda - lambda>,

which is what a refinement of nu needs. See ``maps.md`` next to this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Union

import numpy as np
import torch
from pydantic import BaseModel, Field

from phridge.contrib.intensity_ll.mli import (
    _ratio,
    normalize,
    posterior_mode_E,
    quadrature_terms_normal,
    quadrature_terms_t,
)
from phridge.sfcalc.targets.base import Observations

Tensor = torch.Tensor


class IntensityMapOptions(BaseModel):
    """Options for the ``ml_i_maps`` op (map-specific; the likelihood options live in the target spec)."""

    model_config = {"extra": "forbid"}

    newton_damping: float = Field(
        default=0.1,
        gt=0.0,
        description=(
            "Levenberg-style damping of the Newton map: gradient / (max(curvature, 0) + damping * median positive "
            "curvature). Bounds the re-inflation of reflections with vanishing or negative curvature."
        ),
    )
    include_free: bool = Field(default=True, description="If False, free reflections get zero coefficients.")
    differentiate_window: bool = Field(
        default=False,
        description="Track the Newton window when forming the curvature (roughly 2x cost).",
    )
    bin_size: Optional[int] = Field(
        default=None,
        ge=1,
        description="Equal-count resolution shells for S_post/S_prior bins; None skips shell arrays.",
    )
    stein: bool = Field(
        default=True,
        description="Compute the Stein response per shell and the stein_difference / stein_full maps.",
    )
    stein_shells: int = Field(
        default=20,
        ge=1,
        description="Equal-count bins for the Stein response (see stein_basis).",
    )
    stein_basis: Literal["resolution", "snr"] = Field(
        default="resolution",
        description=(
            "What the Stein response is binned on. 'resolution' (default): d*^2 shells (sigma_A "
            "when no d is given). 'snr': the noise-to-prior ratio sigma_Z / (1 - sigma_A^2) in "
            "normalized units, so directions of different strength are not averaged together. "
            "On 2G38 (strongly anisotropic) and 9SIG it did not improve omit heights consistently "
            "(better for 9SIG waters, worse for 2G38 waters and the 9SIG iron), so it is opt-in."
        ),
    )
    stein_draws: int = Field(
        default=4,
        ge=1,
        description="Monte Carlo draws per reflection for the Stein response.",
    )
    stein_draws_centric: int = Field(
        default=32,
        ge=1,
        description="Monte Carlo draws per centric reflection (few reflections, large per-draw spread).",
    )
    stein_seed: int = Field(default=0, description="Seed for the Stein response draws.")
    gauss_markov: bool = Field(
        default=True,
        description=(
            "Compute Gauss-Markov coefficients: per-cell slope beta and residual noise N of the Tweedie "
            "coefficient, weight beta / N, synthesised against the average-atom template sqrt(Sigma). "
            "Requires stein."
        ),
    )
    gm_ec_bins: int = Field(default=8, ge=1, description="E_C quantile bins per shell for the Gauss-Markov cells.")
    gm_sz_bins: int = Field(default=4, ge=1, description="sigma_Z quantile bins per E_C bin for the Gauss-Markov cells.")
    gm_noise: Literal["measurement", "residual"] = Field(
        default="residual",
        description=(
            "Gauss-Markov N: 'measurement' is Var(c | truth) averaged over the prior (noise only); "
            "'residual' is the regression residual of c on Re Delta, which also carries the nonlinear response."
        ),
    )
    stein_min_count: int = Field(
        default=50,
        ge=1,
        description="Centric classes smaller than this in a shell use the pooled centric response.",
    )
    stein_min_response: float = Field(
        default=1e-3,
        gt=0.0,
        description=(
            "Numerical guard: shells with a response at or below this value get zero Stein coefficients "
            "(reported in stats) rather than a division by noise."
        ),
    )


# ---------------------------------------------------------------- posterior on the nodes
@dataclass
class PosteriorMoments:
    """Per-reflection posterior summaries in normalized units (all tensors (N,))."""

    log_lik: Tensor
    E_mean: Tensor  # <E>
    I_mean: Tensor  # <E^2>
    Em_mean: Tensor  # <E m(E)>
    score: Tensor  # d log L / d E_C (closed form via Fisher's identity)
    fom: Tensor  # <E m(E)> / <E>
    lambda_mean: Tensor  # <lambda>  (ones for normal noise)
    log_lambda_mean: Tensor  # <log lambda>  (zeros for normal noise)
    d_loglik_d_nu: Optional[Tensor]  # None for normal noise
    stats: dict[str, Any] = field(default_factory=dict)
    e_complex: Optional[Tensor] = None  # <E exp(i phi)> in the model frame; phase 0 when hl is None
    log_lik_hl: Optional[Tensor] = None  # HL-reweighted normaliser; None when hl is None


def _fom_at(E: Tensor, Ec: Tensor, sA: Tensor, centric: Tensor) -> Tensor:
    """Figure of merit m(E) = <cos(phase error)> given the true amplitude E."""
    a = 1 - sA**2
    x = sA * Ec * E / a
    m_acen = _ratio(2 * x)
    m_cen = torch.tanh(x)
    return torch.where(centric, m_cen, m_acen)


def _score_from_Em(Em: Tensor, Ec: Tensor, sA: Tensor, centric: Tensor) -> Tensor:
    a = 1 - sA**2
    pref = torch.where(centric, sA / a, 2 * sA / a)
    return pref * (Em - sA * Ec)


def centric_two_point_moment(kappa: Tensor, axis: Tensor) -> Tensor:
    """Centric phase moment as an explicit sum over the two allowed phases.

    In the frame where the centric axis is real, the allowed phases are 0 and π.
    With concentration ``kappa`` (model) and Hendrickson–Lattman projection
    ``axis`` on that axis,

        w+ ∝ exp(+kappa + axis),   w- ∝ exp(-kappa - axis),
        <e^{iφ}> = (w+ - w-) / (w+ + w-) = tanh(kappa + axis).

    ``axis`` is ``A cos φ_c + B sin φ_c`` after rotating the HL vector onto the
    centric axis. The imaginary HL component does not enter once that rotation
    is done, because sin(φ_c+π) = -sin φ_c and the two phases sit on one line.
    """
    plus = kappa + axis
    minus = -kappa - axis
    shift = torch.maximum(plus, minus)
    wp = torch.exp(plus - shift)
    wm = torch.exp(minus - shift)
    return (wp - wm) / (wp + wm)


def _log_i0(x: Tensor) -> Tensor:
    ax = x.abs()
    return ax + torch.log(torch.special.i0e(ax).clamp_min(1e-300))


def _log_cosh(u: Tensor) -> Tensor:
    au = u.abs()
    return au + torch.log1p(torch.exp(-2.0 * au)) - math.log(2.0)


def _hl_posterior(
    nodes: Tensor,
    terms: Tensor,
    ec: Tensor,
    sa: Tensor,
    centric: Tensor,
    hl: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Reweight amplitude nodes by I0(|v|)/I0(κ) and return the complex moment.

    ``hl`` is complex per reflection in the frame where arg μ = 0, so
    ``v = κ + hl``. The unweighted ``mli`` log-likelihood is left to the caller.
    """
    hl_t = torch.as_tensor(hl, device=ec.device)
    if hl_t.ndim == 0:
        hl_t = hl_t.expand(ec.shape[0])
    cdtype = torch.complex128 if ec.dtype == torch.float64 else torch.complex64
    hl_t = hl_t.to(cdtype)
    axis_a = hl_t.real.to(dtype=ec.dtype)
    axis_b = hl_t.imag.to(dtype=ec.dtype)
    amplitude = nodes
    variance = (1.0 - sa**2).clamp_min(1e-8)
    concentration = (sa * ec / variance)[:, None, None] * amplitude
    kappa_ac = 2.0 * concentration
    v_re = kappa_ac + axis_a[:, None, None]
    v_im = axis_b[:, None, None].expand_as(v_re)
    v_abs = torch.hypot(v_re, v_im)
    log_ratio_ac = _log_i0(v_abs) - _log_i0(kappa_ac.abs())
    log_ratio_cen = _log_cosh(concentration + axis_a[:, None, None]) - _log_cosh(concentration)
    cen = centric[:, None, None]
    log_ratio = torch.where(cen, log_ratio_cen, log_ratio_ac)
    flat = (terms + log_ratio).reshape(terms.shape[0], -1)
    log_lik_hl = torch.logsumexp(flat, dim=1)
    posterior = torch.softmax(flat, dim=1).reshape(terms.shape)
    fom_ac = _ratio(v_abs)
    angle = torch.atan2(v_im, v_re)
    phase_ac = torch.complex(fom_ac * torch.cos(angle), fom_ac * torch.sin(angle))
    phase_cen = centric_two_point_moment(concentration, axis_a[:, None, None])
    phase_factor = torch.where(cen, torch.complex(phase_cen, torch.zeros_like(phase_cen)), phase_ac)
    e_complex = (posterior * amplitude.to(dtype=phase_factor.dtype) * phase_factor).sum(dim=(1, 2))
    e_mean = (posterior * amplitude).sum(dim=(1, 2))
    i_mean = (posterior * amplitude**2).sum(dim=(1, 2))
    em_mean = e_complex.abs()
    fom = em_mean / e_mean.clamp_min(1e-300)
    return e_mean, i_mean, em_mean, e_complex, fom, log_lik_hl


@dataclass
class PosteriorNodes:
    """Frozen quadrature nodes and the joint posterior on them.

    This is the single object both :func:`posterior_moments` and the Rice surrogate
    fit (:mod:`phridge.contrib.intensity_ll.surrogate`) read, so no consumer can
    drift onto a different set of nodes than the one the likelihood integrated on.
    """

    nodes: Tensor  # (N, n_u, J) amplitude nodes E
    terms: Tensor  # (N, n_u, J) log integrand + log quadrature weight
    p: Tensor  # (N, n_u, J) joint posterior on the (u, E) nodes
    u_nodes: Tensor  # (N, n_u) log(lambda) nodes; zeros for normal noise
    log_lik: Tensor  # (N,)
    Ec: Tensor  # (N,)
    sA: Tensor  # (N,)
    centric: Tensor  # (N,) bool
    stats: dict[str, Any]


def posterior_node_cache(
    Ec: Tensor,
    sA: Tensor,
    Zo: Tensor,
    sZ: Tensor,
    centric: Union[Tensor, bool],
    nu: Optional[Union[float, Tensor]] = None,
    *,
    n_u: int = 12,
    snr_strong: float = 5.0,
    n_hermite: int = 7,
    n_legendre: int = 24,
    k_window: float = 8.0,
) -> PosteriorNodes:
    """Build the frozen nodes and the joint posterior ``p(E, u | Z_o, E_C)`` on them.

    Same arguments as ``log_likelihood_normal`` / ``log_likelihood_t``. Everything is
    computed under ``no_grad`` (the window is frozen) and returned detached.
    """
    with torch.no_grad():
        Ec, sA, Zo, sZ = torch.broadcast_tensors(Ec, sA, Zo, sZ)
        centric_t = torch.as_tensor(centric, device=Ec.device).bool().expand_as(Ec)
        q_kw = dict(snr_strong=snr_strong, n_hermite=n_hermite, n_legendre=n_legendre, k_window=k_window)

        if nu is None:
            nodes, terms, stats = quadrature_terms_normal(Ec, sA, Zo, sZ, centric_t, **q_kw)
            nodes = nodes[:, None, :]  # (N, 1, J)
            terms = terms[:, None, :]
            u_nodes = torch.zeros(Ec.shape[0], 1, dtype=Ec.dtype, device=Ec.device)
        else:
            nodes, terms, u_nodes, stats = quadrature_terms_t(
                Ec, sA, Zo, sZ, centric_t, nu, n_u=n_u, **q_kw
            )

        flat_terms = terms.reshape(terms.shape[0], -1)
        log_lik = torch.logsumexp(flat_terms, dim=1)
        p = torch.softmax(flat_terms, dim=1).reshape(terms.shape)  # joint posterior on (u, E) nodes

    return PosteriorNodes(
        nodes=nodes,
        terms=terms,
        p=p,
        u_nodes=u_nodes,
        log_lik=log_lik,
        Ec=Ec,
        sA=sA,
        centric=centric_t,
        stats=stats,
    )


def posterior_moments(
    Ec: Tensor,
    sA: Tensor,
    Zo: Tensor,
    sZ: Tensor,
    centric: Union[Tensor, bool],
    nu: Optional[Union[float, Tensor]] = None,
    *,
    n_u: int = 12,
    snr_strong: float = 5.0,
    n_hermite: int = 7,
    n_legendre: int = 24,
    k_window: float = 8.0,
    cache: Optional[PosteriorNodes] = None,
    hl: Optional[Tensor] = None,
) -> PosteriorMoments:
    """Posterior averages of the true amplitude on the ``mli`` quadrature nodes.

    Same arguments as ``log_likelihood_normal`` / ``log_likelihood_t``. Nodes are frozen
    (no gradient through the window); the moments are returned detached. Pass ``cache``
    to reuse nodes already built by :func:`posterior_node_cache`.

    ``hl`` is an optional complex Hendrickson–Lattman vector (A+iB) per reflection,
    already rotated into the frame where arg μ = 0. ``None`` leaves the quadrature,
    ``E_mean``, ``I_mean`` and ``log_lik`` on the original path. A supplied vector
    reweights node probabilities by the phase-integral ratio ``I0(|v|)/I0(κ)``
    (centric: ``cosh(κ+A)/cosh(κ)``) and sets ``e_complex`` and ``log_lik_hl``.
    ``log_lik`` itself stays the unweighted ``mli`` normaliser.
    """
    with torch.no_grad():
        if cache is None:
            cache = posterior_node_cache(
                Ec,
                sA,
                Zo,
                sZ,
                centric,
                nu,
                n_u=n_u,
                snr_strong=snr_strong,
                n_hermite=n_hermite,
                n_legendre=n_legendre,
                k_window=k_window,
            )
        Ec, sA, centric_t = cache.Ec, cache.sA, cache.centric
        nodes, p, u_nodes = cache.nodes, cache.p, cache.u_nodes
        stats = cache.stats
        log_lik = cache.log_lik

        E = nodes
        m = _fom_at(E, Ec[:, None, None], sA[:, None, None], centric_t[:, None, None])
        E_mean = (p * E).sum(dim=(1, 2))
        I_mean = (p * E**2).sum(dim=(1, 2))
        Em_mean = (p * E * m).sum(dim=(1, 2))
        p_u = p.sum(dim=2)  # (N, n_u) marginal over the scale mixture
        lambda_mean = (p_u * torch.exp(u_nodes)).sum(dim=1)
        log_lambda_mean = (p_u * u_nodes).sum(dim=1)
        score = _score_from_Em(Em_mean, Ec, sA, centric_t)
        fom = Em_mean / E_mean.clamp_min(1e-300)

        d_nu: Optional[Tensor] = None
        if nu is not None:
            nu_t = torch.as_tensor(nu, dtype=Ec.dtype, device=Ec.device).expand_as(Ec)
            half = nu_t / 2
            d_nu = 0.5 * (torch.log(half) + 1.0 - torch.special.digamma(half)) + 0.5 * (log_lambda_mean - lambda_mean)

        e_complex = torch.complex(Em_mean, torch.zeros_like(Em_mean))
        log_lik_hl: Optional[Tensor] = None
        if hl is not None:
            E_mean, I_mean, Em_mean, e_complex, fom, log_lik_hl = _hl_posterior(
                nodes, cache.terms, Ec, sA, centric_t, hl
            )

    return PosteriorMoments(
        log_lik=log_lik,
        E_mean=E_mean,
        I_mean=I_mean,
        Em_mean=Em_mean,
        score=score,
        fom=fom,
        lambda_mean=lambda_mean,
        log_lambda_mean=log_lambda_mean,
        d_loglik_d_nu=d_nu,
        stats=stats,
        e_complex=e_complex,
        log_lik_hl=log_lik_hl,
    )


# ---------------------------------------------------------------- map coefficients in F units
@dataclass
class IntensityMapSet:
    """Per-reflection complex coefficients (N,) in F units plus the weights behind them."""

    difference: np.ndarray  # (<F m> - D|Fc|) e^{i phi_c}
    model: np.ndarray  # (2<F m> - D|Fc|) e^{i phi_c}; centric <F m> e^{i phi_c}
    gradient: np.ndarray  # d log L / d F_c^*
    newton: np.ndarray  # gradient / (curvature_+ + damping)
    fom: np.ndarray  # <F m> / <F>
    robust_weight: np.ndarray  # <lambda | Z_o>   (ones for normal noise)
    curvature: np.ndarray  # -d^2 log L / d|F_c|^2
    f_post: np.ndarray  # <F>  (robust, model-conditioned French-Wilson amplitude)
    d_loglik_d_nu: Optional[np.ndarray]
    stats: dict[str, Any]
    f_mode: Optional[np.ndarray] = None  # F_mode = scale * E_mode (posterior mode amplitude)
    stein_difference: Optional[np.ndarray] = None  # difference / R (prior-averaged unbiased)
    stein_full: Optional[np.ndarray] = None  # D F_c + difference / R
    stein_response: Optional[np.ndarray] = None  # R per reflection (shell value)
    template: Optional[np.ndarray] = None  # sqrt(Sigma) / mean, the average-atom template filter
    gm_difference: Optional[np.ndarray] = None  # template * beta c / (N Lambda): unbiased template-feature heights
    gm_full: Optional[np.ndarray] = None  # template * D F_c + gm_difference


def _radial_curvature(target: Any, f_calc: Tensor, obs: Observations, differentiate_window: bool) -> Tensor:
    """-d^2 log L / d|F_c|^2 per reflection via double autograd on the target's own per_reflection."""
    amp = f_calc.abs().clone().requires_grad_(True)
    phase = f_calc / f_calc.abs().clamp(min=1e-300)
    prev = target.differentiate_window
    target.differentiate_window = bool(differentiate_window)
    try:
        nll = target.per_reflection(amp * phase, obs)  # -log L per reflection
    finally:
        target.differentiate_window = prev
    (g1,) = torch.autograd.grad(nll.sum(), amp, create_graph=True)
    (g2,) = torch.autograd.grad(g1.sum(), amp)
    return g2.detach()


def intensity_map_coefficients(
    target: Any,
    f_calc: Tensor,
    obs: Observations,
    options: Optional[IntensityMapOptions] = None,
    d_spacings: Optional[np.ndarray] = None,
) -> IntensityMapSet:
    """Map coefficients for an ``IntensityLogLikelihood`` target at the current F_calc.

    ``target`` supplies sigma_A / Sigma / sigma(I) / nu exactly as it does for the NLL, so the
    maps and the refinement target share one posterior. ``d_spacings`` (same order as
    ``f_calc``) defines the resolution shells of the Stein response; without it the shells
    are equal-count bins in sigma_A.
    """
    opts = options or IntensityMapOptions()
    from phridge.sfcalc.ops import _accel_like

    f_calc = _accel_like(f_calc.detach())
    obs = obs.to_like(f_calc)
    fo = obs.data
    fc = f_calc.abs()
    eps = obs.epsilon if obs.epsilon is not None else torch.ones_like(fo)
    centric = obs.centric if obs.centric is not None else torch.zeros_like(fo, dtype=torch.bool)
    sA = target._sigma_a(obs)
    sW = target._sigma_wilson(obs)
    sig = target._sigma(obs)

    ok = (sA > 0) & (sA < 1.0 - 1e-6) & (sW > 0) & (sig > 0) & (eps > 0) & (fc > 0)
    if not opts.include_free and obs.r_free is not None:
        ok = ok & ~obs.r_free
    sA_s = torch.where(ok, sA, torch.full_like(sA, 0.5))
    sW_s = torch.where(ok, sW, torch.ones_like(sW))
    sig_s = torch.where(ok, sig, torch.ones_like(sig))
    eps_s = torch.where(ok, eps, torch.ones_like(eps))
    fc_s = torch.where(ok, fc, torch.ones_like(fc))
    fo_s = torch.where(ok, fo, torch.zeros_like(fo))

    Ec, sA_n, Zo, sZ, jac = target.normalized(fc_s, fo_s, sig_s, eps_s, sW_s, sA_s, obs)
    post = posterior_moments(
        Ec,
        sA_n,
        Zo,
        sZ,
        centric,
        target.nu,
        n_u=target.n_u,
        snr_strong=target.snr_strong,
        n_hermite=target.n_hermite,
        n_legendre=target.n_legendre,
        k_window=target.k_window,
    )
    scale = torch.sqrt(eps_s * sW_s)  # F = scale * E
    phase = f_calc / fc.clamp(min=1e-300)

    # sA_n * Ec is the posterior's model term <E_model> = sigma_A E_C, and the free-beta
    # reparameterization preserves that product exactly, so these two lines are correct
    # under either form without a branch.
    diff_E = post.Em_mean - sA_n * Ec
    model_E = torch.where(centric, post.Em_mean, 2 * post.Em_mean - sA_n * Ec)
    # post.score is d log L / d E_C in whatever parameterization it was handed, so it needs
    # the chain rule back to the real E_C. Autograd does this for the target; a closed-form
    # score has to be told. jac is 1 unless beta is free.
    grad_F = post.score * jac / scale  # d log L / d|F_c|
    curv_F = _radial_curvature(target, f_calc, obs, opts.differentiate_window)  # already in F units
    pos = curv_F[ok & (curv_F > 0)]
    mu = opts.newton_damping * (pos.median() if pos.numel() else torch.tensor(1.0, dtype=curv_F.dtype))
    newton_F = grad_F / (curv_F.clamp_min(0.0) + mu)

    def _c(real_amp: Tensor) -> np.ndarray:
        z = torch.where(ok, real_amp, torch.zeros_like(real_amp)).to(phase.dtype) * phase
        return z.cpu().numpy().astype(np.complex128)

    def _r(v: Tensor, fill: float = 0.0) -> np.ndarray:
        return torch.where(ok, v, torch.full_like(v, fill)).cpu().numpy().astype(np.float64)

    stats = dict(post.stats)
    stats.update(
        n_ok=int(ok.sum()),
        n_total=int(ok.numel()),
        nu=None if target.nu is None else float(target.nu),
        information_weight_acentric="2 sigma_A / (1 - sigma_A^2) / sqrt(eps Sigma)",
        newton_damping_abs=float(mu),
    )
    f_mode_E, _ = posterior_mode_E(Ec, sA_n, Zo, sZ, centric)

    stein_diff_np = stein_full_np = stein_R_np = None
    gm_diff_np = gm_full_np = template_np = None
    if opts.stein:
        from phridge.contrib.intensity_ll.stein import equal_count_shells, stein_response

        okn = ok.cpu().numpy()
        if opts.stein_basis == "snr":
            sa_np = sA_n.detach().cpu().numpy().astype(np.float64)
            sz_np = sZ.detach().cpu().numpy().astype(np.float64)
            key = np.log(np.maximum(sz_np, 1e-12) / np.maximum(1.0 - sa_np**2, 1e-6))
            shell_basis = "noise_to_prior"
        elif d_spacings is not None:
            d = np.asarray(d_spacings, dtype=np.float64)
            key, shell_basis = 1.0 / np.maximum(d, 1e-12) ** 2, "d_star_sq"
        else:
            key, shell_basis = sA_n.detach().cpu().numpy().astype(np.float64), "sigma_a"
        shell = np.full(okn.size, -1, dtype=np.int64)
        shell[okn] = equal_count_shells(key[okn], opts.stein_shells)
        sel = ok
        sr = stein_response(
            Ec[sel],
            sA_n[sel],
            sZ[sel],
            centric[sel],
            shell[okn],
            target.nu,
            n_draws=opts.stein_draws,
            seed=opts.stein_seed,
            min_count=opts.stein_min_count,
            n_draws_centric=opts.stein_draws_centric,
            quadrature=dict(
                n_u=target.n_u,
                snr_strong=target.snr_strong,
                n_hermite=target.n_hermite,
                n_legendre=target.n_legendre,
                k_window=target.k_window,
            ),
        )
        R = torch.zeros_like(Ec)
        R[sel] = sr.response.to(R.dtype)
        usable = ok & torch.isfinite(R) & (R > opts.stein_min_response)
        R_safe = torch.where(usable, R, torch.ones_like(R))
        stein_diff_E = torch.where(usable, diff_E / R_safe, torch.zeros_like(diff_E))
        stein_diff_np = _c(scale * stein_diff_E)
        stein_full_np = _c(scale * (sA_n * Ec + stein_diff_E))
        stein_R_np = _r(R)
        stats.update(
            stein_shell_basis=shell_basis,
            stein_shells=sr.table,
            stein_n_unusable=int((ok & ~usable).sum()),
        )
        if bool(torch.all(jac[sel] == 1)):
            from phridge.contrib.intensity_ll.stein import data_based_response

            # -d2 log L / d E_C^2 = curvature_F * (eps Sigma), since |F_c| = sqrt(eps Sigma) E_C
            db = data_based_response(diff_E[sel], (curv_F * scale**2)[sel], sA_n[sel], centric[sel], shell[okn])
            for row, extra in zip(sr.table, db):
                row.update({k: v for k, v in extra.items() if k != "shell"})

        if opts.gauss_markov:
            from phridge.contrib.intensity_ll.stein import gauss_markov_weights

            gm = gauss_markov_weights(
                Ec[sel], sA_n[sel], sZ[sel], centric[sel], shell[okn], target.nu,
                n_draws=opts.stein_draws, n_draws_centric=opts.stein_draws_centric, seed=opts.stein_seed + 1,
                min_count=opts.stein_min_count, cells=dict(n_ec=opts.gm_ec_bins, n_sz=opts.gm_sz_bins),
                noise_model=opts.gm_noise,
                quadrature=dict(n_u=target.n_u, snr_strong=target.snr_strong, n_hermite=target.n_hermite,
                                n_legendre=target.n_legendre, k_window=target.k_window),
            )
            beta = torch.zeros_like(Ec)
            noise_E = torch.ones_like(Ec)
            beta[sel] = gm.beta.to(beta.dtype)
            noise_E[sel] = gm.noise.to(beta.dtype)
            kappa = torch.where(centric, torch.ones_like(Ec), torch.full_like(Ec, 0.5))
            good = ok & torch.isfinite(beta) & torch.isfinite(noise_E) & (beta > 0) & (noise_E > 0)
            f_t = torch.sqrt(sW_s)  # average-atom template, F units up to a constant
            f_t = f_t / f_t[good].mean()
            noise_F = (scale**2) * noise_E
            g = good.to(Ec.dtype)
            lam = (g * f_t**2 * beta**2 * kappa / noise_F).sum() / (g * f_t**2).sum()
            w_gm = torch.where(good, beta / (noise_F * lam), torch.zeros_like(beta))  # weight on c_F
            c_F = scale * diff_E
            gm_diff_F = f_t * w_gm * c_F
            stein_ok = good & usable
            w_st = torch.where(stein_ok, 1.0 / R_safe, torch.zeros_like(R_safe))  # c/R, weight on c_F
            # relative noise of a unit-height template feature: sqrt(sum f^2 w^2 N kappa) / sum f^2 (beta kappa w = 1 avg)
            den = (g * f_t**2).sum()

            def _sigma(w: Tensor, m: Tensor) -> float:
                return float(torch.sqrt((m * f_t**2 * w**2 * noise_F * kappa).sum()) / den)

            stats.update(
                gm_lambda=float(lam),
                gm_cells=gm.table,
                gm_n_unusable=int((ok & ~good).sum()),
                gm_feature_sigma=_sigma(w_gm, g),
                stein_feature_sigma=_sigma(w_st, stein_ok.to(Ec.dtype)),
            )
            stats["gm_predicted_contrast_gain"] = stats["stein_feature_sigma"] / stats["gm_feature_sigma"]
            gm_diff_np = _c(gm_diff_F)
            gm_full_np = _c(f_t * scale * sA_n * Ec + gm_diff_F)
            template_np = _r(f_t)

    return IntensityMapSet(
        difference=_c(scale * diff_E),
        model=_c(scale * model_E),
        gradient=_c(grad_F),
        newton=_c(newton_F),
        fom=_r(post.fom),
        robust_weight=_r(post.lambda_mean, 1.0),
        curvature=_r(curv_F),
        f_post=_r(scale * post.E_mean),
        d_loglik_d_nu=None if post.d_loglik_d_nu is None else _r(post.d_loglik_d_nu),
        stats=stats,
        f_mode=_r(scale * f_mode_E),
        stein_difference=stein_diff_np,
        stein_full=stein_full_np,
        stein_response=stein_R_np,
        template=template_np,
        gm_difference=gm_diff_np,
        gm_full=gm_full_np,
    )
