"""Per-shell Stein response for the Tweedie (posterior) difference coefficient.

The posterior difference coefficient of ``maps.py``,

    c = <E m> - sigma_A E_C          (normalized units, along the model phase),

is the Tweedie posterior mean of the deviation from the model term. It shrinks:
on average over the sigma_A prior and the noise it returns only a fraction R of a
true deviation. For a complex Gaussian deviation Delta ~ CN(0, a), a = 1 - sigma_A^2,
Stein's lemma gives that fraction as

    R = E[c conj(Delta)] / E|Delta|^2 = E[c Re(Delta)] / a,

with Re taken in the model-phase frame (the imaginary part averages to zero). R is
1/2 for acentric and 1 for centric reflections in the error-free, noise-free limit
(Main 1979; Read 1986) and falls with noise and with model error.

Dividing c by R gives a difference coefficient that is unbiased in the
prior-averaged sense, and D F_c + c / R the corresponding full map, the
generalisation of 2mFo - DFc to targets with no F_obs.

R is estimated per resolution shell, separately for acentric and centric
reflections, by Monte Carlo: truths are drawn from the sigma_A prior, data from
the target's own noise model (normal or Student-t), and c is evaluated with the
same quadrature nodes the likelihood uses. Only the reflection parameters
(E_C, sigma_A, sigma_Z, centricity) enter; the observed intensities do not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Union

import numpy as np
import torch

Tensor = torch.Tensor


@dataclass
class SteinResponse:
    """Per-reflection response (shell value broadcast) and the shell table."""

    response: Tensor  # (N,) R of the reflection's shell and centric class
    shell: Tensor  # (N,) shell index
    table: list[dict[str, Any]] = field(default_factory=list)


def equal_count_shells(key: np.ndarray, n_shells: int) -> np.ndarray:
    """Shell index 0..n_shells-1 by equal-count quantiles of ``key`` (e.g. d*^2)."""
    key = np.asarray(key, dtype=np.float64)
    n_shells = max(1, min(int(n_shells), key.size))
    order = np.argsort(key, kind="stable")
    idx = np.empty(key.size, dtype=np.int64)
    idx[order] = (np.arange(key.size) * n_shells) // max(key.size, 1)
    return idx


def _draw_data(
    Ec: Tensor,
    sA: Tensor,
    sZ: Tensor,
    centric: Tensor,
    nu: Optional[float],
    gen: torch.Generator,
    np_gen: Optional[np.random.Generator] = None,
) -> tuple[Tensor, Tensor]:
    """One draw of (Re Delta, Z_o) per reflection from the prior and the noise model."""
    a = 1 - sA**2
    z1 = torch.randn(Ec.shape, generator=gen, dtype=Ec.dtype, device=Ec.device)
    z2 = torch.randn(Ec.shape, generator=gen, dtype=Ec.dtype, device=Ec.device)
    # acentric: Delta ~ CN(0, a), each component variance a/2; centric: real, variance a
    re = torch.where(centric, torch.sqrt(a) * z1, torch.sqrt(a / 2) * z1)
    im = torch.where(centric, torch.zeros_like(z2), torch.sqrt(a / 2) * z2)
    E2 = (sA * Ec + re) ** 2 + im**2
    noise = torch.randn(Ec.shape, generator=gen, dtype=Ec.dtype, device=Ec.device)
    if nu is not None:
        np_gen = np_gen or np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,), generator=gen)))
        # Gamma(nu/2, rate nu/2): t = N / sqrt(g); local generator, global torch RNG untouched
        g = torch.as_tensor(np_gen.gamma(nu / 2, 2.0 / nu, size=tuple(Ec.shape)), dtype=Ec.dtype, device=Ec.device)
        noise = noise / torch.sqrt(g)
    return re, E2 + sZ * noise


def stein_response(
    Ec: Tensor,
    sA: Tensor,
    sZ: Tensor,
    centric: Union[Tensor, bool],
    shell: Union[np.ndarray, Tensor],
    nu: Optional[float] = None,
    *,
    n_draws: int = 4,
    seed: int = 0,
    min_count: int = 50,
    quadrature: Optional[dict[str, Any]] = None,
    n_draws_centric: int = 32,
) -> SteinResponse:
    """Monte Carlo estimate of the Stein response per shell and centric class.

    ``Ec, sA, sZ`` are the normalized per-reflection parameters the posterior is
    evaluated with (as returned by ``target.normalized``); ``shell`` assigns each
    reflection to a resolution shell. A centric class with fewer than
    ``min_count`` reflections in a shell borrows the pooled centric value over all
    shells. ``quadrature`` is forwarded to :func:`posterior_moments`. Centric
    reflections are few and their per-draw spread is large, so they get
    ``max(n_draws, n_draws_centric)`` draws.
    """
    from phridge.contrib.intensity_ll import mli
    from phridge.contrib.intensity_ll.maps import posterior_moments

    quadrature = quadrature or {}
    # posterior_moments warm-starts its Newton modes from a module cache keyed by N;
    # simulated data must not overwrite the modes of the real data set.
    warm_saved = dict(mli._WARM)
    try:
        return _stein_response(
            Ec, sA, sZ, centric, shell, nu, n_draws, max(n_draws, n_draws_centric), seed, min_count, quadrature,
            posterior_moments,
        )
    finally:
        mli._WARM.clear()
        mli._WARM.update(warm_saved)


def _stein_response(
    Ec: Tensor,
    sA: Tensor,
    sZ: Tensor,
    centric: Union[Tensor, bool],
    shell: Union[np.ndarray, Tensor],
    nu: Optional[float],
    n_draws: int,
    n_draws_centric: int,
    seed: int,
    min_count: int,
    quadrature: dict[str, Any],
    posterior_moments: Any,
) -> SteinResponse:
    with torch.no_grad():
        Ec, sA, sZ = torch.broadcast_tensors(Ec, sA, sZ)
        centric_t = torch.as_tensor(centric, device=Ec.device).bool().expand_as(Ec)
        shell_t = torch.as_tensor(np.asarray(shell), device=Ec.device).long()
        a = 1 - sA**2

        gen = torch.Generator(device=Ec.device).manual_seed(int(seed))
        np_gen = np.random.default_rng(int(seed))
        num = torch.zeros_like(Ec)
        num_sq = torch.zeros_like(Ec)
        cnt = torch.zeros_like(Ec)

        def _accumulate(idx: Optional[Tensor], draws: int) -> None:
            e, s_a, s_z, cen, aa = (Ec, sA, sZ, centric_t, a) if idx is None else (
                Ec[idx], sA[idx], sZ[idx], centric_t[idx], a[idx])
            for _ in range(int(draws)):
                re, Zo = _draw_data(e, s_a, s_z, cen, nu, gen, np_gen)
                post = posterior_moments(e, s_a, Zo, s_z, cen, nu, **quadrature)
                v = (post.Em_mean - s_a * e) * re / aa
                if idx is None:
                    num.add_(v)
                    num_sq.add_(v * v)
                    cnt.add_(1.0)
                else:
                    num[idx] += v
                    num_sq[idx] += v * v
                    cnt[idx] += 1.0

        _accumulate(None, n_draws)
        cen_idx = torch.nonzero(centric_t).flatten()
        if cen_idx.numel() and n_draws_centric > n_draws:
            _accumulate(cen_idx, n_draws_centric - n_draws)

        response = torch.full_like(Ec, float("nan"))
        table: list[dict[str, Any]] = []

        def _mean_se(sel: Tensor) -> tuple[float, float, int]:
            k = int(sel.sum())
            if k == 0:
                return float("nan"), float("nan"), 0
            n = float(cnt[sel].sum())
            m = float(num[sel].sum()) / n
            var = float(num_sq[sel].sum()) / n - m * m
            return m, float(np.sqrt(max(var, 0.0) / n)), k

        pooled_cen, pooled_cen_se, _ = _mean_se(centric_t)
        # numpy, not torch.unique: large torch sorts crash when cctbx is loaded in some builds
        for s in np.unique(shell_t.cpu().numpy()).tolist():
            in_s = shell_t == s
            row: dict[str, Any] = {"shell": int(s)}
            for label, cls in (("acentric", ~centric_t), ("centric", centric_t)):
                sel = in_s & cls
                r, se, k = _mean_se(sel)
                pooled = False
                if cls is centric_t and 0 < k < min_count:
                    r, se, pooled = pooled_cen, pooled_cen_se, True
                if k:
                    response[sel] = r
                row[f"R_{label}"] = r
                row[f"se_{label}"] = se
                row[f"n_{label}"] = k
                if label == "centric":
                    row["centric_pooled"] = pooled
            row["sigma_a"] = float(sA[in_s].mean())
            row["mean_sZ"] = float(sZ[in_s].mean())
            table.append(row)

    return SteinResponse(response=response, shell=shell_t, table=table)
