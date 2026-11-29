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


def _draw_truth(Ec: Tensor, sA: Tensor, centric: Tensor, gen: torch.Generator) -> tuple[Tensor, Tensor]:
    """(Re Delta, true E^2) per reflection from the sigma_A prior, in the model-phase frame."""
    a = 1 - sA**2
    z1 = torch.randn(Ec.shape, generator=gen, dtype=Ec.dtype, device=Ec.device)
    z2 = torch.randn(Ec.shape, generator=gen, dtype=Ec.dtype, device=Ec.device)
    re = torch.where(centric, torch.sqrt(a) * z1, torch.sqrt(a / 2) * z1)
    im = torch.where(centric, torch.zeros_like(z2), torch.sqrt(a / 2) * z2)
    return re, (sA * Ec + re) ** 2 + im**2


def _draw_noise(
    E2: Tensor,
    sZ: Tensor,
    nu: Optional[float],
    gen: torch.Generator,
    np_gen: Optional[np.random.Generator] = None,
) -> Tensor:
    """Observed normalized intensity for true E^2 under the normal or Student-t noise model."""
    noise = torch.randn(E2.shape, generator=gen, dtype=E2.dtype, device=E2.device)
    if nu is not None:
        np_gen = np_gen or np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,), generator=gen)))
        g = torch.as_tensor(np_gen.gamma(nu / 2, 2.0 / nu, size=tuple(E2.shape)), dtype=E2.dtype, device=E2.device)
        noise = noise / torch.sqrt(g)
    return E2 + sZ * noise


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


# ---------------------------------------------------------------- Gauss–Markov weights
@dataclass
class GaussMarkovWeights:
    """Per-reflection linear-response model of the Tweedie coefficient (normalized units).

    Along the model phase, ``c = beta * s + eps`` with ``s = Re Delta`` and
    ``Var(eps) = noise``. ``beta`` is the regression slope (``2 R`` acentric, ``R``
    centric, with R the Stein response); ``noise`` is the residual variance. Both are
    cell averages broadcast to the reflections of the cell.
    """

    beta: Tensor  # (N,)
    noise: Tensor  # (N,)
    cell: np.ndarray  # (N,) cell id
    table: list[dict[str, Any]] = field(default_factory=list)


def _quantile_bins(x: np.ndarray, n: int) -> np.ndarray:
    if x.size == 0:
        return np.zeros(0, dtype=np.int64)
    return equal_count_shells(x, min(n, x.size))


def gauss_markov_cells(
    Ec: np.ndarray,
    sZ: np.ndarray,
    centric: np.ndarray,
    shell: np.ndarray,
    *,
    n_ec: int = 8,
    n_sz: int = 4,
    n_ec_centric: int = 4,
    n_sz_centric: int = 2,
    n_shell_groups_centric: int = 4,
) -> np.ndarray:
    """Cell id per reflection: shell x E_C quantile x sigma_Z quantile, coarser for centrics."""
    Ec, sZ = np.asarray(Ec, float), np.asarray(sZ, float)
    centric, shell = np.asarray(centric, bool), np.asarray(shell, np.int64)
    cell = np.full(Ec.size, -1, dtype=np.int64)
    next_id = 0
    shells = np.unique(shell)
    groups_c = {s: g for g, part in enumerate(np.array_split(shells, max(1, min(n_shell_groups_centric, shells.size))))
                for s in part}
    keys_a = [(s,) for s in shells]
    keys_c = sorted(set(groups_c.values()))
    for cls, keys in ((False, keys_a), (True, keys_c)):
        for k in keys:
            if cls:
                members = np.nonzero(centric & np.isin(shell, [s for s, g in groups_c.items() if g == k]))[0]
                ne, ns = n_ec_centric, n_sz_centric
            else:
                members = np.nonzero(~centric & (shell == k[0]))[0]
                ne, ns = n_ec, n_sz
            if members.size == 0:
                continue
            be = _quantile_bins(Ec[members], ne)
            for b in np.unique(be):
                sub = members[be == b]
                bz = _quantile_bins(np.log(sZ[sub]), ns)
                for z in np.unique(bz):
                    cell[sub[bz == z]] = next_id
                    next_id += 1
    return cell


def gauss_markov_weights(
    Ec: Tensor,
    sA: Tensor,
    sZ: Tensor,
    centric: Union[Tensor, bool],
    shell: Union[np.ndarray, Tensor],
    nu: Optional[float] = None,
    *,
    n_draws: int = 4,
    n_draws_centric: int = 32,
    seed: int = 1,
    min_count: int = 50,
    cells: Optional[dict[str, int]] = None,
    quadrature: Optional[dict[str, Any]] = None,
    noise_model: str = "measurement",
) -> GaussMarkovWeights:
    """Monte Carlo estimate of the slope ``beta`` and residual variance ``noise`` per cell.

    Truths come from the sigma_A prior and data from the target's noise model, as in
    :func:`stein_response`. Within a cell, ``beta = sum(c s) / sum(s^2)``. With
    ``noise_model="measurement"`` (the Gauss–Markov definition) ``noise`` is the
    variance of c with the truth held fixed, ``E_Delta Var(c | Delta)``, from pairs of
    independent noise draws on one truth; with ``"residual"`` it is the regression
    residual ``mean((c - beta s)^2)``, which also carries the nonlinear part of the
    response. A cell with fewer than ``min_count`` reflections
    takes the values of its shell and centric class. The posterior warm-start cache is
    saved and restored.
    """
    from phridge.contrib.intensity_ll import mli
    from phridge.contrib.intensity_ll.maps import posterior_moments

    quadrature = quadrature or {}
    warm_saved = dict(mli._WARM)
    try:
        with torch.no_grad():
            Ec, sA, sZ = torch.broadcast_tensors(Ec, sA, sZ)
            cen = torch.as_tensor(centric, device=Ec.device).bool().expand_as(Ec)
            shell_np = np.asarray(shell.cpu().numpy() if isinstance(shell, Tensor) else shell, dtype=np.int64)
            gen = torch.Generator(device=Ec.device).manual_seed(int(seed))
            np_gen = np.random.default_rng(int(seed))
            s_cs = torch.zeros_like(Ec)
            s_ss = torch.zeros_like(Ec)
            s_cc = torch.zeros_like(Ec)
            s_pair = torch.zeros_like(Ec)  # sum of (c1 - c2)^2 / 2 over truth draws
            cnt = torch.zeros_like(Ec)
            if noise_model not in ("measurement", "residual"):
                raise ValueError(f"noise_model must be 'measurement' or 'residual', got {noise_model!r}")

            def _c(e: Tensor, a_: Tensor, Zo: Tensor, z_: Tensor, c_: Tensor) -> Tensor:
                return posterior_moments(e, a_, Zo, z_, c_, nu, **quadrature).Em_mean - a_ * e

            def _run(idx: Optional[Tensor], draws: int) -> None:
                e, a_, z_, c_ = (Ec, sA, sZ, cen) if idx is None else (Ec[idx], sA[idx], sZ[idx], cen[idx])
                for _ in range(int(draws)):
                    s, E2 = _draw_truth(e, a_, c_, gen)
                    c1 = _c(e, a_, _draw_noise(E2, z_, nu, gen, np_gen), z_, c_)
                    c2 = _c(e, a_, _draw_noise(E2, z_, nu, gen, np_gen), z_, c_)
                    cs_, ss_, cc_ = 0.5 * (c1 + c2) * s, s * s, 0.5 * (c1 * c1 + c2 * c2)
                    pr = 0.5 * (c1 - c2) ** 2
                    if idx is None:
                        s_cs.add_(cs_), s_ss.add_(ss_), s_cc.add_(cc_), s_pair.add_(pr), cnt.add_(1.0)
                    else:
                        s_cs[idx] += cs_
                        s_ss[idx] += ss_
                        s_cc[idx] += cc_
                        s_pair[idx] += pr
                        cnt[idx] += 1.0

            _run(None, n_draws)
            cen_idx = torch.nonzero(cen).flatten()
            if cen_idx.numel() and n_draws_centric > n_draws:
                _run(cen_idx, n_draws_centric - n_draws)

            cs, ss, cc, pair, n = (t.cpu().numpy() for t in (s_cs, s_ss, s_cc, s_pair, cnt))
            cen_np = cen.cpu().numpy()
            cell = gauss_markov_cells(Ec.cpu().numpy(), sZ.cpu().numpy(), cen_np, shell_np, **(cells or {}))

            def _fit(sel: np.ndarray) -> tuple[float, float]:
                b = cs[sel].sum() / max(ss[sel].sum(), 1e-300)
                if noise_model == "measurement":
                    v = pair[sel].sum() / max(n[sel].sum(), 1.0)
                else:
                    v = (cc[sel].sum() - 2 * b * cs[sel].sum() + b * b * ss[sel].sum()) / max(n[sel].sum(), 1.0)
                return float(b), float(max(v, 1e-300))

            beta = np.full(Ec.shape[0], np.nan)
            noise = np.full(Ec.shape[0], np.nan)
            fallback = {}
            for s in np.unique(shell_np):
                for flag in (False, True):
                    sel = (shell_np == s) & (cen_np == flag)
                    if sel.sum():
                        fallback[(int(s), flag)] = _fit(sel if (flag is False or sel.sum() >= min_count) else cen_np)
            table: list[dict[str, Any]] = []
            for cid in np.unique(cell):
                sel = cell == cid
                k = int(sel.sum())
                s0, flag = int(shell_np[sel][0]), bool(cen_np[sel][0])
                if k >= min_count:
                    b, v = _fit(sel)
                    used = "cell"
                else:
                    b, v = fallback[(s0, flag)]
                    used = "shell"
                beta[sel], noise[sel] = b, v
                table.append({"cell": int(cid), "shell": s0, "centric": flag, "n": k, "beta": b, "noise": v,
                              "mean_Ec": float(Ec.cpu().numpy()[sel].mean()), "source": used})
    finally:
        mli._WARM.clear()
        mli._WARM.update(warm_saved)
    t = lambda x: torch.as_tensor(x, dtype=Ec.dtype, device=Ec.device)  # noqa: E731
    return GaussMarkovWeights(beta=t(beta), noise=t(noise), cell=cell, table=table)


# ---------------------------------------------------------------- data-based response
def data_based_response(
    c: Tensor,
    curvature: Tensor,
    sA: Tensor,
    centric: Union[Tensor, bool],
    shell: np.ndarray,
) -> list[dict[str, Any]]:
    """Per-shell Stein response from the observed data, two ways.

    ``c`` is the Tweedie coefficient (normalized units), the posterior mean of
    Re Delta given the data, and ``curvature`` is -d^2 log L / d E_C^2 per reflection.
    With a = 1 - sigma_A^2, the tower property and second-order Tweedie give

        score form:      R = E[c^2] / a
        curvature form:  R = a E[curvature] / (4 sigma_A^2)   acentric
                         R = a E[curvature] / sigma_A^2       centric

    Both are averages over the observed reflections of a shell. They equal the simulated
    response when the sigma_A prior and the noise model describe the data; a difference
    measures misspecification.
    """
    c, curvature, sA = (torch.as_tensor(x).detach().double().cpu() for x in (c, curvature, sA))
    cen = torch.as_tensor(centric).bool().expand_as(c).cpu().numpy()
    c, curvature, sA = c.numpy(), curvature.numpy(), sA.numpy()
    a = 1 - sA**2
    score = c**2 / a
    curv = np.where(cen, a * curvature / sA**2, a * curvature / (4 * sA**2))
    rows: list[dict[str, Any]] = []
    for s in np.unique(shell):
        row: dict[str, Any] = {"shell": int(s)}
        for label, cls in (("acentric", ~cen), ("centric", cen)):
            sel = (shell == s) & cls
            k = int(sel.sum())
            row[f"R_score_{label}"] = float(score[sel].mean()) if k else float("nan")
            row[f"R_curv_{label}"] = float(curv[sel].mean()) if k else float("nan")
            row[f"se_score_{label}"] = float(score[sel].std() / np.sqrt(k)) if k > 1 else float("nan")
            row[f"se_curv_{label}"] = float(curv[sel].std() / np.sqrt(k)) if k > 1 else float("nan")
        rows.append(row)
    return rows
