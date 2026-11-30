"""Bayes-optimal damping of unshrunk (Stein-scale) difference coefficients for peak heights.

Model, per shell s with N_s reflections: the in-phase coefficient of a feature of amplitude theta is
theta a_s plus noise of variance sigma2_s; the true peak height is theta A with A = sum_s N_s a_s;
the estimate is sum_s g_s sum_{h in s} c_h. With E[theta^2] = q2 the mean squared error

    q2 (sum_s N_s g_s a_s - A)^2 + sum_s N_s g_s^2 sigma2_s

is minimised by g_s = q2 A / (1 + q2 P) * a_s / sigma2_s, P = sum_s N_s a_s^2 / sigma2_s: the
Gauss-Markov matched filter, scaled to the visible fraction q2 P / (1 + q2 P).
"""

from __future__ import annotations

import numpy as np


def bayes_damping_gains(a: np.ndarray, sigma2: np.ndarray, n: np.ndarray, q2: float) -> np.ndarray:
    """Per-shell gains g_s minimising the peak-height MSE (closed form)."""
    a, sigma2, n = (np.asarray(x, np.float64) for x in (a, sigma2, n))
    A = float(np.sum(n * a))
    P = float(np.sum(n * a**2 / sigma2))
    return q2 * A / (1.0 + q2 * P) * a / sigma2


def height_mse(g: np.ndarray, a: np.ndarray, sigma2: np.ndarray, n: np.ndarray, q2: float) -> float:
    """The loss the gains minimise: squared height bias times q2 plus the noise variance."""
    A = float(np.sum(n * a))
    return float(q2 * (np.sum(n * g * a) - A) ** 2 + np.sum(n * g**2 * sigma2))


def visible_fraction(a: np.ndarray, sigma2: np.ndarray, n: np.ndarray, q2: float) -> float:
    """Overall level q2 P / (1 + q2 P) of the damped height relative to the unbiased one."""
    P = float(np.sum(np.asarray(n) * np.asarray(a) ** 2 / np.asarray(sigma2)))
    return q2 * P / (1.0 + q2 * P)
