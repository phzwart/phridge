import numpy as np
from scipy.optimize import minimize

from phridge.contrib.intensity_ll.damping import bayes_damping_gains, height_mse, visible_fraction


def _case(seed):
    rng = np.random.default_rng(seed)
    k = 12
    s2 = np.linspace(0.01, 0.4, k)
    a = np.exp(-(rng.uniform(10, 60) + 8) * s2 / 4)
    sigma2 = rng.uniform(0.2, 3.0, k) * np.exp(3 * s2)
    n = rng.integers(200, 3000, k).astype(float)
    return a, sigma2, n


def test_closed_form_matches_numerical_minimum():
    for seed in range(5):
        a, sigma2, n = _case(seed)
        for q2 in (1e-5, 1e-3, 1e-1):
            g = bayes_damping_gains(a, sigma2, n, q2)
            res = minimize(lambda x: height_mse(x, a, sigma2, n, q2), np.zeros_like(a), method="BFGS",
                           options={"gtol": 1e-14, "maxiter": 10000})
            # rescale for a relative comparison: loss is quadratic, the minimiser is unique
            assert np.max(np.abs(res.x - g)) / np.max(np.abs(g)) < 1e-5
            assert height_mse(g, a, sigma2, n, q2) <= res.fun * (1 + 1e-9)


def test_limits():
    a, sigma2, n = _case(0)
    A = np.sum(n * a)
    g_big = bayes_damping_gains(a, sigma2, n, 1e12)
    assert abs(np.sum(n * g_big * a) / A - 1) < 1e-8      # unbiased Gauss-Markov limit
    assert np.max(np.abs(bayes_damping_gains(a, sigma2, n, 1e-12))) < 1e-6
    assert visible_fraction(a, sigma2, n, 1e12) > 1 - 1e-8
