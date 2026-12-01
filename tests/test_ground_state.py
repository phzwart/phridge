import numpy as np

from phridge.contrib.intensity_ll.ground_state import GroundStateOptions, fit_joint, joint_posterior


def _simulate(n=500, k=8, sigma_g=0.8, rho=None, noise=0.15, seed=0):
    rng = np.random.default_rng(seed)
    rho = np.linspace(0.7, 0.95, k) if rho is None else rho
    ec_c = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)          # normalised model
    v = 1 - sigma_g**2
    Z = sigma_g * ec_c + np.sqrt(v / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    E = rho[None, :] * Z[:, None] + np.sqrt((1 - rho**2)[None, :] / 2) * (
        rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k)))
    sZ = np.full((n, k), noise)
    Zo = np.abs(E) ** 2 + sZ * rng.standard_normal((n, k))
    return Zo, sZ, ec_c, Z, rho


def test_posterior_mean_is_calibrated_given_true_parameters():
    Zo, sZ, ec_c, Z, rho = _simulate()
    n, k = Zo.shape
    post = joint_posterior(Zo, sZ, np.ones((n, k), bool), np.abs(ec_c), np.zeros(n, bool), np.full(n, 0.8),
                           np.broadcast_to(rho, (n, k)), GroundStateOptions(n_scan=32, n_fine=24))
    truth = np.real(Z * np.conj(ec_c) / np.abs(ec_c))          # in-phase component of the true Z
    slope = np.polyfit(post.z_inphase, truth, 1)[0]
    assert 0.85 < slope < 1.15                                  # Tweedie posterior mean: regression slope 1
    assert np.corrcoef(post.z_inphase, truth)[0, 1] > 0.8     # phase of Z beyond the model is not measured


def test_em_recovers_sigma_g_and_rho():
    Zo, sZ, ec_c, Z, rho = _simulate(n=700, k=6, sigma_g=0.75, rho=np.array([0.6, 0.7, 0.8, 0.85, 0.9, 0.95]))
    n, k = Zo.shape
    sa_single = (0.75 * rho)[None, :]
    fit = fit_joint(Zo, sZ, np.ones((n, k), bool), np.abs(ec_c), np.zeros(n, bool), np.zeros(n, int), 1, sa_single,
                    GroundStateOptions(n_scan=32, n_fine=24, em_iterations=4), verbose=False)
    assert abs(fit["sigma_g"][0] - 0.75) < 0.07
    assert np.max(np.abs(fit["rho"][0] - rho)) < 0.08
    h = fit["loglik_history"]
    assert h[-1] >= h[0] - 1e-6


def test_factor_analysis_crossfit_picks_planted_rank():
    from phridge.contrib.intensity_ll.ground_state import factor_analysis_em, fa_heldout_loglik

    rng = np.random.default_rng(3)
    n, p, K = 4000, 20, 2
    L = rng.standard_normal((p, K)) * 0.6
    X = rng.standard_normal((n, K)) @ L.T + rng.standard_normal((n, p))
    a, b = X[: n // 2], X[n // 2:]
    held = [fa_heldout_loglik(b, factor_analysis_em(a, k)) + fa_heldout_loglik(a, factor_analysis_em(b, k)) for k in range(5)]
    assert int(np.argmax(held)) == 2
