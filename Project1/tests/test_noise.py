import numpy as np
import pytest

from camchar import noise as N

K_TRUE, READ_TRUE, BLACK, WHITE = 0.27, 6.0, 528.0, 4095.0


def simulated_points(prnu=0.01, levels=None):
    levels = np.logspace(np.log10(3), np.log10(0.9 * (WHITE - BLACK) / K_TRUE), 16) if levels is None else levels
    pairs = [N.simulate_pair(e, K=K_TRUE, read_e=READ_TRUE, prnu=prnu, seed=i) for i, e in enumerate(levels)]
    return N.ptc_points(pairs, BLACK)


def test_poisson_variance_equals_mean():
    rng = np.random.default_rng(0)
    for mu in (3.0, 50.0, 2000.0):
        x = rng.poisson(mu, 400_000)
        assert x.var() == pytest.approx(mu, rel=0.02)


def test_pair_fit_recovers_gain_and_read_noise():
    m, vp, _ = simulated_points()
    fit = N.fit_ptc(m, vp, WHITE - BLACK)
    assert fit["K"] == pytest.approx(K_TRUE, rel=0.02)
    assert fit["read"] == pytest.approx(READ_TRUE, rel=0.08)


def test_single_frame_biases_gain_high():
    m, vp, vs = simulated_points(prnu=0.01)
    k_pair = N.fit_ptc(m, vp, WHITE - BLACK)["K"]
    k_single = N.fit_ptc(m, vs, WHITE - BLACK)["K"]
    assert k_single > k_pair * 1.03       


def test_points_above_70_percent_are_excluded():
    m, vp, _ = simulated_points()
    fit = N.fit_ptc(m, vp, WHITE - BLACK)
    assert not fit["used"][m >= 0.7 * (WHITE - BLACK)].any()


def test_dynamic_range_does_not_depend_on_gain():
    fit = {"K": 0.27, "dK": 0.01, "c": 3.3, "dc": 0.1, "read": np.sqrt(3.3) / 0.27}
    dr1 = N.dynamic_range(3567.0, fit)["dr_stops"]
    fit2 = {**fit, "K": 0.5, "read": np.sqrt(3.3) / 0.5}
    assert N.dynamic_range(3567.0, fit2)["dr_stops"] == pytest.approx(dr1)
    assert dr1 == pytest.approx(np.log2(3567.0 / np.sqrt(3.3)))


def test_snr_regimes_and_knee():
    r = 7.0
    assert N.snr_model(1e6, r) == pytest.approx(np.sqrt(1e6), rel=1e-4)       
    assert N.snr_model(0.01, r) == pytest.approx(0.01 / r, rel=1e-3)            
    knee = r ** 2
    assert N.snr_model(knee, r) == pytest.approx(knee / np.sqrt(2 * knee))     


def test_dark_current_slope():
    t = np.array([0.002, 0.04, 1.0, 1.0])
    d = 0.1 + 2.3 * t
    out = N.dark_current(t, d, K=0.27, dK=0.0)
    assert out["dark_e_s"] == pytest.approx(2.3 / 0.27)
