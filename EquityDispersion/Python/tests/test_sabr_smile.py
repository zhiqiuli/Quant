"""Offline checks of the SABR smile module: Hagan's formula against reference values, the model's
smile and its limits, both fits, and the volatility swap values."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

PYTHON = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON))
from dispersion_model import projected_vol  # noqa: E402
from sabr_smile import (VolPaths, black_otm, expected_frv, fit_hagan, fit_sabr, hagan_vol,  # noqa: E402
                        implied_vol, sabr_vols, volatility_strike, zero_vanna_vol)

PATHS = VolPaths(n_paths=40_000, n_steps=64, seed=7)
STRIKES = np.array([80, 90, 95, 97.5, 100, 102.5, 105, 110, 120.0])


class HaganTest(unittest.TestCase):
    def test_reference_values(self):
        # (forward, strike, T, alpha, beta, rho, nu) -> QuantLib 1.44 sabrVolatility
        cases = [((100, 80, 1.25, 0.25, 1.0, -0.6, 0.9), 0.3152955100422543),
                 ((100, 120, 1.25, 0.25, 1.0, -0.6, 0.9), 0.21418189752769268),
                 ((50, 40, 2.0, 2.1, 0.5, -0.3, 0.5), 0.34429658914075023),
                 ((50, 65, 2.0, 2.1, 0.5, -0.3, 0.5), 0.2756492202468657)]
        for args, expected in cases:
            self.assertAlmostEqual(float(hagan_vol(*args)), expected, places=13)

    def test_at_the_money(self):
        alpha, rho, nu, T = 0.17, -0.8, 1.7, 0.3
        expected = alpha * (1 + (rho * nu * alpha / 4 + (2 - 3 * rho ** 2) / 24 * nu ** 2) * T)
        self.assertAlmostEqual(float(hagan_vol(100, 100, T, alpha, 1.0, rho, nu)), expected, places=14)

    def test_fit_recovers_parameters(self):
        for beta, alpha in ((1.0, 0.3), (0.5, 3.0)):
            vols = hagan_vol(104, STRIKES, 1.3, alpha, beta, -0.45, 0.7)
            fit = fit_hagan(104, 1.3, STRIKES, vols, anchor=4, beta=beta)
            self.assertAlmostEqual(fit["alpha"], alpha, places=7)
            self.assertAlmostEqual(fit["rho"], -0.45, places=6)
            self.assertAlmostEqual(fit["nu"], 0.7, places=6)
            self.assertLess(fit["rmse"], 1e-6)


class BlackTest(unittest.TestCase):
    def test_implied_vol_round_trip(self):
        for k in (-0.4, -0.05, 0.0, 0.1, 0.5):
            price = float(black_otm(k, 0.3 ** 2 * 1.5))
            self.assertAlmostEqual(implied_vol(k, price, 1.5), 0.3, places=10)

    def test_no_vol_outside_the_arbitrage_range(self):
        self.assertTrue(math.isnan(implied_vol(0.1, 1.2, 1.0)))
        self.assertTrue(math.isnan(implied_vol(-0.1, 0.0, 1.0)))


class ModelTest(unittest.TestCase):
    def test_mean_of_the_variance(self):
        # The time average of (alpha_u / alpha)^2 has mean (exp(x^2) - 1) / x^2, x = nu sqrt(T).
        for x in (0.2, 0.6):
            integral, growth = PATHS.at(x)
            self.assertAlmostEqual(integral.mean(), math.expm1(x * x) / (x * x), delta=0.01)
            self.assertAlmostEqual(growth.mean(), 0.0, delta=0.002)   # alpha is a martingale

    def test_no_vol_of_vol_is_black(self):
        alpha, T = 0.3, 1.2
        vols = sabr_vols(PATHS, [-0.3, 0.0, 0.25], T, alpha, -0.5, 1e-3)
        np.testing.assert_allclose(vols, alpha, atol=2e-4)
        self.assertAlmostEqual(volatility_strike(PATHS, alpha, 1e-3, T)[0], alpha, places=6)
        frv = expected_frv(PATHS, alpha, 1e-3, T, 0.01, 150, 250, cap=75.0)
        self.assertAlmostEqual(frv["capped"], projected_vol(0.01, 150, 250, 100 * alpha), places=4)

    def test_smile_slopes_down_for_negative_rho(self):
        vols = sabr_vols(PATHS, np.log(STRIKES / 104), 1.3, 0.25, -0.6, 0.8)
        self.assertTrue(np.all(np.diff(vols[:5]) < 0))
        self.assertGreater(vols[0] - vols[4], vols[4] - vols[-1])

    def test_fit_recovers_parameters(self):
        k = np.log(STRIKES / 104)
        quotes = sabr_vols(PATHS, k, 1.3, 0.25, -0.6, 0.8)
        fit = fit_sabr(PATHS, 104, 1.3, STRIKES, quotes, anchor=4)
        self.assertAlmostEqual(fit["alpha"], 0.25, places=6)
        self.assertAlmostEqual(fit["rho"], -0.6, places=4)
        self.assertAlmostEqual(fit["nu"], 0.8, places=4)
        self.assertAlmostEqual(fit["fitted"][4], quotes[4], places=10)
        # Hagan's formula reads the same quotes with a lower vol of vol.
        self.assertLess(fit["hagan"]["nu"], 0.8)


class SwapTest(unittest.TestCase):
    def test_zero_vanna_vol_is_a_lower_bound(self):
        alpha, rho, nu, T = 0.25, -0.6, 0.8, 1.3
        vol_strike, se = volatility_strike(PATHS, alpha, nu, T)
        zero_vanna, k = zero_vanna_vol(lambda k: sabr_vols(PATHS, k, T, alpha, rho, nu)[0], T)
        self.assertLess(k, 0)
        self.assertAlmostEqual(k, -zero_vanna ** 2 * T / 2, places=9)
        self.assertLess(zero_vanna, vol_strike)
        self.assertLess(se, 0.001)

    def test_expected_frv(self):
        alpha, nu, T = 0.25, 0.8, 1.3
        open_cap = expected_frv(PATHS, alpha, nu, T, 0.004, 300, 327)
        self.assertEqual(open_cap["capped"], open_cap["uncapped"])
        capped = expected_frv(PATHS, alpha, nu, T, 0.004, 300, 327, cap=40.0)
        self.assertLess(capped["capped"], capped["uncapped"])
        self.assertAlmostEqual(capped["uncapped"], open_cap["uncapped"], places=12)
        self.assertEqual(len(capped["batches"]), PATHS.batches)
        # A fresh swap with every day to come: its expected FRV is the fair strike.
        fresh = expected_frv(PATHS, alpha, nu, T, 0.0, 327, 327)
        self.assertAlmostEqual(fresh["capped"], 100 * volatility_strike(PATHS, alpha, nu, T)[0], places=9)
        # Nothing to come: the realized vol, capped.
        done = expected_frv(PATHS, alpha, nu, T, 0.04, 0, 252, cap=15.0)
        self.assertAlmostEqual(done["uncapped"], 20.0, places=10)
        self.assertAlmostEqual(done["capped"], 15.0, places=10)


if __name__ == "__main__":
    unittest.main()
