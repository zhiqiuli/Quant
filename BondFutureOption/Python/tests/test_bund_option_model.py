"""Offline checks of the CTD bridge, the normal model, the SABR smile, the Greeks and VaR / ES."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bund_option_model import (POINT_VALUE, alpha_from_atm, bachelier, calibrate,  # noqa: E402
                               conversion_factor, futures_dv01, rate_risk, sabr_normal_vol, var_es)

F, K, T, R, SIGMA, DV01_F = 120.0, 122.0, 0.25, 0.02, 7.0, 0.1


class BridgeTest(unittest.TestCase):
    def test_conversion_factor(self):
        # A 6% bond on its coupon date is worth par at a 6% yield; a lower coupon gives CF < 1.
        self.assertAlmostEqual(conversion_factor(6.0, f=1.0, n=8, accrued=0.0), 1.0, places=12)
        self.assertLess(conversion_factor(2.5, f=0.75, n=8, accrued=0.25), 1.0)

    def test_futures_move_more_than_the_bond(self):
        self.assertAlmostEqual(futures_dv01(0.08, 0.8), 0.1, places=12)


class BachelierTest(unittest.TestCase):
    def test_put_call_parity(self):
        call, put = bachelier(F, K, T, SIGMA, R)[0], bachelier(F, K, T, SIGMA, R, call=False)[0]
        self.assertAlmostEqual(call - put, math.exp(-R * T) * (F - K), places=12)

    def test_at_the_money(self):
        pv = bachelier(K, K, T, SIGMA, 0.0)[0]
        self.assertAlmostEqual(pv, SIGMA * math.sqrt(T / (2 * math.pi)), places=12)

    def test_delta_is_the_slope(self):
        h = 1e-5
        slope = (bachelier(F + h, K, T, SIGMA, R)[0] - bachelier(F - h, K, T, SIGMA, R)[0]) / (2 * h)
        self.assertAlmostEqual(bachelier(F, K, T, SIGMA, R)[1], slope, places=8)


class SabrTest(unittest.TestCase):
    RHO, NU, ATM = -0.1, 1.1, 7.0

    def alpha(self):
        return alpha_from_atm(self.ATM, T, self.RHO, self.NU)

    def test_atm_matches(self):
        self.assertAlmostEqual(sabr_normal_vol(F, F, T, self.alpha(), self.RHO, self.NU), self.ATM,
                               places=12)

    def test_flat_without_vol_of_vol(self):
        for k in (115.0, 120.0, 125.0):
            self.assertAlmostEqual(sabr_normal_vol(F, k, T, 7.0, 0.3, 1e-9), 7.0, places=6)

    def test_calibration_recovers_parameters(self):
        strikes = [F + d for d in (-4, -2, -1, 1, 2, 4)]
        vols = [sabr_normal_vol(F, k, T, self.alpha(), self.RHO, self.NU) for k in strikes]
        alpha, rho, nu = calibrate(F, T, self.ATM, strikes, vols)
        self.assertAlmostEqual(rho, self.RHO, places=6)
        self.assertAlmostEqual(nu, self.NU, places=6)
        self.assertAlmostEqual(alpha, self.alpha(), places=8)


class RiskTest(unittest.TestCase):
    def test_dv01_is_delta_times_futures_dv01_plus_convexity(self):
        flat = rate_risk(F, K, T, DV01_F, lambda f: SIGMA, R)
        delta = bachelier(F, K, T, SIGMA, R)[1]
        self.assertAlmostEqual(flat["dv01"], delta * DV01_F * POINT_VALUE + flat["gamma"] / 2, delta=0.01)

    def test_smile_lowers_dv01_of_an_out_of_the_money_call(self):
        # Symmetric smile: F up moves K > F toward the smile's low point, so the strike vol falls.
        alpha = alpha_from_atm(SIGMA, T, 0.0, 1.1)
        smile = lambda f: sabr_normal_vol(f, K, T, alpha, 0.0, 1.1)
        flat = rate_risk(F, K, T, DV01_F, lambda f: smile(F), R)
        sabr = rate_risk(F, K, T, DV01_F, smile, R)
        self.assertAlmostEqual(sabr["pv"], flat["pv"], places=10)
        self.assertLess(sabr["dv01"], flat["dv01"])


class VarTest(unittest.TestCase):
    def test_order_statistic_and_shortfall(self):
        pnl = list(range(-506, 0))          # losses 1..506
        var, es = var_es(pnl, 0.975)        # k = ceil(12.65) = 13
        self.assertEqual(var, 494)
        self.assertAlmostEqual(es, sum(range(494, 507)) / 13)
        self.assertGreaterEqual(es, var)


if __name__ == "__main__":
    unittest.main()
