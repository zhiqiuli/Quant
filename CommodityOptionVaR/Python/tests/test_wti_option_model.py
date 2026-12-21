"""Offline checks of the convention, Black-76, the normal model, the vol match, the Greeks and the
zero-delta strikes."""
import math
import sys
import unittest
from pathlib import Path

from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wti_option_model import (CALL, PUT, bachelier, black76, discount_factor, greeks,  # noqa: E402
                              normal_vol, option_time, value, zero_delta_strike)

F, K, T, SIGMA_B, DF, SIGMA_N = 80.0, 76.0, 100 / 365, 0.40, 0.99, 30.0
STRADDLE = [(CALL, 1), (PUT, 1)]


class ConventionTest(unittest.TestCase):
    def test_time_and_discount(self):
        self.assertAlmostEqual(option_time(73), 0.2, places=15)
        self.assertAlmostEqual(discount_factor(0.036, 100), 1 / 1.01, places=15)


class Black76Test(unittest.TestCase):
    def test_textbook_value(self):
        # Hull, Options, Futures, and Other Derivatives: crude oil futures put, F = K = 20,
        # r = 9%, 4 months, 25% vol, value 1.12.
        p = black76(20.0, 20.0, 4 / 12, 0.25, math.exp(-0.09 * 4 / 12), PUT)
        self.assertAlmostEqual(p, 1.12, places=2)

    def test_put_call_parity(self):
        c, p = black76(F, K, T, SIGMA_B, DF), black76(F, K, T, SIGMA_B, DF, PUT)
        self.assertAlmostEqual(c - p, DF * (F - K), places=12)

    def test_at_the_money(self):
        half = SIGMA_B * math.sqrt(T) / 2
        self.assertAlmostEqual(black76(F, F, T, SIGMA_B, DF), DF * F * (2 * norm.cdf(half) - 1),
                               places=12)


class BachelierTest(unittest.TestCase):
    def test_put_call_parity(self):
        c, p = bachelier(F, K, T, SIGMA_N, DF), bachelier(F, K, T, SIGMA_N, DF, PUT)
        self.assertAlmostEqual(c - p, DF * (F - K), places=12)

    def test_at_the_money(self):
        self.assertAlmostEqual(bachelier(F, F, T, SIGMA_N, DF),
                               DF * SIGMA_N * math.sqrt(T / (2 * math.pi)), places=12)


class NormalVolTest(unittest.TestCase):
    def test_premium_match(self):
        sn = normal_vol(F, K, T, SIGMA_B, DF)
        self.assertAlmostEqual(bachelier(F, K, T, sn, DF), black76(F, K, T, SIGMA_B, DF), places=10)

    def test_put_shares_the_call_vol(self):
        sn = normal_vol(F, K, T, SIGMA_B, DF)
        self.assertAlmostEqual(bachelier(F, K, T, sn, DF, PUT), black76(F, K, T, SIGMA_B, DF, PUT),
                               places=10)

    def test_at_the_money_approximation(self):
        # Near the money sigma_N is close to F x sigma_B.
        self.assertAlmostEqual(normal_vol(F, F, T, SIGMA_B, DF) / (F * SIGMA_B), 1.0, places=2)


class GreeksTest(unittest.TestCase):
    def test_against_analytic(self):
        g = greeks(F, K, T, SIGMA_N, DF, [(CALL, 1)])
        s = SIGMA_N * math.sqrt(T)
        d, h = (F - K) / s, 0.01 * F
        gamma = DF * norm.pdf(d) / s
        # One-sided: delta h + gamma h^2 / 2, plus a third-order term of order 1e-5.
        self.assertAlmostEqual(g["delta"], DF * norm.cdf(d) * h + gamma * h**2 / 2, places=4)
        self.assertAlmostEqual(g["gamma"], gamma * h**2, places=5)
        self.assertAlmostEqual(g["vega"], DF * math.sqrt(T) * norm.pdf(d) * 0.01, places=6)

    def test_call_and_put_share_gamma_and_vega(self):
        c = greeks(F, K, T, SIGMA_N, DF, [(CALL, 1)])
        p = greeks(F, K, T, SIGMA_N, DF, [(PUT, 1)])
        self.assertAlmostEqual(c["gamma"], p["gamma"], places=12)
        self.assertAlmostEqual(c["vega"], p["vega"], places=12)
        self.assertAlmostEqual(c["delta"] - p["delta"], DF * 0.01 * F, places=12)


class ZeroDeltaTest(unittest.TestCase):
    def test_normal_straddle_at_the_forward(self):
        k = zero_delta_strike(F)
        g = greeks(F, k, T, SIGMA_N, DF, STRADDLE)
        dn = value(F * 0.99, k, T, SIGMA_N, DF, STRADDLE)
        self.assertAlmostEqual(g["pv"] + g["delta"] - dn, 0.0, places=12)   # PV(+1%) = PV(-1%)
        self.assertAlmostEqual(g["delta"], g["gamma"] / 2, places=12)

    def test_black_straddle(self):
        k, h = zero_delta_strike(F, T, SIGMA_B), 1e-5
        slope = (sum(black76(F + h, k, T, SIGMA_B, DF, cp) for cp in (CALL, PUT))
                 - sum(black76(F - h, k, T, SIGMA_B, DF, cp) for cp in (CALL, PUT))) / (2 * h)
        self.assertAlmostEqual(slope, 0.0, places=8)
        self.assertGreater(k, F)


if __name__ == "__main__":
    unittest.main()
