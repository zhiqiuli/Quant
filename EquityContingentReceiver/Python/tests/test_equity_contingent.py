"""Offline checks of the equity contingent receiver on made-up inputs. The QuantLib check is skipped if
QuantLib is not installed."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from equity_contingent import barrier_probability, conditional_probability, contingent_receiver, forward, rate_cdf
from normal_sabr import alpha_from_atm, bachelier_receiver, hagan_normal_vol

try:
    import QuantLib as ql
except ImportError:
    ql = None

T, DF, F, K, ATM, RHO, NU, NA = 1.0, 0.96, 0.040, 0.035, 0.0090, 0.10, 0.50, 8e8
S, B, DIV, VOL, SLOPE = 100.0, 80.0, 0.015, 0.24, -0.0035
ALPHA = alpha_from_atm(ATM, T, RHO, NU)
VANILLA = float(bachelier_receiver(F, K, T, hagan_normal_vol(F, K, T, ALPHA, RHO, NU), NA, 1.0))
P = barrier_probability(S, B, T, VOL, DF, DIV, SLOPE)


def pv(p, eta):
    return contingent_receiver(F, K, T, ALPHA, RHO, NU, NA, p, eta)


class EquityContingentTest(unittest.TestCase):
    def test_probability_is_put_spread(self):
        fwd = forward(S, T, DF, DIV)

        def put(x):  # undiscounted, each strike at its own vol
            s = (VOL + SLOPE * (x - B)) * np.sqrt(T)
            d1 = np.log(fwd / x) / s + s / 2
            return x * norm.cdf(s - d1) - fwd * norm.cdf(-d1)

        self.assertAlmostEqual((put(B + 1e-3) - put(B - 1e-3)) / 2e-3, P, places=6)

    def test_barrier_always_met_gives_vanilla(self):
        self.assertLess(abs(pv(1 - 1e-12, -0.2) / VANILLA - 1), 1e-3)

    def test_zero_correlation_gives_product(self):
        self.assertLess(abs(pv(P, 0.0) / (P * VANILLA) - 1), 1e-3)

    def test_pv_increases_with_correlation(self):
        values = [pv(P, eta) for eta in (-0.6, -0.3, 0.0, 0.3, 0.6)]
        self.assertTrue(all(a < b for a, b in zip(values, values[1:])))
        self.assertLess(values[-1], VANILLA)

    def test_conditional_form_agrees(self):
        # PV = NA x integral of (K - k) P(S < B | F = k) f(k) dk, with f the density of the swap rate
        k = np.linspace(K - 0.10, K, 20001)
        mid = (k[1:] + k[:-1]) / 2
        mass = np.diff(rate_cdf(k, F, T, ALPHA, RHO, NU))
        value = NA * np.sum((K - mid) * conditional_probability(mid, F, T, ALPHA, RHO, NU, P, -0.2) * mass)
        self.assertLess(abs(value / pv(P, -0.2) - 1), 2e-3)

    @unittest.skipIf(ql is None, "QuantLib is not installed")
    def test_quantlib_benchmark(self):
        # The shift lets QuantLib's formula take negative strikes; with beta = 0 it does not change the model.
        vol = lambda x: ql.shiftedSabrVolatility(x, F, T, ALPHA, 0.0, NU, RHO, 10.0, ql.Normal)
        put = lambda x: ql.bachelierBlackFormula(ql.Option.Put, x, F, vol(x) * T**0.5)
        self.assertLess(abs(NA * put(K) / VANILLA - 1), 1e-4)
        both, inv, h = ql.BivariateCumulativeNormalDistribution(-0.2), ql.InverseCumulativeNormal(), 1e-6
        cdf = lambda x: min(max((put(x + h) - put(x - h)) / (2 * h), 1e-15), 1 - 1e-15)
        grid = np.linspace(K - 0.10, K, 1001)
        y = np.array([both(inv(cdf(x)), inv(P)) for x in grid])
        self.assertLess(abs(NA * np.sum((y[1:] + y[:-1]) / 2 * np.diff(grid)) / pv(P, -0.2) - 1), 1e-3)


if __name__ == "__main__":
    unittest.main()
