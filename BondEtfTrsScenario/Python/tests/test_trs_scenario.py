"""Offline checks of the day count, the proxy bond, the shocks and the TRS P&L."""
import sys
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trs_scenario import (ProxyBond, add_months, credit_shock, days_30_360,  # noqa: E402
                          g_spread, scenario_ratio, treasury_shock, trs_pnl)

D = date(2026, 6, 30)


class DatesTest(unittest.TestCase):
    def test_month_end_is_clamped(self):
        self.assertEqual(add_months(date(2026, 8, 31), 6), date(2027, 2, 28))

    def test_30_360(self):
        self.assertEqual(days_30_360(date(2026, 1, 31), date(2026, 7, 31)), 180)
        self.assertEqual(days_30_360(date(2026, 2, 28), date(2026, 8, 28)), 180)


class ProxyBondTest(unittest.TestCase):
    def test_maturity_in_whole_months(self):
        self.assertEqual(ProxyBond.from_etf(D, 4.5, 12.4).maturity, date(2038, 11, 30))

    def test_par_on_a_coupon_date(self):
        bond = ProxyBond(5.0, add_months(D, 120))
        self.assertAlmostEqual(bond.dirty_price(0.05, D), 100.0, places=10)
        self.assertEqual(bond.accrued(D), 0.0)

    def test_dirty_price_pulls_to_par_plus_accrued(self):
        # Between coupon dates the dirty price at yield = coupon is par grown at the yield.
        bond, settle = ProxyBond(5.0, date(2036, 6, 30)), date(2026, 9, 30)
        w = bond.first_period(settle)
        self.assertAlmostEqual(w, 0.5)
        self.assertAlmostEqual(bond.dirty_price(0.05, settle), 100 * 1.025 ** (1 - w), places=10)
        self.assertAlmostEqual(bond.accrued(settle), 1.25)

    def test_duration_against_a_finite_move(self):
        bond = ProxyBond.from_etf(D, 4.5, 12.4)
        p0, p1 = bond.dirty_price(0.058, D), bond.dirty_price(0.0581, D)
        self.assertAlmostEqual((p0 - p1) / p0 / 1e-4, bond.modified_duration(0.058, D), delta=0.01)


class ShockTest(unittest.TestCase):
    def test_credit_is_a_level_shock(self):
        self.assertEqual(credit_shock(110.0, 340.0), 230.0)

    def test_treasury_shock_is_interpolated_and_flat_beyond_the_ends(self):
        tenors, change = [2, 10, 30], [-110.0, -80.0, -60.0]
        self.assertAlmostEqual(treasury_shock(tenors, change, 20), -70.0)
        self.assertEqual(treasury_shock(tenors, change, 1), -110.0)
        self.assertEqual(treasury_shock(tenors, change, 40), -60.0)

    def test_g_spread(self):
        self.assertAlmostEqual(g_spread(5.80, [10, 30], [4.70, 5.00], 12.0), 1.07)


class PnlTest(unittest.TestCase):
    def test_short_gains_when_spreads_widen(self):
        bond = ProxyBond.from_etf(D, 4.5, 12.4)
        ratio = scenario_ratio(bond, 0.058, D, 230.0)
        self.assertLess(ratio, 1.0)
        self.assertGreater(trs_pnl(-10e6, ratio), 0.0)
        self.assertAlmostEqual(trs_pnl(-10e6, ratio), -trs_pnl(10e6, ratio))

    def test_shocks_do_not_add_linearly(self):
        # Convexity: at the wider spread the duration is lower, so the rally offsets less and the
        # combined loss exceeds the sum of the two shocks alone.
        bond = ProxyBond.from_etf(D, 4.5, 12.4)
        loss = lambda s: 1 - scenario_ratio(bond, 0.058, D, s)
        self.assertGreater(loss(230.0 - 82.0), loss(230.0) + loss(-82.0))


if __name__ == "__main__":
    unittest.main()
