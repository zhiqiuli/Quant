"""Offline checks of the block calendar, the forwards, the fair price and the earnings simulation, on
the demo's synthetic history."""
import sys
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo import DAYS_LEFT, ONPEAK, position_vols, synthetic_history  # noqa: E402
from solar_ppa_model import (POSITIONS, block_hours, cov_to_delivery, day_table,  # noqa: E402
                             earnings_at_risk, expected_earnings, fair_price, farm_output, forwards,
                             hourly_calendar, nerc_holidays, offpeak_ratio, scale_prices, simulate)

YEAR = date.today().year + 1
YEARS = range(YEAR - 6, YEAR + 14)
MWH, MW = 175_000.0, 100.0
MONTHS = pd.RangeIndex(1, 13, name="m")


class CalendarTest(unittest.TestCase):
    def test_hours_and_clock_changes(self):
        for year in YEARS:
            cal = hourly_calendar(year)
            per_day = cal.groupby("date").size()
            self.assertEqual(len(per_day), (date(year + 1, 1, 1) - date(year, 1, 1)).days)
            self.assertEqual(len(cal), 24 * len(per_day))
            short, long_ = per_day[per_day == 23].index, per_day[per_day == 25].index
            self.assertEqual((len(short), len(long_)), (1, 1))
            self.assertEqual((short[0].month, short[0].weekday()), (3, 6))      # a Sunday in March
            self.assertEqual((long_[0].month, long_[0].weekday()), (11, 6))     # a Sunday in November

    def test_holidays(self):
        for year in YEARS:
            h = sorted(nerc_holidays(year))
            self.assertEqual([d.month for d in h], [1, 5, 7, 9, 11, 12])
            for d, day in zip((h[0], h[2], h[5]), (1, 4, 25)):                   # fixed date, or the Monday after a Sunday
                self.assertTrue(d.day == day or (d.day == day + 1 and d.weekday() == 0))
            self.assertTrue(h[1].weekday() == 0 and h[1].day >= 25)              # last Monday of May
            self.assertTrue(h[3].weekday() == 0 and h[3].day <= 7)               # first Monday of September
            self.assertTrue(h[4].weekday() == 3 and 22 <= h[4].day <= 28)        # fourth Thursday of November

    def test_onpeak_hours(self):
        for year in YEARS:
            cal, hours = hourly_calendar(year), block_hours(year)
            days = cal.drop_duplicates("date")
            working = days[~days["weekend"] & ~days["date"].isin(nerc_holidays(year))]
            self.assertTrue((hours["on"] == 16 * working.groupby("m").size()).all())
            self.assertTrue((hours["on"] + hours["off"] == hours["total"]).all())
            self.assertEqual(hours["total"].sum(), len(cal))
            self.assertFalse(cal.loc[cal["onpeak"], "weekend"].any())


class FairPriceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hist = synthetic_history((YEAR - 2, YEAR - 1))
        cls.fwd = forwards(pd.Series(ONPEAK, index=MONTHS, dtype=float), offpeak_ratio(cls.hist), YEAR)
        cls.hist["p"] = scale_prices(cls.hist, cls.fwd)
        cls.hist["q"] = farm_output(cls.hist, MWH, MW)
        cls.k, cls.tab = fair_price(cls.hist, cls.fwd)
        cls.days = day_table(cls.hist, cls.fwd)

    def test_all_hours_forward(self):
        h = block_hours(YEAR)
        self.assertTrue(np.allclose(self.fwd["atc"] * h["total"], self.fwd["on"] * h["on"] + self.fwd["off"] * h["off"]))
        self.assertTrue((self.fwd["off"] < self.fwd["atc"]).all() and (self.fwd["atc"] < self.fwd["on"]).all())

    def test_scaled_prices_match_forwards(self):
        avg = self.hist.groupby(["y", "m", "onpeak"])["p"].mean().reset_index()
        target = [self.fwd.loc[m, "on" if on else "off"] for m, on in zip(avg["m"], avg["onpeak"])]
        self.assertTrue(np.allclose(avg["p"], target, rtol=1e-12))

    def test_farm_output_total_and_cap(self):
        yearly = self.hist.groupby(["m", "y"])["q"].sum().groupby("m").mean().sum()
        self.assertAlmostEqual(yearly / MWH, 1.0, places=6)
        self.assertTrue(self.hist["q"].max() <= MW + 1e-9 and self.hist["q"].min() >= 0)

    def test_zero_expected_earnings_at_fair_price(self):
        self.assertAlmostEqual((self.tab["volume"] * (self.tab["capture"] - self.k)).sum(), 0.0, places=5)
        self.assertAlmostEqual(expected_earnings(self.days, self.fwd["on"], self.fwd["off"], self.k), 0.0, places=3)

    def test_forwards_30_percent_lower(self):
        low = expected_earnings(self.days, self.fwd["on"] * 0.7, self.fwd["off"] * 0.7, self.k)
        self.assertAlmostEqual(low / (-0.3 * self.k * MWH), 1.0, places=9)

    def test_flat_price_gives_the_forward(self):
        flat = self.hist.assign(price=40.0)
        fwd = forwards(pd.Series(50.0, index=MONTHS), pd.Series(1.0, index=MONTHS), YEAR)
        flat["p"] = scale_prices(flat, fwd)
        self.assertAlmostEqual(fair_price(flat, fwd)[0], 50.0, places=10)

    def test_capture_price_below_all_hours_forward(self):
        # Solar output is high at midday, when the synthetic price is low
        self.assertTrue((self.tab["rate"] < 1).all())


class EarningsAtRiskTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        FairPriceTest.setUpClass()
        cls.fwd, cls.k, cls.days = FairPriceTest.fwd, FairPriceTest.k, FairPriceTest.days
        cls.sd, cls.corr = cov_to_delivery(*position_vols(), YEAR, DAYS_LEFT)

    def test_first_month(self):
        vols, _ = position_vols()
        self.assertAlmostEqual(self.sd[1], vols[2] * np.sqrt(DAYS_LEFT / 365), places=12)
        self.assertTrue(np.allclose(np.diag(self.corr), 1) and np.linalg.eigvalsh(self.corr.to_numpy()).min() > 0)

    def test_one_vol_and_perfect_correlation(self):
        # Brownian motion: standard deviation 0.3 sqrt(T), correlation sqrt(T_i / T_j) for T_i < T_j
        p = list(POSITIONS)
        sd, corr = cov_to_delivery(pd.Series(0.3, index=p), pd.DataFrame(1.0, index=p, columns=p), YEAR, DAYS_LEFT)
        start = [(date(YEAR, m, 1) - date(YEAR, 1, 1)).days for m in MONTHS]
        t = (DAYS_LEFT + np.array(start)) / 365
        self.assertTrue(np.allclose(sd, 0.3 * np.sqrt(t)))
        self.assertAlmostEqual(corr.loc[1, 12], np.sqrt(t[0] / t[11]), places=12)

    def test_simulated_mean_and_no_forward_moves(self):
        e = simulate(self.days, self.fwd, self.sd, self.corr, self.k, YEAR, n=20_000)
        self.assertLess(abs(e.mean()), 4 * e.std() / np.sqrt(len(e)))
        e0 = simulate(self.days, self.fwd, self.sd * 0, self.corr, self.k, YEAR, n=20_000)
        self.assertLess(earnings_at_risk(e0)["ear"], earnings_at_risk(e)["ear"])

    def test_output_risk_only_leaves_forwards_fixed(self):
        a = simulate(self.days, self.fwd, self.sd, self.corr, self.k, YEAR, "output", n=2_000)
        b = simulate(self.days, self.fwd, self.sd * 0, self.corr, self.k, YEAR, "output", n=2_000)
        self.assertTrue(np.array_equal(a, b))

    def test_earnings_at_risk(self):
        r = earnings_at_risk(np.arange(1.0, 101.0))
        self.assertAlmostEqual(r["mean"], 50.5)
        self.assertAlmostEqual(r["ear"], r["mean"] - r["percentile"])
        self.assertAlmostEqual(r["percentile"], np.percentile(np.arange(1.0, 101.0), 5))


if __name__ == "__main__":
    unittest.main()
