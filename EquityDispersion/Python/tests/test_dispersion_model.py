"""Offline checks of realized and projected vol, the capped payoff, discounting, the trade value
and its vol shocks, and the example trade from end to end."""
import contextlib
import io
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PYTHON = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON))
from dispersion_model import (discount_factor_from_days, final_realized_vol,  # noqa: E402
                              leg_payoff, projected_vol, sum_squared_log_returns, value_trade,
                              vol_shock_grid)
from price_trade import load_trade, realized  # noqa: E402


def leg_table(rows):
    return pd.DataFrame(rows, columns=["Ticker", "Volatility Amount (USD)", "Volatility Strike",
                                       "Volatility Cap", "Expected N", "Implied Vol"])


class VolTest(unittest.TestCase):
    def test_final_realized_vol(self):
        # Returns of +/- 1% every day give 100 x sqrt(252) x 1% whatever their signs.
        r, n = 0.01, 10
        closes = 100 * np.exp(np.cumsum([0.0] + [r * (-1) ** i for i in range(n)]))
        self.assertAlmostEqual(final_realized_vol(closes, n), 100 * math.sqrt(252) * r,
                               places=10)

    def test_no_returns(self):
        self.assertEqual(sum_squared_log_returns([100.0]), 0.0)
        with self.assertRaises(ValueError):
            sum_squared_log_returns([100.0, 0.0])

    def test_projection_at_the_ends(self):
        # Nothing realized yet: the implied vol. Nothing to come: the realized FRV.
        self.assertAlmostEqual(projected_vol(0.0, 250, 250, 20.0), 20.0, places=12)
        closes = 100 * np.exp(np.cumsum([0.0, 0.02, -0.01, 0.015, -0.03]))
        self.assertAlmostEqual(projected_vol(sum_squared_log_returns(closes), 0, 4, 99.0),
                               final_realized_vol(closes, 4), places=12)

    def test_projection_realizing_the_implied(self):
        # n days realized at the implied daily variance and m to come, n + m = N: the implied vol.
        n, m, vol = 100, 150, 25.0
        sum_sq = n * (vol / 100) ** 2 / 252
        self.assertAlmostEqual(projected_vol(sum_sq, m, n + m, vol), vol, places=12)

    def test_negative_implied_vol(self):
        with self.assertRaises(ValueError):
            projected_vol(0.0, 10, 10, -1.0)


class PayoffTest(unittest.TestCase):
    def test_capped_payoff(self):
        self.assertAlmostEqual(leg_payoff(30.0, 1000, 20.0, 50.0), 10_000.0)
        self.assertAlmostEqual(leg_payoff(80.0, 1000, 20.0, 50.0), 30_000.0)
        self.assertAlmostEqual(leg_payoff(15.0, 1000, 20.0, 50.0), -5_000.0)
        self.assertAlmostEqual(leg_payoff(80.0, 1000, 20.0, float("nan")), 60_000.0)
        self.assertAlmostEqual(leg_payoff(80.0, 1000, 20.0), 60_000.0)

    def test_discount_factor(self):
        self.assertEqual(discount_factor_from_days(0.0, 365), 1.0)
        self.assertAlmostEqual(discount_factor_from_days(0.05, 365), math.exp(-0.05), places=15)


class TradeTest(unittest.TestCase):
    # Nothing realized yet, so each projected FRV is its implied vol.
    SINGLE = leg_table([["A", 600, 30.0, 75.0, 250, 32.0], ["B", 400, 40.0, 100.0, 250, 37.0]])
    INDEX = leg_table([["I", 1000, 18.0, 45.0, 250, 17.0]])
    SUM_SQ = {"A": 0.0, "B": 0.0, "I": 0.0}

    def test_value(self):
        single = 600 * (32 - 30) + 400 * (37 - 40)
        index = 1000 * (17 - 18)
        result = value_trade(self.SINGLE, self.INDEX, self.SUM_SQ, 250, df=0.9)
        self.assertAlmostEqual(result["single_name_pv"], 0.9 * single, places=9)
        self.assertAlmostEqual(result["index_pv"], 0.9 * index, places=9)
        self.assertAlmostEqual(result["dispersion_pv"], 0.9 * (single - index), places=9)

    def test_shocks(self):
        # Below the caps each shock moves the PV by its vol amounts: +1000 per single-name vol
        # point, -1000 per index vol point.
        grid = vol_shock_grid(self.SINGLE, self.INDEX, self.SUM_SQ, 250)
        base = grid.loc[0.0, 0.0]
        for sn_shock in grid.index:
            for idx_shock in grid.columns:
                self.assertAlmostEqual(grid.loc[sn_shock, idx_shock],
                                       base + 1000 * sn_shock - 1000 * idx_shock, places=9)


class ImpliedVolsFileTest(unittest.TestCase):
    def test_vols_file_replaces_leg_vols(self):
        import json
        import tempfile
        example = PYTHON / "example"
        trade = json.loads((example / "trade.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _, single_names, index, _ = load_trade(example / "trade.json")
            tickers = list(single_names["Ticker"]) + list(index["Ticker"])
            pd.DataFrame({"Ticker": tickers, "Implied Vol": 10.0 + np.arange(len(tickers))}) \
                .to_csv(tmp / "vols.csv", index=False)
            for key in ("single_names", "index", "prices"):
                trade[key] = str(example / trade[key])
            trade["implied_vols"] = "vols.csv"
            del trade["implied_vol_column"]
            (tmp / "trade.json").write_text(json.dumps(trade))
            _, single_names, index, _ = load_trade(tmp / "trade.json")
            self.assertEqual(list(pd.concat([single_names, index])["Implied Vol"]),
                             list(10.0 + np.arange(len(tickers))))


class ExampleTradeTest(unittest.TestCase):
    def test_example(self):
        trade, single_names, index, prices = load_trade(PYTHON / "example" / "trade.json")
        legs = pd.concat([single_names, index])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sum_sq, n, m = realized(trade, legs, prices)
        self.assertEqual(out.getvalue(), "", "the example closes and Expected N should match")
        self.assertEqual(n + m, int(legs["Expected N"].iloc[0]))
        self.assertEqual((n, m), (126, trade["days_to_come"]))
        df = discount_factor_from_days(trade["discount_rate"], trade["calendar_days_to_valuation"])
        result = value_trade(single_names, index, sum_sq, m, df)
        self.assertTrue(math.isfinite(result["dispersion_pv"]))
        self.assertAlmostEqual(result["dispersion_pv"],
                               result["single_name_pv"] - result["index_pv"], places=6)


if __name__ == "__main__":
    unittest.main()
