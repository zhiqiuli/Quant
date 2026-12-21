"""Total return swap on a bond ETF: proxy bond, credit and Treasury shocks, scenario P&L.

The ETF is represented by one bullet bond with the fund's weighted-average coupon and maturity,
priced at the fund's yield: semiannual coupons, 30/360, street convention, per 100 face. A
scenario moves the proxy's yield by a credit shock (the spread moves to its scenario level) plus a
Treasury shock (the curve's change over the scenario window, at the proxy maturity). The ETF
price moves by the proxy's dirty-price ratio.
"""
import calendar
from dataclasses import dataclass
from datetime import date

import numpy as np

BP = 1e-4


def add_months(day, months):
    """Calendar month shift; the day is clamped to the month's last day."""
    y, m = divmod(day.month - 1 + months, 12)
    year, month = day.year + y, m + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def days_30_360(start, end):
    """30/360 US (bond basis) day count."""
    d1, d2 = min(start.day, 30), end.day
    if d2 == 31 and d1 == 30:
        d2 = 30
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + d2 - d1


@dataclass(frozen=True)
class ProxyBond:
    coupon: float           # % of face a year
    maturity: date
    frequency: int = 2

    @classmethod
    def from_etf(cls, valuation, coupon, wam_years):
        """Maturity = valuation date + the fund's weighted-average maturity, in whole months."""
        return cls(coupon, add_months(valuation, max(1, round(12 * wam_years))))

    def schedule(self, settle):
        """Last coupon date on or before settle, and the coupon dates after it."""
        step, dates, k = 12 // self.frequency, [], 0
        while True:
            day = add_months(self.maturity, -k * step)
            if day <= settle:
                return day, dates[::-1]
            dates.append(day)
            k += 1

    def first_period(self, settle):
        """w: fraction of a coupon period from settle to the first coupon date."""
        prev, coupons = self.schedule(settle)
        return days_30_360(settle, coupons[0]) / days_30_360(prev, coupons[0])

    def accrued(self, settle):
        prev, _ = self.schedule(settle)
        return self.coupon / self.frequency * days_30_360(prev, settle) / (360 / self.frequency)

    def dirty_price(self, ytm, settle):
        """P(y) = sum_k c/f DF(0, d_k) + 100 DF(0, d_n), DF(0, d_k) = (1 + y/f)^-(w + k - 1)."""
        _, coupons = self.schedule(settle)
        w, n = self.first_period(settle), len(coupons)
        df = (1 + ytm / self.frequency) ** -(w + np.arange(n))
        return float(self.coupon / self.frequency * df.sum() + 100 * df[-1])

    def modified_duration(self, ytm, settle, bump=BP):
        up, down = self.dirty_price(ytm + bump, settle), self.dirty_price(ytm - bump, settle)
        return (down - up) / (2 * bump * self.dirty_price(ytm, settle))


def years_between(start, end):
    return (end - start).days / 365.25


def credit_shock(spread_now_bp, spread_scenario_bp):
    """Level shock: the spread moves to its scenario level."""
    return spread_scenario_bp - spread_now_bp


def treasury_shock(tenor_years, change_bp, years):
    """Absolute shock: the curve's change by tenor, linear in maturity, flat beyond the ends."""
    return float(np.interp(years, tenor_years, change_bp))


def g_spread(ytm, tenor_years, curve, years):
    """Yield minus the Treasury yield at the bond's own maturity, in the yield's units."""
    return ytm - float(np.interp(years, tenor_years, curve))


def scenario_ratio(bond, ytm, settle, shock_bp):
    """P(y + shock) / P(y), the proxy's dirty-price ratio applied to the ETF price."""
    return bond.dirty_price(ytm + shock_bp * BP, settle) / bond.dirty_price(ytm, settle)


def trs_pnl(notional, ratio):
    """Scenario P&L of a TRS on the ETF. notional > 0: receive the ETF's total return (long);
    notional < 0: pay it (short). The floating leg resets frequently and does not move."""
    return notional * (ratio - 1)
