"""Walk through the scenario on illustrative inputs (not market data): proxy bond for an IG bond
ETF, a credit and Treasury shock, the ETF scenario price and the P&L of a short TRS.

    python Python/demo.py
"""
from datetime import date

from trs_scenario import (ProxyBond, credit_shock, g_spread, scenario_ratio, treasury_shock,
                          trs_pnl, years_between)

# Illustrative inputs
VALUATION = date(2026, 6, 30)
ETF_PRICE, COUPON, WAM, YTM = 100.00, 4.50, 12.40, 0.0580   # price, coupon %, years, yield
SPREAD_NOW, SPREAD_SCENARIO = 110.0, 340.0                   # bp
NOTIONAL = -10e6                                             # we pay the total return: short
TENORS = [0.25, 2, 5, 10, 30]                                # years
CURVE = [4.30, 4.40, 4.50, 4.70, 5.00]                       # Treasury yields today, %
CHANGE = [-150.0, -110.0, -100.0, -80.0, -65.0]              # change over the window, bp


def main():
    # 1. Proxy bond
    bond = ProxyBond.from_etf(VALUATION, COUPON, WAM)
    _, coupons = bond.schedule(VALUATION)
    p0 = bond.dirty_price(YTM, VALUATION)
    print(f"1. Proxy bond: {COUPON}% to {bond.maturity:%m/%d/%Y}, {len(coupons)} coupons, "
          f"w = {bond.first_period(VALUATION):.4f}")
    print(f"   Dirty price {p0:.4f} = clean {p0 - bond.accrued(VALUATION):.4f} + accrued "
          f"{bond.accrued(VALUATION):.4f}; modified duration {bond.modified_duration(YTM, VALUATION):.2f}")

    # 2. Shocks on the proxy yield
    years = years_between(VALUATION, bond.maturity)
    ds = credit_shock(SPREAD_NOW, SPREAD_SCENARIO)
    dr = treasury_shock(TENORS, CHANGE, years)
    g = g_spread(100 * YTM, TENORS, CURVE, years) * 100
    print(f"2. G-spread {g:.2f} bp; credit {ds:+.2f} bp, Treasury at {years:.2f}y {dr:+.2f} bp")

    # 3. Scenario price and P&L
    ratio = scenario_ratio(bond, YTM, VALUATION, ds + dr)
    print(f"3. Shocked dirty price {p0 * ratio:.4f} at {100 * YTM + (ds + dr) / 100:.4f}%, "
          f"ratio {ratio:.4f}")
    print(f"   ETF {ETF_PRICE:.2f} -> {ETF_PRICE * ratio:.2f}; short TRS P&L "
          f"{trs_pnl(NOTIONAL, ratio):+,.0f}")

    # 4. Credit and Treasury alone: the Treasury rally offsets part of the credit shock
    for i, (name, shock) in enumerate((("Credit only", ds), ("Treasury only", dr))):
        r = scenario_ratio(bond, YTM, VALUATION, shock)
        print(f"{'4.' if i == 0 else '  '} {name:13} ratio {r:.4f}, P&L {trs_pnl(NOTIONAL, r):+,.0f}")


if __name__ == "__main__":
    main()
