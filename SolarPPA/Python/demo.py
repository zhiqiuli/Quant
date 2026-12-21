"""Walk through the model on synthetic inputs (not market data): the block calendar, the forwards,
the fair fixed price of a solar PPA and its earnings-at-risk.

    python Python/demo.py

The delivery year is the next calendar year. The history is two synthetic years of hourly hub
prices and regional solar output.
"""
from datetime import date

import numpy as np
import pandas as pd

from solar_ppa_model import (POSITIONS, block_hours, cov_to_delivery, day_table, earnings_at_risk,
                             expected_earnings, fair_price, farm_output, forwards, hourly_calendar,
                             offpeak_ratio, scale_prices, simulate)

# Illustrative inputs
YEAR = date.today().year + 1                  # delivery year
MW, CAPACITY_FACTOR = 100.0, 0.20             # the solar farm: nameplate and yearly capacity factor
ONPEAK = [98, 88, 66, 64, 68, 82, 118, 104, 84, 72, 74, 96]   # on-peak forward by month, $/MWh
DAYS_LEFT = 20                                # days from the valuation date to the end of its month
VOL_NEAR, VOL_FAR, VOL_DECAY = 0.60, 0.25, 0.30   # annual vol by position: far + (near - far) exp(-decay x months)
CORR_DECAY = 0.10                             # correlation of two positions: exp(-decay x months apart)


def synthetic_history(years, seed: int = 1) -> pd.DataFrame:
    """Hourly hub prices ($/MWh) and regional solar output (MW), made up.

    Solar output: a bell around midday, longer and higher in summer, times a cloud factor by day.
    Price: a level that is higher in summer and winter, an evening peak in summer and a morning
    peak in winter, lower at weekends and on sunny middays, with a random level by day and spikes.
    """
    rng = np.random.default_rng(seed)
    frames = []
    for y in years:
        h = hourly_calendar(y)
        day = pd.factorize(h["date"])[0]                              # day of the year, from 0
        hb = h["hb"].to_numpy()
        season = np.cos(2 * np.pi * (day - 172) / 365)                # +1 in late June, -1 in late December
        summer = (1 + season) / 2

        x = (hb - 12.0) / (5.75 + 1.5 * season)                       # hours from midday / half the day length
        cloud = rng.beta(5, 2, day.max() + 1)[day]
        h["mw"] = 1500 * (0.75 + 0.25 * season) * np.clip(1 - x ** 2, 0, None) * cloud

        evening, morning = np.exp(-0.5 * ((hb - 18) / 2.5) ** 2), np.exp(-0.5 * ((hb - 7) / 1.5) ** 2)
        shape = 0.75 + summer * 0.9 * evening + (1 - summer) * (0.6 * morning + 0.3 * evening)
        level = (45 + 25 * season ** 2) * np.where(h["weekend"], 0.9, 1.0)
        by_day = np.exp(0.25 * rng.standard_normal(day.max() + 1))[day]
        by_hour = np.exp(0.10 * rng.standard_normal(len(h)))
        spike = np.where(h["onpeak"] & (rng.random(len(h)) < 0.004), rng.uniform(3, 8, len(h)), 1.0)
        h["price"] = level * shape * by_day * by_hour * spike - 12 * h["mw"] / 1500
        frames.append(h)
    return pd.concat(frames, ignore_index=True)


def position_vols() -> tuple[pd.Series, pd.DataFrame]:
    """Annual vol and correlation of the on-peak futures' daily returns, by position."""
    p = np.array(POSITIONS)
    vols = VOL_FAR + (VOL_NEAR - VOL_FAR) * np.exp(-VOL_DECAY * (p - 2))
    corr = np.exp(-CORR_DECAY * np.abs(p[:, None] - p[None, :]))
    return pd.Series(vols, index=p), pd.DataFrame(corr, index=p, columns=p)


def main():
    hist = synthetic_history((YEAR - 2, YEAR - 1))
    months = pd.RangeIndex(1, 13, name="m")

    # 1. Block calendar of the delivery year
    hours = block_hours(YEAR)
    print(f"1. {YEAR}: {hours['on'].sum():,} on-peak and {hours['off'].sum():,} off-peak hours")

    # 2. Forwards: on-peak given, off-peak = on-peak x historical off-peak / on-peak price ratio
    fwd = forwards(pd.Series(ONPEAK, index=months, dtype=float), offpeak_ratio(hist), YEAR)
    atc = float((fwd["atc"] * hours["total"]).sum() / hours["total"].sum())

    # 3. Fair price: scale the historical prices to the forwards, weight them by the farm's output
    annual_mwh = MW * CAPACITY_FACTOR * hours["total"].sum()
    hist["p"] = scale_prices(hist, fwd)
    hist["q"] = farm_output(hist, annual_mwh, MW)
    k, tab = fair_price(hist, fwd)
    print(f"2. Forwards and capture price by month ($/MWh), expected volume {annual_mwh:,.0f} MWh")
    print("   month  on-peak  off-peak  all hours  capture   rate   volume (MWh)")
    for m in months:
        print(f"   {m:>5}  {fwd.loc[m, 'on']:>7.2f}  {fwd.loc[m, 'off']:>8.2f}  {fwd.loc[m, 'atc']:>9.2f}"
              f"  {tab.loc[m, 'capture']:>7.2f}  {tab.loc[m, 'rate']:>5.3f}  {tab.loc[m, 'volume']:>13,.0f}")
    print(f"3. Fair price K* = {k:.2f} $/MWh = {k / atc:.3f} x the all-hours forward {atc:.2f}")

    # 4. Earnings-at-risk at K = K*: forwards move until delivery, each day draws a historical day
    sd, corr = cov_to_delivery(*position_vols(), YEAR, DAYS_LEFT)
    days = day_table(hist, fwd)
    print("4. Earnings at K = K* ($ million)   expected   5th percentile   EaR 95%")
    for mode, name in (("both", "price and output"), ("price", "price only"), ("output", "output only")):
        r = earnings_at_risk(simulate(days, fwd, sd, corr, k, YEAR, mode))
        print(f"   {name:<32}  {r['mean'] / 1e6:>8.2f}  {r['percentile'] / 1e6:>15.2f}  {r['ear'] / 1e6:>8.2f}")

    # 5. Every forward 30% lower: expected earnings = -30% x K* x volume
    low = expected_earnings(days, fwd["on"] * 0.7, fwd["off"] * 0.7, k)
    print(f"5. Every forward 30% lower: expected earnings {low / 1e6:.2f} = -0.3 x K* x volume "
          f"{-0.3 * k * annual_mwh / 1e6:.2f} ($ million)")


if __name__ == "__main__":
    main()
