"""Mid-life valuation of an equity dispersion trade in capped volatility swaps.

The trade is long volatility swaps on a basket of single names and short a volatility swap on
the index. Each leg pays the volatility buyer

    vol amount x [min(FRV, cap) - strike]

with FRV = 100 sqrt(252 / N x sum of squared daily log returns). The observation days are the N
scheduled trading days after the observation start date, up to and including the valuation date,
and P_0 is the close on the observation start date. Before maturity, FRV is projected from the
returns seen so far and an implied vol for the days that remain:

    FRV^2 / 100^2 = (252 x sum of squared returns so far + m x (implied vol / 100)^2) / N

where m is the number of observation days still to come.

A leg table has one row per leg with the columns in LEG_COLUMNS. Vols, strikes and caps are in
vol points (16.5 means 16.5%), and the cap is absolute (for example 2.5 x strike).
"""
import math

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay,
                                    USMartinLutherKingJr, USMemorialDay, USPresidentsDay,
                                    USThanksgivingDay, nearest_workday, sunday_to_monday)

TRADING_DAYS_PER_YEAR = 252
LEG_COLUMNS = ["Ticker", "Volatility Amount (USD)", "Volatility Strike", "Volatility Cap",
               "Expected N", "Implied Vol"]
VOL_SHOCKS = (-5.0, -2.5, 0.0, 2.5, 5.0)


class NYSEHolidays(AbstractHolidayCalendar):
    """NYSE full-day holidays, used when pandas_market_calendars is not installed. A Saturday
    New Year's Day is not observed. The exchange's one-off closures are not in it."""
    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday,
                start_date=pd.Timestamp(year=2022, month=1, day=1)),     # a holiday since 2022
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


def trading_days(start, end):
    """NYSE trading days from start to end, both included."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end < start:
        return pd.DatetimeIndex([])
    try:
        import pandas_market_calendars as mcal
    except ModuleNotFoundError:
        holidays = NYSEHolidays().holidays(start=start, end=end)
        return pd.bdate_range(start, end).difference(holidays)
    schedule = mcal.get_calendar("XNYS").schedule(start_date=start, end_date=end)
    return pd.DatetimeIndex(schedule.index)


def observation_split(observation_start, as_of, valuation_date):
    """(n, m): observation days already seen up to and including as_of, and those still to come
    up to and including the valuation date."""
    one_day = pd.Timedelta(days=1)
    n = len(trading_days(pd.Timestamp(observation_start) + one_day, as_of))
    m = len(trading_days(pd.Timestamp(as_of) + one_day, valuation_date))
    return n, m


def sum_squared_log_returns(closes):
    """Sum of ln(P_t / P_t-1)^2 over a series of closes that starts with P_0."""
    prices = np.asarray(closes, dtype=float)
    if not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError("closes must be finite and positive")
    return float(np.sum(np.diff(np.log(prices)) ** 2))


def final_realized_vol(closes, expected_n):
    """FRV in vol points, once all N returns are known."""
    return 100 * math.sqrt(TRADING_DAYS_PER_YEAR * sum_squared_log_returns(closes) / expected_n)


def projected_vol(sum_sq_returns, n_remaining, expected_n, implied_vol):
    """Projected FRV in vol points: the variance realized so far over the full N, plus the
    remaining days' share of the variance at the implied vol (vol points)."""
    if implied_vol < 0:
        raise ValueError(f"implied vol {implied_vol} is negative")
    variance = (TRADING_DAYS_PER_YEAR * sum_sq_returns
                + n_remaining * (implied_vol / 100) ** 2) / expected_n
    return 100 * math.sqrt(variance)


def leg_payoff(frv, vol_amount, strike, cap=None):
    """Payoff to the volatility buyer: vol amount x [min(FRV, cap) - strike]. No cap if cap is
    None or NaN."""
    capped = frv if cap is None or pd.isna(cap) else min(frv, cap)
    return vol_amount * (capped - strike)


def discount_factor_from_days(rate, days):
    """exp(-rate x days / 365) for a flat, continuously compounded rate over calendar days."""
    return math.exp(-rate * days / 365)


def discount_factor(rate, as_of, payment_date):
    """The same between two dates."""
    return discount_factor_from_days(rate, (pd.Timestamp(payment_date) - pd.Timestamp(as_of)).days)


def value_legs(legs, sum_sq_returns, n_remaining, vol_shock=0.0):
    """Projected FRV and undiscounted payoff of each leg, with every implied vol shifted by
    vol_shock vol points. sum_sq_returns maps each ticker to its sum of squared returns so far."""
    rows = []
    for leg in legs[LEG_COLUMNS].to_dict("records"):
        implied_vol = leg["Implied Vol"] + vol_shock
        frv = projected_vol(sum_sq_returns[leg["Ticker"]], n_remaining, leg["Expected N"],
                            implied_vol)
        rows.append({
            "Ticker": leg["Ticker"],
            "Implied Vol": implied_vol,
            "Projected FRV": frv,
            "Strike": leg["Volatility Strike"],
            "Cap": leg["Volatility Cap"],
            "Vol Amount": leg["Volatility Amount (USD)"],
            "Payoff": leg_payoff(frv, leg["Volatility Amount (USD)"], leg["Volatility Strike"],
                                 leg["Volatility Cap"]),
        })
    return pd.DataFrame(rows)


def value_trade(single_names, index, sum_sq_returns, n_remaining, df=1.0,
                single_name_shock=0.0, index_shock=0.0):
    """PV of the trade to its holder, who is long the single-name legs and short the index leg.
    index_pv is the index leg's value to its volatility buyer, so dispersion_pv = single_name_pv
    - index_pv. The leg tables carry each leg's payoff to its volatility buyer."""
    single = value_legs(single_names, sum_sq_returns, n_remaining, single_name_shock)
    idx = value_legs(index, sum_sq_returns, n_remaining, index_shock)
    single_pv, index_pv = df * single["Payoff"].sum(), df * idx["Payoff"].sum()
    return {"single_name_pv": single_pv, "index_pv": index_pv,
            "dispersion_pv": single_pv - index_pv, "discount_factor": df,
            "single_names": single, "index": idx}


def vol_shock_grid(single_names, index, sum_sq_returns, n_remaining, df=1.0, shocks=VOL_SHOCKS):
    """Dispersion PV with every single-name implied vol shifted by the row shock and the index
    implied vol by the column shock, in vol points."""
    grid = pd.DataFrame(index=pd.Index(shocks, name="single-name shock"),
                        columns=pd.Index(shocks, name="index shock"), dtype=float)
    for sn_shock in shocks:
        for idx_shock in shocks:
            grid.loc[sn_shock, idx_shock] = value_trade(
                single_names, index, sum_sq_returns, n_remaining, df,
                single_name_shock=sn_shock, index_shock=idx_shock)["dispersion_pv"]
    return grid
