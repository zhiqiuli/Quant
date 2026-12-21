"""Value an equity dispersion trade from a trade file, with its PV under implied vol shocks.

    python Python/price_trade.py Python/example/trade.json

The trade file is JSON. Paths in it are relative to the file:

    name                  label for the report
    single_names, index   leg tables (CSV): Ticker, Volatility Amount (USD), Volatility Strike,
                          Volatility Cap, Expected N and an implied vol column
    implied_vol_column    name of that implied vol column, in vol points
    implied_vols          optional CSV of Ticker, Implied Vol: replaces the leg tables' vols, so
                          one set of terms can be valued with vols from different sources
    discount_rate         flat, continuously compounded, act/365, to the valuation date
    prices                folder of saved closes (default "prices")

The observation period is given by dates,

    observation_start     P_0 is this date's close
    as_of                 last close observed
    valuation_date        final observation day

or by day counts, as in the example:

    days_to_come                 observation days after the last close, to the valuation date
    calendar_days_to_valuation   calendar days from the last close to the valuation date

By dates, closes run from the observation start date to as_of, both included. A ticker whose file
is not in the prices folder is downloaded from Yahoo (adjusted for splits and dividends) and saved
there. For a ticker Yahoo no longer has, save its closes there by hand as a Date,Close CSV. A
series that starts late, ends early or misses days is used with a warning: its missing returns
count as zero, as for a disrupted day.

By day counts, each ticker's closes are read from <prices>/<Ticker>.csv, a Day,Close table that
starts with P_0, and the returns seen are counted from it.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from dispersion_model import (observation_split, sum_squared_log_returns, discount_factor,
                              discount_factor_from_days, value_trade, vol_shock_grid)


def load_trade(path):
    """The trade dict, the single-name and index leg tables, and the prices folder."""
    path = Path(path)
    trade = json.loads(path.read_text())
    rename = {trade["implied_vol_column"]: "Implied Vol"} if "implied_vol_column" in trade else {}
    single_names = pd.read_csv(path.parent / trade["single_names"]).rename(columns=rename)
    index = pd.read_csv(path.parent / trade["index"]).rename(columns=rename)
    if "implied_vols" in trade:
        vols = pd.read_csv(path.parent / trade["implied_vols"]).set_index("Ticker")["Implied Vol"]
        for legs in (single_names, index):
            missing = sorted(set(legs["Ticker"]) - set(vols.index))
            if missing:
                raise ValueError(f"{trade['implied_vols']} has no implied vol for {missing}")
            legs["Implied Vol"] = legs["Ticker"].map(vols)
    return trade, single_names, index, path.parent / trade.get("prices", "prices")


def load_closes(ticker, start, end, folder):
    """Closes from start to end, both included, from folder or else from Yahoo."""
    path = Path(folder) / f"{ticker}_{start}_{end}.csv"
    if path.exists():
        closes = pd.read_csv(path, index_col="Date", parse_dates=True)["Close"]
    else:
        import yfinance as yf

        end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        data = yf.download(ticker, start=start, end=end_exclusive, auto_adjust=True,
                           progress=False)
        if data.empty:
            raise ValueError(f"{ticker}: Yahoo has no closes for {start} to {end}; save them "
                             f"as a Date,Close CSV at {path}")
        closes = data["Close"]
        if isinstance(closes, pd.DataFrame):
            closes = closes.iloc[:, 0]
        closes = closes.dropna().rename("Close").rename_axis("Date")
        path.parent.mkdir(parents=True, exist_ok=True)
        closes.to_csv(path)
    return closes


def realized(trade, legs, prices_dir):
    """Sum of squared returns so far by ticker, and (n, m) observation days seen and to come.
    Warns when a ticker's closes do not span the observation start to as_of with n returns, or
    n + m is not a leg's Expected N."""
    if "observation_start" in trade:
        start, as_of = trade["observation_start"], trade["as_of"]
        n, m = observation_split(start, as_of, trade["valuation_date"])
        sum_sq = {}
        for ticker in legs["Ticker"].unique():
            closes = load_closes(ticker, start, as_of, prices_dir)
            sum_sq[ticker] = sum_squared_log_returns(closes)
            first, last = closes.index[0], closes.index[-1]
            if first != pd.Timestamp(start) or last != pd.Timestamp(as_of) or len(closes) - 1 != n:
                print(f"Warning: {ticker} closes run {first:%Y-%m-%d} to {last:%Y-%m-%d} with "
                      f"{len(closes) - 1} returns; the trade needs {start} to {as_of} with {n}")
    else:
        sum_sq, n, m = realized_by_day_counts(trade, legs, prices_dir)
    for expected_n in sorted(legs["Expected N"].unique()):
        if n + m != expected_n:
            print(f"Warning: Expected N is {expected_n}, the calendar has {n} + {m} = {n + m} "
                  f"observation days")
    return sum_sq, n, m


def realized_by_day_counts(trade, legs, prices_dir):
    """The same for a trade file with day counts: n is the number of returns in the closes of
    <prices>/<Ticker>.csv and m is the file's days_to_come. Warns when a ticker has fewer returns."""
    sum_sq, returns = {}, {}
    for ticker in legs["Ticker"].unique():
        closes = pd.read_csv(Path(prices_dir) / f"{ticker}.csv", index_col="Day")["Close"]
        sum_sq[ticker] = sum_squared_log_returns(closes)
        returns[ticker] = len(closes) - 1
    n = max(returns.values())
    for ticker, count in returns.items():
        if count != n:
            print(f"Warning: {ticker} closes have {count} returns; the trade needs {n}")
    return sum_sq, n, int(trade["days_to_come"])


def money(value):
    return f"-${abs(value):,.2f}" if value < 0 else f"${value:,.2f}"


def print_legs(title, legs, sign=1):
    """One row per leg. sign = -1 for a short leg: its vol amount and payoff change sign, so the
    payoffs of every table are to the holder of the trade and add up to it."""
    table = legs.copy()
    table["Vol Amount"], table["Payoff"] = sign * table["Vol Amount"], sign * table["Payoff"]
    for col in ("Implied Vol", "Projected FRV", "Strike", "Cap"):
        table[col] = table[col].map(lambda v: f"{v:.2f}")
    table["Vol Amount"] = table["Vol Amount"].map(lambda v: f"{v:,.2f}")
    table["Payoff"] = table["Payoff"].map(money)
    print(f"\n{title}")
    print(table.to_string(index=False))


def print_grid(title, grid):
    table = grid.map(money)
    table.index = [f"{s:+.1f}" for s in grid.index]
    table.columns = [f"{s:+.1f}" for s in grid.columns]
    print(f"\n{title}")
    print("Rows shift every single-name implied vol, columns the index implied vol (vol points).")
    print(table.to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trade", help="trade file (JSON)")
    args = parser.parse_args()

    trade, single_names, index, prices_dir = load_trade(args.trade)
    legs = pd.concat([single_names, index])
    sum_sq, n, m = realized(trade, legs, prices_dir)
    dated = "observation_start" in trade
    rate = trade.get("discount_rate", 0.0)
    df = (discount_factor(rate, trade["as_of"], trade["valuation_date"]) if dated
          else discount_factor_from_days(rate, trade["calendar_days_to_valuation"]))

    base = value_trade(single_names, index, sum_sq, m, df)
    grid = vol_shock_grid(single_names, index, sum_sq, m, df)

    print(f"{trade['name']}: as of {trade['as_of']}, observation start "
          f"{trade['observation_start']}, valuation {trade['valuation_date']}" if dated
          else trade["name"])
    print(f"Observation days: {n} seen, {m} to come; discount factor {df:.6f}")
    print_legs("Single-name legs (long vol), undiscounted", base["single_names"])
    print_legs("Index leg (short vol: negative vol amount), undiscounted", base["index"], sign=-1)
    print(f"\nSingle-name legs PV : {money(base['single_name_pv'])}")
    print(f"Short index leg PV  : {money(-base['index_pv'])}")
    print(f"Dispersion PV       : {money(base['dispersion_pv'])}")
    print_grid("Dispersion PV under implied vol shocks", grid)
    print_grid("Change from the base PV", grid - base["dispersion_pv"])


if __name__ == "__main__":
    main()
