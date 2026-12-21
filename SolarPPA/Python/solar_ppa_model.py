"""Solar power purchase agreement (PPA) at a power hub: block calendar, fair fixed price and
earnings-at-risk.

A trading desk buys a solar farm's hourly output q at a fixed price K and sells it at the hub's
hourly market price P. Earnings over the delivery year = sum over the hours of q (P - K).

Calendar: PJM on-peak hours are Monday to Friday, hour beginning 7:00 to 22:00 Eastern time, except
NERC holidays; all other hours are off-peak.

Fair price: historical hourly prices are scaled so that each month's on-peak and off-peak averages
equal the forwards. The fair price K* is the capture price, the output-weighted average of the
scaled prices, so expected earnings are zero at K*.

Earnings-at-risk (EaR): each forward moves lognormally from the valuation date until its delivery
month starts, and each delivery day draws a historical day of the same month (its prices relative
to the forward and its output together). EaR = expected earnings - 5th percentile.

A history is a frame with one row per hour and the columns y (year), m (month 1-12), date,
hb (hour beginning 0-23), weekend, onpeak, price ($/MWh) and mw (regional solar output).
"""
from __future__ import annotations

from datetime import date, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

TZ = ZoneInfo("America/New_York")
PEAK_HB = range(7, 23)          # hour beginning 7:00 to 22:00
POSITIONS = range(2, 14)        # position p: the contract that delivers p - 1 months after the current month


# Calendar -----------------------------------------------------------------------------------------

def nerc_holidays(year: int) -> set[date]:
    """New Year's Day, Memorial Day, Independence Day, Labor Day, Thanksgiving and Christmas.

    A holiday on a Sunday is observed on the Monday; a holiday on a Saturday is not moved.
    """
    fixed = [date(year, 1, 1), date(year, 7, 4), date(year, 12, 25)]
    observed = {d + timedelta(days=1) if d.weekday() == 6 else d for d in fixed}
    may31, sep1, nov1 = date(year, 5, 31), date(year, 9, 1), date(year, 11, 1)
    memorial = may31 - timedelta(days=may31.weekday())                     # last Monday of May
    labor = sep1 + timedelta(days=-sep1.weekday() % 7)                     # first Monday of September
    thanksgiving = nov1 + timedelta(days=(3 - nov1.weekday()) % 7 + 21)    # fourth Thursday of November
    return observed | {memorial, labor, thanksgiving}


def hourly_calendar(year: int) -> pd.DataFrame:
    """One row per hour of the year in Eastern time: 23 hours on the day the clocks go forward, 25 on
    the day they go back. Columns: y, m, date, hb, weekend, onpeak."""
    t = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h", tz=TZ)
    out = pd.DataFrame({"y": year, "m": t.month, "date": t.date, "hb": t.hour, "weekend": t.weekday >= 5})
    holiday = out["date"].isin(nerc_holidays(year))
    out["onpeak"] = ~out["weekend"] & ~holiday & out["hb"].isin(PEAK_HB)
    return out


def block_hours(year: int) -> pd.DataFrame:
    """On-peak, off-peak and total hours by month (1-12)."""
    cal = hourly_calendar(year)
    on, total = cal.groupby("m")["onpeak"].sum(), cal.groupby("m").size()
    return pd.DataFrame({"on": on, "off": total - on, "total": total})


# Fair price ---------------------------------------------------------------------------------------

def offpeak_ratio(hist: pd.DataFrame) -> pd.Series:
    """Historical off-peak / on-peak average price by month (1-12), mean over the years."""
    avg = hist.groupby(["y", "m", "onpeak"])["price"].mean().unstack("onpeak")
    return (avg[False] / avg[True]).groupby("m").mean()


def forwards(onpeak: pd.Series, ratio: pd.Series, year: int) -> pd.DataFrame:
    """On-peak, off-peak and all-hours forward by delivery month (1-12), $/MWh.

    onpeak: on-peak forward by month; ratio: off-peak / on-peak price by month.
    """
    h = block_hours(year)
    off = onpeak * ratio
    return pd.DataFrame({"on": onpeak, "off": off, "atc": (onpeak * h["on"] + off * h["off"]) / h["total"]})


def _block_forward(hist: pd.DataFrame, fwd: pd.DataFrame) -> np.ndarray:
    """The forward of each hour's month and block."""
    return np.where(hist["onpeak"], fwd["on"].reindex(hist["m"]).to_numpy(), fwd["off"].reindex(hist["m"]).to_numpy())


def scale_prices(hist: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
    """Historical prices scaled so that each month's on-peak and off-peak averages equal the forwards.

    Scale factor = forward / historical average price of the same year, month and block.
    """
    average = hist.groupby(["y", "m", "onpeak"])["price"].transform("mean")
    return hist["price"] * _block_forward(hist, fwd) / average


def farm_output(hist: pd.DataFrame, annual_mwh: float, capacity_mw: float) -> pd.Series:
    """Hourly output of the solar farm, MWh: the regional output scaled so that the expected yearly
    total (mean over the years, month by month) is annual_mwh, capped at capacity_mw."""
    def total(q: pd.Series) -> float:
        return float(q.groupby([hist["m"], hist["y"]]).sum().groupby("m").mean().sum())
    q = hist["mw"] * annual_mwh / total(hist["mw"])
    for _ in range(5):                                   # scale again after the cap
        q = (q * annual_mwh / total(q)).clip(upper=capacity_mw)
    return q


def fair_price(hist: pd.DataFrame, fwd: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Fair fixed price K* ($/MWh) and the table by month.

    hist needs the columns p (scale_prices) and q (farm_output). A month's capture price pools its
    historical years; its expected volume is the mean over the years. Table columns: volume (MWh),
    capture ($/MWh) and rate (capture price / all-hours forward).
    """
    g = hist.assign(qp=hist["q"] * hist["p"]).groupby("m")
    capture = g["qp"].sum() / g["q"].sum()
    volume = hist.groupby(["m", "y"])["q"].sum().groupby("m").mean()
    tab = pd.DataFrame({"volume": volume, "capture": capture, "rate": capture / fwd["atc"]})
    return float((tab["volume"] * tab["capture"]).sum() / tab["volume"].sum()), tab


# Earnings-at-risk ---------------------------------------------------------------------------------

def cov_to_delivery(vols: pd.Series, corr: pd.DataFrame, year: int, days_left: int) -> tuple[pd.Series, pd.DataFrame]:
    """Standard deviation and correlation of each on-peak forward's log change from the valuation
    date until its delivery month starts, by delivery month (1-12).

    vols, corr: annual vol and correlation of daily returns by position (POSITIONS). The valuation
    date is in the month before the delivery year, days_left days before that month ends. In that
    month the forward of month m sits at position m + 1; in month j of the delivery year the
    forwards still moving (m > j) sit at position m - j + 1. Each period adds
    vol_a x vol_b x corr_ab x its length in years to the covariance of a pair of forwards.
    """
    v, c = vols.reindex(POSITIONS).to_numpy(), corr.reindex(index=POSITIONS, columns=POSITIONS).to_numpy()
    lengths = [days_left] + [pd.Period(f"{year}-{j:02d}", "M").days_in_month for j in range(1, 12)]
    cov = np.zeros((12, 12))
    for j, days in enumerate(lengths):                   # j = 0: the rest of the valuation month
        alive = np.arange(j, 12)                         # months j + 1 to 12
        at = alive - j                                   # their places in POSITIONS
        cov[np.ix_(alive, alive)] += np.outer(v[at], v[at]) * c[np.ix_(at, at)] * days / 365
    sd = np.sqrt(np.diag(cov))
    months = pd.RangeIndex(1, 13, name="m")
    return pd.Series(sd, index=months), pd.DataFrame(cov / np.outer(sd, sd), index=months, columns=months)


def day_table(hist: pd.DataFrame, fwd: pd.DataFrame) -> pd.DataFrame:
    """One row per historical day: its year and month, and the sums that give its earnings for any
    forwards.

    Day earnings = F_on x a_on + F_off x a_off - K x qd, with a = sum over the block's hours of
    q x p / F. Columns ending _p use the month's average output by hour (price risk only); columns
    ending _o use the month's average price ratio by hour and block (output risk only).
    """
    h = hist.copy()
    h["r"] = h["p"] / _block_forward(h, fwd)             # price relative to its forward
    h["q_avg"] = h.groupby(["m", "hb"])["q"].transform("mean")
    h["r_avg"] = h.groupby(["m", "hb", "onpeak"])["r"].transform("mean")
    cols = {}
    for tag, q, r in (("", "q", "r"), ("_p", "q_avg", "r"), ("_o", "q", "r_avg")):
        x = h[q] * h[r]
        cols[f"a_on{tag}"] = x.where(h["onpeak"], 0.0)
        cols[f"a_off{tag}"] = x.where(~h["onpeak"], 0.0)
        cols[f"qd{tag}"] = h[q]
    return pd.DataFrame(cols).groupby([h["date"], h["y"], h["m"]]).sum().reset_index()


def simulate(days: pd.DataFrame, fwd: pd.DataFrame, sd: pd.Series, corr: pd.DataFrame, k: float, year: int,
             mode: str = "both", n: int = 10_000, seed: int = 7) -> np.ndarray:
    """Earnings ($) of the delivery year on n paths, at the fixed price k.

    Forwards: month m's forwards move as F x exp(X_m - sd_m^2 / 2), X normal with standard
    deviations sd and correlation corr (cov_to_delivery); a month's off-peak forward moves with its
    on-peak forward. Days: each day of delivery month m draws a random historical day of month m.
    mode: both, price (average output, forwards move) or output (average prices, forwards fixed).
    """
    rng = np.random.default_rng(seed)
    tag = {"both": "", "price": "_p", "output": "_o"}[mode]
    w, v = np.linalg.eigh(np.asarray(corr, dtype=float))
    root = v * np.sqrt(np.clip(w, 0, None))              # corr = root @ root.T, also if singular
    s = np.asarray(sd, dtype=float)
    move = np.exp((rng.standard_normal((n, 12)) @ root.T) * s - s ** 2 / 2)
    if mode == "output":
        move = np.ones((n, 12))
    total = np.zeros(n)
    for m in range(1, 13):
        pool = days[days["m"] == m]
        idx = rng.integers(0, len(pool), size=(n, pd.Period(f"{year}-{m:02d}", "M").days_in_month))
        a_on, a_off, qd = (pool[f"{c}{tag}"].to_numpy()[idx].sum(axis=1) for c in ("a_on", "a_off", "qd"))
        total += move[:, m - 1] * (fwd.loc[m, "on"] * a_on + fwd.loc[m, "off"] * a_off) - k * qd
    return total


def earnings_at_risk(e: np.ndarray, level: float = 0.95) -> dict[str, float]:
    """Mean, percentile at 1 - level and EaR = mean - percentile, $."""
    p = float(np.percentile(e, 100 * (1 - level)))
    return {"mean": float(e.mean()), "percentile": p, "ear": float(e.mean() - p)}


def expected_earnings(days: pd.DataFrame, f_on: pd.Series, f_off: pd.Series, k: float) -> float:
    """Expected earnings ($) of the delivery year for given forwards by month (1-12)."""
    g = days.groupby("m")
    e = (f_on * g["a_on"].sum() + f_off * g["a_off"].sum() - k * g["qd"].sum()) / g["y"].nunique()
    return float(e.sum())
