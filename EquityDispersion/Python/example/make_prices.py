"""Write the made-up closes of the example trade: correlated lognormal paths on consecutive
observation days, from a fixed seed. They are illustrative, not market data.

    python Python/example/make_prices.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dispersion_model import TRADING_DAYS_PER_YEAR  # noqa: E402

# Ticker: (first close, annual vol)
NAMES = {"NAME_A": (100.0, 0.28), "NAME_B": (50.0, 0.31), "NAME_C": (80.0, 0.35),
         "NAME_D": (120.0, 0.39), "NAME_E": (60.0, 0.43), "NAME_F": (40.0, 0.49)}
INDEX = {"INDEX_X": (5000.0, 0.15)}
NAME_CORRELATION, INDEX_NAME_CORRELATION, SEED = 0.30, 0.60, 7
RETURNS_SEEN = 126


def main():
    trade = json.loads((HERE / "trade.json").read_text())
    days = pd.RangeIndex(RETURNS_SEEN + 1, name="Day")       # day 0 is the observation start

    tickers = {**NAMES, **INDEX}
    k = len(NAMES)
    corr = np.full((k + 1, k + 1), NAME_CORRELATION)
    corr[k, :] = corr[:, k] = INDEX_NAME_CORRELATION
    np.fill_diagonal(corr, 1.0)
    vols = np.array([vol for _, vol in tickers.values()])
    dt = 1 / TRADING_DAYS_PER_YEAR

    rng = np.random.default_rng(SEED)
    shocks = rng.standard_normal((len(days) - 1, k + 1)) @ np.linalg.cholesky(corr).T
    log_returns = -0.5 * vols ** 2 * dt + vols * np.sqrt(dt) * shocks
    first = np.array([price for price, _ in tickers.values()])
    paths = first * np.exp(np.vstack([np.zeros(k + 1), np.cumsum(log_returns, axis=0)]))

    folder = HERE / trade.get("prices", "prices")
    folder.mkdir(exist_ok=True)
    for j, ticker in enumerate(tickers):
        closes = pd.Series(paths[:, j], index=days, name="Close").round(4)
        closes.to_csv(folder / f"{ticker}.csv")
    print(f"Wrote {len(tickers)} series of {len(days)} closes to {folder}")


if __name__ == "__main__":
    main()
