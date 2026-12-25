# Equity dispersion volatility swaps

A showcase of a project that prices equity dispersion trades before maturity: long capped
volatility swaps on a basket of single names, short a capped volatility swap on the index. Each
leg's final realized vol is projected from the closes seen so far and, for the days to come, an
at-the-money implied vol or a lognormal SABR (β = 1) smile.

This folder contains the first page of the report, results on two demo baskets,
and the core formulas with a made-up example trade and offline tests. The full report (two baskets
leg by leg, the SABR fit of every leg, two historical scenarios, validation) is available on
request.

## Contents

| Path | What |
|---|---|
| `Documentation/equity_dispersion_baskets_page1.pdf` | First page of the report: abstract and introduction (realized vol, the capped volatility swap, volatility against variance swaps, the dispersion payoff) |
| `Documentation/sabr_fits_basket1.png` | SABR fit of every leg of one demo basket |
| `Python/dispersion_model.py` | Observation calendar, realized and projected vol, the capped payoff, the trade PV and the implied vol shock grid |
| `Python/sabr_smile.py` | Lognormal SABR for one smile: the fit, the fair strike of a volatility swap and the expected capped realized vol |
| `Python/price_trade.py` | Values a trade file: each leg, the PV and the shock grid |
| `Python/example/` | A made-up trade (six single names against an index) with simulated closes |
| `Python/tests/` | Offline tests of the pricer and of the SABR module |

## Run

```bash
pip install -r requirements.txt
python Python/price_trade.py Python/example/trade.json
python Python/tests/test_dispersion_model.py
python Python/tests/test_sabr_smile.py
```

<!-- results:start (make_showcase.py) -->
PV of two demo baskets against the S&P 500 (SPX) and their PV change under two historical scenarios,
$, to the holder of the trade, rounded to thousands:

| Basket | PV, ATM vol only | PV, SABR smile | Historical scenario A | Historical scenario B |
|---|---:|---:|---:|---:|
| Demo basket 1 | 336,000 | 316,000 | +223,000 | −54,000 |
| Demo basket 2 | −860,000 | −809,000 | +3,604,000 | +758,000 |

SABR fit of every leg of Demo basket 1, with the single names numbered: the quoted vols
at nine strikes and the fitted smile, each panel on its own vol scale.

![SABR fits of Demo basket 1](Documentation/sabr_fits_basket1.png)
<!-- results:end -->

References: Hagan, P., Kumar, D., Lesniewski, A., Woodward, D. (2002). Managing smile risk. Wilmott
Magazine. Carr, P., Lee, R. (2009). Robust replication of volatility derivatives.
