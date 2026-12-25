# Equity contingent receiver swaption

A showcase of a project that prices an equity contingent receiver: a 1Y × 10Y receiver swaption that
pays only if the S&P 500 (SPX) closes below a barrier at expiry. The swap rate follows the normal
SABR smile, the probability of SPX below the barrier comes from the SPX smile, and a Gaussian copula
joins the two.

This folder contains the first page of the note and the core formulas, with a demo on made-up inputs
and offline tests. The full note (the correlation, the price, a QuantLib benchmark, the risk and two
historical scenarios) is available on request.

## Contents

| Path | What |
|---|---|
| `Documentation/equity_contingent_receiver_page1.pdf` | First page of the note: abstract, the payoff, and the trade and market inputs |
| `Python/equity_contingent.py` | Probability below the barrier with the smile, the swap rate distribution, and the PV |
| `Python/normal_sabr.py` | Hagan normal vol, calibration and the Bachelier receiver |
| `Python/demo.py` | Prices a trade on made-up inputs, by correlation |
| `Python/tests/test_equity_contingent.py` | Offline tests: put spread, vanilla receiver and zero-correlation limits, and a QuantLib check if it is installed |

## Run

```bash
pip install -r requirements.txt
python Python/demo.py
python Python/tests/test_equity_contingent.py
```

PV of the trade on USD 100 million under two historical scenarios (full note), $:

| | PV | Probability of SPX below the barrier |
|---|---:|---:|
| Base | 39,000 | 10.7% |
| Historical scenario A | 1,820,000 | 63.7% |
| Historical scenario B | 501,000 | 36.3% |

References: Langnau, A. (2010). A model-insensitive determination of first-hitting-time densities with
application to equity default-swaps. arXiv:1002.2573. Meucci, A. (2005). Risk and Asset Allocation.
Springer.
