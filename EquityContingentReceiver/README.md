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

Validation of the PV against QuantLib on USD 100 million (full note). η is the correlation between SPX
and the swap rate. QuantLib has no engine for the contingent receiver itself, so step 4 joins its two
legs with its bivariate normal function.

| Step | QuantLib calculation | QuantLib | This project |
|---|---|---:|---:|
| 1. Digital put on SPX alone, pays $1, undiscounted | Narrow put spread around the barrier | $0.107 | $0.107 |
| 2. Vanilla receiver alone | Swaption engine, normal SABR vol | $803,374 | $803,407 |
| 3. Both, η = 0 | Step 1 × step 2 | $85,684 | $85,683 |
| **4. Both, η = −0.20** | **Bivariate normal function** | **$39,184** | **$39,185** |

PV on USD 100 million under a historical risk-off scenario (full note), $. The curve moves first, then the
vols:

| Case | Probability of SPX below the barrier | PV | Change |
|---|---:|---:|---:|
| Base | 10.7% | 39,000 | |
| Curve move only (rates and SPX) | 28.8% | 307,000 | +267,000 |
| Vol move only (swaption vol and SPX vol) | 17.4% | 97,000 | +58,000 |
| **All together** | **36.3%** | **501,000** | **+462,000** |

References: Langnau, A. (2010). A model-insensitive determination of first-hitting-time densities with
application to equity default-swaps. arXiv:1002.2573. Meucci, A. (2005). Risk and Asset Allocation.
Springer.
