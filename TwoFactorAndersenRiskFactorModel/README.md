# Two-factor Andersen model for commodity vol surfaces

A showcase of a project that fits the two-factor Andersen model (Andersen, 2010) to commodity
implied and historical vol curves for potential-future-exposure risk-factor modeling. The production
benchmark it is compared with is a PCA model of the futures curve.

This folder contains the first two pages of the model notes, two result pictures from the full
implementation, and a demo that runs on **synthetic data** with offline tests. The full
implementation (market-data pipeline, calibration for WTI, Brent and Henry Hub, seasonality, PCA
benchmark) is available on request.

## Contents

| Path | What |
|---|---|
| `Documentation/two_factor_andersen_model_pages1-2.pdf` | First two pages of the model notes: abstract, introduction, model definition, parameter interpretation and the least-squares calibration |
| `Documentation/calibration_without_seasonality.png` | Calibration without seasonality from the full implementation: WTI ATM vols and historical vols by contract maturity, with the fitted curves |
| `Documentation/andersen_vs_pca_simulation.png` | Andersen model against the production PCA model from the full implementation: simulated mean and 2.5% / 97.5% percentiles of two tenor points of the Henry Hub curve |
| `Python/andersen_model.py` | Model vol curve and a simple least-squares fit |
| `Python/demo_synthetic_fit.py` | Fits synthetic ATM implied and historical vol curves (implied above historical) and writes `Documentation/demo_fit.png` |
| `Python/tests/test_andersen_model.py` | Offline tests of the curve limits and parameter recovery |

## Run

```bash
pip install -r requirements.txt
python Python/demo_synthetic_fit.py
python Python/tests/test_andersen_model.py
```

Calibration without seasonality (full implementation): WTI ATM vols and historical vols by contract
maturity on two market dates, with the fitted curves.

![WTI calibration without seasonality](Documentation/calibration_without_seasonality.png)

Andersen model against the production PCA model (full implementation): simulated mean and 2.5% /
97.5% percentiles of the 1M and 9M tenor points of the Henry Hub curve.

![Andersen model against production PCA](Documentation/andersen_vs_pca_simulation.png)

Reference: Andersen, L. (2010). Markov models for commodity futures: theory and practice.
Quantitative Finance, 10(8), 831-854.
