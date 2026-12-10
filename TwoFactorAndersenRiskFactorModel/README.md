# Two-factor Andersen model for commodity vol surfaces

A showcase of a project that fits the two-factor Andersen model (Andersen, 2010) to commodity
implied and historical vol curves for potential-future-exposure risk-factor modeling. The production
benchmark it is compared with is a PCA model of the futures curve.

This folder contains a short overview and a few demos that run on **synthetic data**. The full
implementation (market-data pipeline, calibration for WTI, Brent and Henry Hub, seasonality, PCA benchmark) is available on request.

## Contents

| Path | What |
|---|---|
| `Documentation/two_factor_andersen_model_pages1-2.pdf` | First two pages of the model notes: abstract, introduction, model definition, parameter interpretation and the least-squares calibration |
| `Documentation/henry_hub_simulation.png` | Henry Hub front-month Monte Carlo simulation (2.5% / 97.5% percentiles, median, initial curve) from the full implementation, 5000 paths, with seasonality |
| `Documentation/wti_pca_production_simulation.png` | Production benchmark model (PCA) performance: WTI contracts at tenors 1, 12 and 24 simulated over 1 year with contract rolling (mean, 2.5% / 97.5% percentiles) from the full implementation, 3 components, 5000 paths |
| `Documentation/wti_andersen_vs_pca_vol_by_tenor.png` | Andersen vs production PCA model: WTI vol by tenor in each model as of 2026-10-30 (PCA 2-year tenor vols; Andersen ATM curve and historical curve on the same 2 years) |
| `Documentation/wti_andersen_vs_pca_tenor24.png` | Andersen vs production PCA model: the WTI contract at tenor 24 simulated over 1 year on the same curve, daily grid and contract rolling (mean, 2.5% / 97.5% percentiles), 5000 paths each |
| `Python/andersen_model.py` | Model vol curve and a simple least-squares fit |
| `Python/demo_synthetic_fit.py` | Fits synthetic ATM implied and historical vol curves (implied above historical) and writes `Documentation/demo_fit.png` |
| `Python/tests/test_andersen_model.py` | Offline tests of the curve limits and parameter recovery |

## Run

```bash
pip install -r requirements.txt
python Python/demo_synthetic_fit.py
python Python/tests/test_andersen_model.py
```

![Synthetic demo](Documentation/demo_fit.png)

Henry Hub front-month simulation (full implementation, 2026-10-30 calibration):

![Henry Hub simulation](Documentation/henry_hub_simulation.png)

Production benchmark model (PCA) performance: WTI contracts at tenors 1, 12 and 24 simulated over 1 year
with contract rolling (full implementation, 2026-10-30 calibration on 2 years of history, 3 components):

![WTI PCA production model simulation](Documentation/wti_pca_production_simulation.png)

Andersen vs production PCA model, like for like (full implementation, WTI as of 2026-10-30: same futures curve,
daily grid and contract rolling, 5000 paths each, Andersen historical vol curve on the same 2 years of history).
Vol by tenor in each model:

![WTI vol by tenor, Andersen vs PCA](Documentation/wti_andersen_vs_pca_vol_by_tenor.png)

The contract at tenor 24 simulated over 1 year:

![WTI tenor 24 simulation, Andersen vs PCA](Documentation/wti_andersen_vs_pca_tenor24.png)

Reference: Andersen, L. (2010). Markov models for commodity futures: theory and practice.
Quantitative Finance, 10(8), 831-854.
