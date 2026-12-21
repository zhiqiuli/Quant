# Fair price and earnings-at-risk of a solar power purchase agreement

A showcase of a project that prices a power purchase agreement (PPA) with a 100 MW solar farm at
the PJM Western Hub and measures its earnings-at-risk. A trading desk buys the solar farm's output
for one calendar year at a fixed price and sells it at the hub's hourly real-time price. The fair
fixed price is the solar farm's capture price: historical hourly prices are scaled to the forward
curve and weighted by the hourly output. Earnings-at-risk comes from a Monte Carlo simulation in
which the monthly forwards move until delivery and each delivery day draws a historical day.

This folder contains the first two pages of the report, two of its figures, and the model with a
demo on synthetic inputs and offline tests. The full report (the forward curve, data and checks, the
fair price by month with a worked example, the simulation, stress scenarios, validation,
limitations) is available on request.

## Contents

| Path | What |
|---|---|
| `Documentation/solar_ppa_pages1-2.pdf` | First two pages of the report: abstract, background on power prices, the forward curve and the capture price, the deal terms |
| `Documentation/solar_output_and_price_by_hour.png` | Average solar output and real-time price by hour of day, summer and winter |
| `Documentation/simulated_earnings.png` | Simulated earnings at the fair price, with the expected value and the 5th percentile |
| `Python/solar_ppa_model.py` | PJM on-peak and off-peak calendar, forwards by block, scaling of historical prices, solar farm output, fair price, covariance of the forwards to delivery, earnings simulation |
| `Python/demo.py` | Walks through the model on synthetic inputs: block hours, forwards and capture price by month, the fair price, earnings-at-risk |
| `Python/tests/test_solar_ppa_model.py` | Offline tests of the calendar, the forwards, the fair price, the covariance to delivery and the simulation |

## Run

```bash
pip install -r requirements.txt
python Python/demo.py
python Python/tests/test_solar_ppa_model.py
```

Average by hour of day, summer solid and winter dashed (full report): solar output peaks at midday
and the price in the evening or the morning, so the fair price of 76.63 $/MWh is 96% of the
average forward price.

![Solar output and price by hour of day](Documentation/solar_output_and_price_by_hour.png)

Simulated earnings at the fair price (full report): earnings fall at least $3.68 million below
their expected value in 1 year out of 20.

![Simulated earnings](Documentation/simulated_earnings.png)
