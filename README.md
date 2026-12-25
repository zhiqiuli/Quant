# Quant

Quantitative finance research projects in derivatives pricing and risk, grouped by asset class.

## Commodity

### [Two-factor Andersen model for commodity vol surfaces](TwoFactorAndersenRiskFactorModel/) 🛢️

Two-factor Andersen commodity vol surface model for potential future exposure (PFE) risk factor
modelling.

- Overview of the model, a vol-curve fit and a synthetic-data demo
- Details in the [project README](TwoFactorAndersenRiskFactorModel/README.md)

### [Historical VaR of a WTI futures option](CommodityOptionVaR/) ⛽

Historical VaR of a WTI futures option and an at-the-money straddle, priced with the normal model.

- First page of the report, the P&L and history plots, and the pricer with tests
- Details in the [project README](CommodityOptionVaR/README.md)

### [Solar power purchase agreement](SolarPPA/) ☀️

Fair fixed price and earnings-at-risk of a power purchase agreement with a solar farm at the PJM
Western Hub.

- First two pages of the report, the hourly shape and simulated earnings figures, and the model
  with a demo on synthetic inputs and tests
- Details in the [project README](SolarPPA/README.md)

## Fixed income

### [Receiver swaption pricing with normal SABR](SABRSwaptionPricer/) 🔄

Receiver swaption pricing with the normal SABR model.

- First page of the note, the Hagan normal vol and Bachelier formulas, and tests
- Details in the [project README](SABRSwaptionPricer/README.md)

### [Euro-Bund futures option pricer](BondFutureOption/) 💶

Euro-Bund futures option pricing with normal SABR: CTD DV01, Greeks, and historical VaR / ES.

- First page of the report, the smile and VaR plots, and a demo of the model
- Details in the [project README](BondFutureOption/README.md)

## Equity

### [Equity contingent receiver swaption](EquityContingentReceiver/) ☂️

A receiver swaption that pays only if the S&P 500 closes below a barrier at expiry, a hedge against
an equity sell-off that comes with a bond rally.

- First page of the note, and the PV under two historical scenarios
- The pricer (normal SABR, equity smile, Gaussian copula) with a demo on made-up inputs and tests
- Details in the [project README](EquityContingentReceiver/README.md)

### [Equity dispersion volatility swaps](EquityDispersion/) 🌈

Mid-life valuation of an equity dispersion trade: long capped volatility swaps on a basket of
single names, short one on the index.

- First page of the report, and results on two demo baskets: PV, PV change under two historical
  scenarios and SABR fits
- The pricer with an implied vol shock grid and a SABR smile, and a made-up example trade with
  tests
- Details in the [project README](EquityDispersion/README.md)

## Credit

### [Scenario analysis of total return swaps on bond ETFs](BondEtfTrsScenario/) 📉

Scenario P&L of total return swaps on bond ETFs, paying the return on the ETFs, or equivalently
shorting them.

- The proxy bond and G-spread versus OAS figures, and a demo of the scenario
- Details in the [project README](BondEtfTrsScenario/README.md)

## Cross-asset

### [Classic option pricing](ClassicOptionPricing/) 🧮

- European option pricing: analytic, simulation, tree and PDE
- American option pricing: Longstaff-Schwartz simulation and tree
- FX option pricing

## Disclaimer

Independent private research, with no affiliation to any institution. Copyright © 2017–2027
Zhiqiu Li. All rights reserved. See the full [disclaimer](DISCLAIMER.md).
