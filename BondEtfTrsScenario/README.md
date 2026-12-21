# Scenario analysis of total return swaps on bond ETFs

A showcase of a project that measures the scenario P&L of total return swaps on three bond ETFs
(LQD, HYG and EMB), paying the return on the ETFs, or equivalently shorting them. Each ETF is
represented by a proxy bond built from Bloomberg fund analytics. In the 2020 Covid scenario, the
ETF's credit spread moves to its level at the end of the Covid window and the Treasury curve shifts
by its change over that window.

This folder contains two figures from the report and the core formulas, with a demo on
illustrative inputs and offline tests. The full report is available on request.

## Contents

| Path | What |
|---|---|
| `Documentation/proxy_bond_price_yield.png` | LQD proxy bond dirty price against yield, today and in the Covid scenario |
| `Documentation/g_spread_vs_oas.png` | G-spread and OAS, each solved from the same market price |
| `Python/trs_scenario.py` | Proxy bond, credit and Treasury shocks, ETF scenario price and TRS P&L |
| `Python/demo.py` | Walks through the scenario on illustrative inputs |
| `Python/tests/test_trs_scenario.py` | Offline tests of the day count, the proxy bond, the shocks and the P&L |

## Run

```bash
pip install -r requirements.txt
python Python/demo.py
python Python/tests/test_trs_scenario.py
```

LQD proxy bond in the Covid scenario (full report):

![Proxy bond price against yield](Documentation/proxy_bond_price_yield.png)

G-spread and OAS (full report, appendix):

![G-spread and OAS](Documentation/g_spread_vs_oas.png)
