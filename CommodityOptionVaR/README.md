# Historical VaR of a WTI futures option

A showcase of a project that measures the 1-day 97.5% historical VaR of a long WTI futures option
and of an at-the-money straddle. The options are priced with the normal (Bachelier) model, at the
normal vol that gives the same premium as Bloomberg's Black-76 quote. Each historical day moves the
futures price by the 4th contract's ratio back-adjusted return and the Black vol by the same
contract's at-the-money vol change, and the option is repriced in full.

This folder contains a one-page summary of the report, two of its figures, and the pricer with a
demo on illustrative inputs and offline tests. The full report (data and checks, Bloomberg's
pricing convention, the conversion from Black to normal vol, VaR and ES with variants and tail days,
the straddle, limitations) is available on request.

## Contents

| Path | What |
|---|---|
| `Documentation/wti_futures_option_var_summary.pdf` | One-page summary: the call's 1-day P&L distribution, the futures and vol history, and the straddle's premium, Greeks and VaR |
| `Documentation/pnl_histogram.png` | 1-day P&L of one long call over 504 historical days, with VaR and ES |
| `Documentation/futures_vol_history.png` | The 4th WTI contract over two years: settlement and ratio back-adjusted price, and at-the-money Black vol |
| `Python/wti_option_model.py` | Bloomberg's time and discount convention, Black-76 and Bachelier on a future, the premium-matched normal vol, normal-model Greeks, zero-delta strikes |
| `Python/demo.py` | Walks through the pricer on illustrative inputs: Black to normal vol, the Greeks of a call, a zero-delta straddle |
| `Python/tests/test_wti_option_model.py` | Offline tests of parity, the at-the-money closed forms, a textbook Black-76 value, the vol match, the Greeks and the zero-delta strikes |

## Run

```bash
pip install -r requirements.txt
python Python/demo.py
python Python/tests/test_wti_option_model.py
```

The Greeks use the normal model with the normal vol held unless bumped: delta = PV(F + 1%) − PV,
gamma = PV(F + 1%) + PV(F − 1%) − 2 PV, vega = PV(σN + 1 bp) − PV, where 1 bp is $0.01/bbl. A
straddle struck at the futures price has zero normal-model delta, so its risk comes from gamma and
vega.

1-day P&L of the long call over 504 historical days (full report):

![P&L histogram](Documentation/pnl_histogram.png)

The 4th WTI contract: settlement and ratio back-adjusted price, and at-the-money Black vol (full
report):

![Futures and vol history](Documentation/futures_vol_history.png)

References: Bachelier, L. (1900). Théorie de la spéculation. Annales scientifiques de l'École
Normale Supérieure, 17, 21-86. Black, F. (1976). The pricing of commodity contracts. Journal of
Financial Economics, 3, 167-179.
