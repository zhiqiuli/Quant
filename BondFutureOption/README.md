# Euro-Bund futures option pricer

A showcase of a project that prices options on Euro-Bund futures with a normal (Bachelier) model
on the futures price and a normal SABR (β = 0) smile, and measures their risk in bp of the
cheapest-to-deliver (CTD) bond's yield: DV01, gamma, vega and 1-day historical VaR / expected
shortfall.

This folder contains the first page of the report, two of its figures, and the core formulas with a
demo on illustrative inputs and offline tests. The full report (deliverable basket and CTD, futures
DV01, Greeks under a flat vol and the SABR smile, validation against Bloomberg, historical VaR and
ES, exercises with answers) is available on request.

## Contents

| Path | What |
|---|---|
| `Documentation/euro_bund_futures_option_page1.pdf` | First page of the report: abstract, pricing chain from the CTD yield to the option value, data |
| `Documentation/sabr_smile.png` | Normal SABR smile fitted to the 3M Bund option smile, and the strike's vol before and after a 1 bp fall in yield |
| `Documentation/var_histogram.png` | 1-day P&L distribution of one long call over two years of history, with VaR and ES |
| `Python/bund_option_model.py` | Conversion factor, futures DV01, Bachelier option on a future, Hagan normal vol and calibration, full-revaluation Greeks, VaR / ES |
| `Python/demo.py` | Walks through the model on illustrative inputs: DV01 = delta × futures DV01 + convexity, flat vol against SABR, VaR |
| `Python/tests/test_bund_option_model.py` | Offline tests of the CF, parity, delta, SABR limits and parameter recovery, the DV01 identity and VaR / ES |

## Run

```bash
pip install -r requirements.txt
python Python/demo.py
python Python/tests/test_bund_option_model.py
```

The futures DV01 is the bridge between CTD yield and futures price: DV01_F = CTD DV01 ÷ CF. To first
order the option's DV01 is its delta times DV01_F; full revaluation adds ½Γ.

Normal SABR smile (full report): when the yield falls, F rises, the out-of-the-money strike moves
toward the bottom of the smile and its vol falls, so the SABR DV01 is below the flat-vol DV01.

![SABR smile](Documentation/sabr_smile.png)

1-day historical VaR and ES, flat vol (full report):

![VaR histogram](Documentation/var_histogram.png)

References: Bachelier, L. (1900). Théorie de la spéculation. Annales scientifiques de l'École
Normale Supérieure, 17, 21-86. Hagan, P., Kumar, D., Lesniewski, A., Woodward, D. (2002). Managing
smile risk. Wilmott Magazine, September, 84-108.
