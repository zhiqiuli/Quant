"""Price an equity contingent receiver on made-up inputs (not market data).

    python Python/demo.py

A 1Y x 10Y receiver swaption that pays only if the equity index closes below a barrier at expiry.
"""
import numpy as np

from equity_contingent import barrier_probability, contingent_receiver
from normal_sabr import alpha_from_atm, bachelier_receiver, hagan_normal_vol

# Illustrative inputs
T, DF, NOTIONAL, ANNUITY = 1.0, 0.96, 100e6, 8.0
F, K, ATM, RHO, NU = 0.040, 0.035, 0.0090, 0.0, 0.50               # forward, strike, normal vol, SABR rho and nu
S, B, DIV = 100.0, 80.0, 0.015                                    # index, barrier, dividend yield
VOL_BARRIER, SLOPE = 0.24, -0.0035                                # index vol at the barrier, change per index point


def main():
    NA, alpha = NOTIONAL * ANNUITY, alpha_from_atm(ATM, T, RHO, NU)
    vanilla = float(bachelier_receiver(F, K, T, hagan_normal_vol(F, K, T, alpha, RHO, NU), NOTIONAL, ANNUITY))
    flat = barrier_probability(S, B, T, VOL_BARRIER, DF, DIV)
    p = barrier_probability(S, B, T, VOL_BARRIER, DF, DIV, SLOPE)
    print(f"1. P(index below the barrier): {flat:.1%} with the vol fixed, {p:.1%} with the smile slope")
    print(f"2. Vanilla receiver: ${vanilla:,.0f}")
    print("3. Equity contingent receiver by correlation of index log returns and rate absolute returns")
    for eta in np.arange(-0.4, 0.41, 0.2):
        print(f"   {eta:+.1f}  ${contingent_receiver(F, K, T, alpha, RHO, NU, NA, p, eta):>10,.0f}")
    print(f"   At zero correlation the PV is the product of 1 and 2: ${p * vanilla:,.0f}")


if __name__ == "__main__":
    main()
