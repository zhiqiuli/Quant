"""Walk through the pricer on illustrative inputs (not market data): Bloomberg's time and discount
convention, Black vol to normal vol, normal-model Greeks of a call, and a zero-delta straddle.

    python Python/demo.py
"""
from wti_option_model import (CALL, PUT, bachelier, black76, discount_factor, greeks, normal_vol,
                              option_time, value, zero_delta_strike)

# Illustrative inputs
F, K, SIGMA_B, RATE = 80.00, 76.00, 0.40, 0.04      # futures, strike, Black vol, deposit rate
EXPIRY_DAYS, DELIVERY_DAYS, BBL = 100, 102, 1_000   # days to option expiry and premium delivery


def show(name, g):
    print(f"   {name:<8} PV {g['pv']:>10,.2f}  delta {g['delta']:>8,.2f}  gamma {g['gamma']:>6,.2f}"
          f"  vega {g['vega']:>6,.4f}")


def main():
    # 1. Bloomberg's convention: act/365 option time, act/360 simple discounting to delivery
    T, df = option_time(EXPIRY_DAYS), discount_factor(RATE, DELIVERY_DAYS)
    print(f"1. T = {EXPIRY_DAYS}/365 = {T:.4f}; DF = 1/(1 + {RATE} x {DELIVERY_DAYS}/360) = {df:.6f}")

    # 2. Black vol to normal vol by matching the premium; call and put share it by parity
    sn = normal_vol(F, K, T, SIGMA_B, df)
    for name, cp in (("call", CALL), ("put", PUT)):
        print(f"2. {name}: Black-76 {black76(F, K, T, SIGMA_B, df, cp) * BBL:,.2f}, normal "
              f"{bachelier(F, K, T, sn, df, cp) * BBL:,.2f} at sigma_N {sn:.4f} $/bbl")

    # 3. Normal-model Greeks: delta and gamma per 1% of F, vega per 1 bp ($0.01) of sigma_N
    print(f"3. Greeks at K = {K:.2f} ($)")
    show("call", greeks(F, K, T, sn, df, [(CALL, BBL)]))

    # 4. A straddle at K = F has zero normal-model delta; its risk is gamma and vega
    k0 = zero_delta_strike(F)
    sn0 = normal_vol(F, k0, T, SIGMA_B, df)
    print(f"4. Straddle at K = F = {k0:.2f}, sigma_N {sn0:.4f} ($)")
    for name, legs in (("call", [(CALL, BBL)]), ("put", [(PUT, BBL)]),
                       ("straddle", [(CALL, BBL), (PUT, BBL)])):
        show(name, greeks(F, k0, T, sn0, df, legs))
    up = value(F * 1.01, k0, T, sn0, df, [(CALL, BBL), (PUT, BBL)])
    dn = value(F * 0.99, k0, T, sn0, df, [(CALL, BBL), (PUT, BBL)])
    print(f"   central delta {(up - dn) / 2:.2f}: the one-sided delta is half the gamma")
    print(f"   Black-76 zero-delta strike F exp(sigma_B^2 T / 2) = "
          f"{zero_delta_strike(F, T, SIGMA_B):.2f}")


if __name__ == "__main__":
    main()
