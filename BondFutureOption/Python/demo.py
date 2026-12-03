"""Walk through the model on illustrative inputs (not market data): CTD -> futures DV01 -> option
value and Greeks, flat vol against a normal SABR smile, and a 1-day historical-style VaR.

    python Python/demo.py
"""
import numpy as np

from bund_option_model import (POINT_VALUE, alpha_from_atm, bachelier, conversion_factor,
                               futures_dv01, rate_risk, sabr_normal_vol, var_es)

# Illustrative inputs
F, K, T, R = 120.00, 122.00, 0.25, 0.0          # futures price, strike, years, futures-style premium
CTD_COUPON, CTD_DV01 = 2.5, 0.080               # CTD coupon (%), price change per 100 face per bp
ATM_BP, RHO, NU = 68.0, -0.05, 1.1              # smile: ATM vol (bp of yield), rho, nu


def main():
    # 1. The bridge from CTD yield to futures price
    cf = conversion_factor(CTD_COUPON, f=0.75, n=8, accrued=0.25)
    dv01_f = futures_dv01(CTD_DV01, cf)
    print(f"1. CF {cf:.4f}; DV01_F = {CTD_DV01} / {cf:.4f} = {dv01_f:.4f} futures points per bp "
          f"(EUR {dv01_f * POINT_VALUE:.2f} per contract)")

    # 2. Smile in futures-price space: vols in bp of yield x DV01_F
    alpha = alpha_from_atm(ATM_BP * dv01_f, T, RHO, NU)
    smile = lambda f: sabr_normal_vol(f, K, T, alpha, RHO, NU)
    sigma = smile(F)
    pv, delta = bachelier(F, K, T, sigma, R)
    print(f"2. Strike vol {sigma / dv01_f:.2f} bp of yield (sigma_N {sigma:.4f}); "
          f"PV EUR {pv * POINT_VALUE:.2f}, delta {delta:.4f}")

    # 3. Rate risk: flat vol (strike vol held) against SABR (strike vol re-read at the new F)
    flat = rate_risk(F, K, T, dv01_f, lambda f: sigma, R)
    sabr = rate_risk(F, K, T, dv01_f, smile, R)
    first = delta * dv01_f * POINT_VALUE
    print(f"3. DV01 flat EUR {flat['dv01']:.2f} = delta x DV01_F {first:.2f} + 1/2 gamma "
          f"{flat['gamma'] / 2:.2f}")
    print(f"   DV01 SABR EUR {sabr['dv01']:.2f}: after a 1 bp fall the strike vol moves "
          f"{sigma / dv01_f:.2f} -> {smile(F + dv01_f) / dv01_f:.2f} bp")
    print(f"   Futures to sell per call: {flat['dv01'] / (dv01_f * POINT_VALUE):.4f} flat, "
          f"{sabr['dv01'] / (dv01_f * POINT_VALUE):.4f} SABR")

    # 4. 1-day VaR / ES by full revaluation on 500 synthetic fat-tailed scenarios
    rng = np.random.default_rng(7)
    d_future = 0.40 * rng.standard_t(4, 500) / np.sqrt(2)      # daily sd about 0.40 points
    d_vol = 2.0 * dv01_f * rng.standard_normal(500)            # about 2 bp of yield vol a day
    pnl = [(bachelier(F + dF, K, T, sigma + dv, R)[0] - pv) * POINT_VALUE
           for dF, dv in zip(d_future, d_vol)]
    var, es = var_es(pnl, 0.975)
    print(f"4. 97.5% 1-day VaR EUR {var:.2f}, ES EUR {es:.2f} (flat vol, 500 scenarios)")


if __name__ == "__main__":
    main()
