"""Euro-Bund futures option: CTD-to-futures bridge, normal model, normal SABR smile, Greeks and VaR.

These are the formulas behind Documentation/euro_bund_futures_option_page1.pdf. Prices are per 100
face; values are in EUR per contract, where 1.00 of futures price is EUR 1,000.
"""
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

POINT_VALUE = 1_000.0   # EUR per futures point per contract (EUR 100,000 nominal)


def conversion_factor(coupon, f, n, accrued, notional=6.0):
    """Eurex conversion factor: the bond's clean price per 1 of face at the notional coupon's yield.

    coupon in %, f = years to the next coupon, n = whole years after it, accrued = fraction of a
    coupon accrued at delivery.
    """
    q = 1 + notional / 100
    return (coupon / notional * (q - q**-n) + q**-n) / q**f - coupon / 100 * accrued


def futures_dv01(ctd_dv01, cf):
    """Futures points per bp of CTD yield. The CTD's forward clean price is about F x CF, so a bond
    price move dP moves the future by dP / CF."""
    return ctd_dv01 / cf


def bachelier(F, K, T, sigma, r=0.0, call=True):
    """Value (futures points) and delta of a European option on a future; sigma in points a year.

    r = 0 for a futures-style premium (margined, as on Eurex); r > 0 discounts an upfront premium.
    """
    s = sigma * math.sqrt(T)
    d, df = (F - K) / s, math.exp(-r * T)
    if call:
        return df * ((F - K) * norm.cdf(d) + s * norm.pdf(d)), df * norm.cdf(d)
    return df * ((K - F) * norm.cdf(-d) + s * norm.pdf(d)), -df * norm.cdf(-d)


def sabr_normal_vol(F, K, T, alpha, rho, nu):
    """Hagan normal implied vol for beta = 0, here on the futures price."""
    z = nu * (F - K) / alpha
    if abs(z) < 1e-8:
        ratio = 1.0
    else:
        ratio = z / math.log((math.sqrt(1 - 2 * rho * z + z * z) + z - rho) / (1 - rho))
    return alpha * ratio * (1 + (2 - 3 * rho**2) / 24 * nu**2 * T)


def alpha_from_atm(sigma_atm, T, rho, nu):
    """alpha that reproduces the ATM normal vol exactly."""
    return sigma_atm / (1 + (2 - 3 * rho**2) / 24 * nu**2 * T)


def calibrate(F, T, sigma_atm, strikes, vols, unit=1.0, x0=(0.0, 0.5)):
    """Fit (rho, nu) by least squares; alpha is re-solved from the ATM vol at each trial.
    unit scales the residuals, e.g. DV01_F so that errors are in bp of yield vol."""
    def resid(p):
        a = alpha_from_atm(sigma_atm, T, *p)
        return [(sabr_normal_vol(F, k, T, a, *p) - v) / unit for k, v in zip(strikes, vols)]

    rho, nu = least_squares(resid, x0, bounds=([-0.999, 1e-6], [0.999, 5.0]), xtol=1e-14).x
    return alpha_from_atm(sigma_atm, T, rho, nu), rho, nu


def rate_risk(F, K, T, dv01_f, strike_vol, r=0.0):
    """PV, DV01 and gamma in EUR per contract, by full revaluation.

    A 1 bp fall in the CTD yield raises F by dv01_f. strike_vol(F) is the strike's normal vol at F:
    a constant (flat vol, sticky strike) or re-read from the SABR smile (sticky moneyness).
    """
    def value(f):
        return bachelier(f, K, T, strike_vol(f), r)[0] * POINT_VALUE

    v0, up, down = value(F), value(F + dv01_f), value(F - dv01_f)
    return {"pv": v0, "dv01": up - v0, "gamma": up + down - 2 * v0}


def var_es(pnl, level):
    """Historical VaR (k-th worst loss) and expected shortfall (mean of the k worst),
    k = ceil(n x (1 - level))."""
    k = max(1, math.ceil(round(len(pnl) * (1 - level), 9)))
    worst = np.sort(np.asarray(pnl, float))[:k]
    return -worst[-1], -worst.mean()
