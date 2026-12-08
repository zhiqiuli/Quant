"""WTI futures option: Black-76 and normal (Bachelier) pricing, the premium-matched normal vol and
normal-model Greeks.

These are the pricing formulas behind the report, whose first page is
Documentation/wti_futures_option_var_page1.pdf. Prices and vols are in $/bbl; a position is a list
of (CALL or PUT, barrels) legs at one strike.
"""
import math

from scipy.optimize import brentq
from scipy.stats import norm

CALL, PUT = 1, -1


def option_time(days_to_expiry):
    """Bloomberg's option time: calendar days to option expiry on an act/365 basis."""
    return days_to_expiry / 365


def discount_factor(rate, days_to_delivery):
    """Bloomberg's premium discounting: simple act/360 deposit rate to the premium delivery date."""
    return 1 / (1 + rate * days_to_delivery / 360)


def black76(F, K, T, sigma, df, cp=CALL):
    """Black-76 value of a European option on a future; sigma is the lognormal vol (0.40 = 40%)."""
    s = sigma * math.sqrt(T)
    d1 = math.log(F / K) / s + s / 2
    return df * cp * (F * norm.cdf(cp * d1) - K * norm.cdf(cp * (d1 - s)))


def bachelier(F, K, T, sigma, df, cp=CALL):
    """Normal-model value of a European option on a future; sigma is the normal vol in $/bbl a year."""
    s = sigma * math.sqrt(T)
    d = (F - K) / s
    return df * (cp * (F - K) * norm.cdf(cp * d) + s * norm.pdf(d))


def normal_vol(F, K, T, sigma_b, df):
    """The normal vol that gives the Black-76 premium. Calls and puts share it: both models satisfy
    put-call parity, C - P = DF (F - K)."""
    target = black76(F, K, T, sigma_b, df)
    return brentq(lambda s: bachelier(F, K, T, s, df) - target, 1e-8, 10 * F, xtol=1e-14)


def value(F, K, T, sigma_n, df, legs):
    """Normal-model value of the position ($)."""
    return sum(q * bachelier(F, K, T, sigma_n, df, cp) for cp, q in legs)


def greeks(F, K, T, sigma_n, df, legs, dF=0.01, dvol=0.01):
    """Normal-model Greeks by full reprice, sigma_n held unless bumped ($):
    delta = PV(F + 1%) - PV, gamma = PV(F + 1%) + PV(F - 1%) - 2 PV, vega = PV(sigma_n + 1 bp) - PV,
    where 1 bp of the normal vol is $0.01/bbl."""
    pv = value(F, K, T, sigma_n, df, legs)
    up = value(F * (1 + dF), K, T, sigma_n, df, legs)
    dn = value(F * (1 - dF), K, T, sigma_n, df, legs)
    return dict(pv=pv, delta=up - pv, gamma=up + dn - 2 * pv,
                vega=value(F, K, T, sigma_n + dvol, df, legs) - pv)


def zero_delta_strike(F, T=None, sigma_b=None):
    """Strike at which a straddle has zero first-order delta. Normal model: DF (2N(d) - 1) = 0 at
    K = F. Black-76 (sigma_b given): DF (2N(d1) - 1) = 0 at K = F exp(sigma_b^2 T / 2)."""
    return F if sigma_b is None else F * math.exp(sigma_b**2 * T / 2)
