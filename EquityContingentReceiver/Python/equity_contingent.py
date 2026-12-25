"""Equity contingent receiver swaption.

Payoff at expiry T:  N * A(T) * max(K - F(T), 0) * 1{S(T) < B}

The swap rate F has a normal SABR smile. The equity index S has its own smile, which enters through one
number, the equity contingent probability P(S(T) < B). A Gaussian copula with correlation eta (index log
returns against swap rate absolute returns) joins the two at expiry, so
PV = N * A * integral over k < K of P(F(T) < k and S(T) < B) dk.
"""
import numpy as np
from scipy.stats import multivariate_normal, norm

from normal_sabr import bachelier_receiver, hagan_normal_vol


def forward(S, T, df, div):
    """Index forward from the spot, the discount factor to T and a continuous dividend yield."""
    return S * np.exp(-div * T) / df


def barrier_probability(S, B, T, vol, df, div, dvol_dk=0.0):
    """P(S(T) < B): the lognormal digital put at the vol of the barrier, plus vega times the smile slope."""
    fwd = forward(S, T, df, div)
    srt = vol * np.sqrt(T)
    d1 = np.log(fwd / B) / srt + 0.5 * srt
    return norm.cdf(srt - d1) + fwd * norm.pdf(d1) * np.sqrt(T) * dvol_dk


def rate_cdf(k, F, T, alpha, rho, nu, h=1e-6):
    """P(F(T) < k) from the smile: the strike derivative of the receiver price per unit annuity."""
    put = lambda x: bachelier_receiver(F, x, T, hagan_normal_vol(F, x, T, alpha, rho, nu), 1.0, 1.0)
    return (put(k + h) - put(k - h)) / (2 * h)


def conditional_probability(k, F, T, alpha, rho, nu, p_barrier, eta):
    """P(S(T) < B given F(T) = k)."""
    z = norm.ppf(np.clip(rate_cdf(k, F, T, alpha, rho, nu), 1e-15, 1 - 1e-15))
    return norm.cdf((norm.ppf(p_barrier) - eta * z) / np.sqrt(1 - eta**2))


def contingent_receiver(F, K, T, alpha, rho, nu, NA, p_barrier, eta, width=0.10, n=1001):
    """PV. NA is the notional times the annuity, p_barrier is P(S(T) < B), width is the range below K."""
    k = np.linspace(K - width, K, n)
    G = np.clip(rate_cdf(k, F, T, alpha, rho, nu), 1e-15, 1 - 1e-15)
    pts = np.column_stack([norm.ppf(G), np.full(n, norm.ppf(p_barrier))])
    joint = multivariate_normal([0, 0], [[1, eta], [eta, 1]]).cdf(pts)
    return NA * float(np.sum((joint[1:] + joint[:-1]) / 2 * np.diff(k)))
