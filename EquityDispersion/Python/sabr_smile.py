"""Lognormal SABR for one equity smile, and the value of a seasoned, capped volatility swap in it.

The model, for the forward F to the maturity T (years):

    dF = alpha F dW,    d alpha = nu alpha dZ,    dW dZ = rho dt        (SABR with beta = 1)

Three facts carry the module.

- The variance realized over [0, T] is the integral of alpha_t^2. It depends on the vol path
  alone, so its law is set by alpha, nu and T, not by rho. With x = nu sqrt(T) it is
  alpha^2 T I(x), where I(x) is the integral over [0, 1] of exp(2 x B_u - x^2 u) and B is a
  Brownian motion.
- Given the vol path, F_T is lognormal, so a vanilla price is the average of a Black price over
  vol paths (the mixing formula). The model's smile is computed from that average by simulation.
- Hagan et al.'s formula is an expansion in nu^2 T: at nu^2 T near 0.5 it is of the order of half
  a vol point away from the model's smile. It starts the fit and is kept for comparison, with
  any beta.

Vols and alpha are decimals, strikes k are log moneyness ln(K / F). expected_frv returns vol
points, like dispersion_model.projected_vol.

References: Hagan, Kumar, Lesniewski, Woodward (2002), Managing smile risk. Rolloos, Arslan
(2017), Taylor-made volatility swaps. Alos, Rolloos, Shiraya (2023), On the difference between
the volatility swap strike and the zero vanna implied volatility.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.special import ndtr, ndtri

TRADING_DAYS_PER_YEAR = 252
RHO_BOUND = 0.999
NU_BOUNDS = (1e-3, 5.0)


# --------------------------------------------------------------------------- Hagan's formula

def hagan_vol(forward, strike, T, alpha, beta, rho, nu):
    """Black implied vol of SABR with any beta: Hagan et al. (2002), eq. (2.17a)."""
    strike = np.asarray(strike, float)
    log_fk = np.log(forward / strike)
    fk = (forward * strike) ** ((1 - beta) / 2)
    z = nu / alpha * fk * log_fk
    x = np.log((np.sqrt(1 - 2 * rho * z + z * z) + z - rho) / (1 - rho))
    small = np.abs(z) < 1e-7
    ratio = np.where(small, 1.0, z / np.where(small, 1.0, x))
    denominator = fk * (1 + (1 - beta) ** 2 / 24 * log_fk ** 2 + (1 - beta) ** 4 / 1920 * log_fk ** 4)
    time_term = 1 + ((1 - beta) ** 2 / 24 * alpha ** 2 / fk ** 2
                     + rho * beta * nu * alpha / (4 * fk) + (2 - 3 * rho ** 2) / 24 * nu ** 2) * T
    return alpha / denominator * ratio * time_term


def _fit(alpha_for, vols_for, vols, anchor, starts, **options):
    """Shared by the two fits: alpha from the anchor quote, (rho, nu) by least squares on the
    other quotes. Returns (alpha, rho, nu, rmse in vol points)."""
    others = np.arange(len(vols)) != anchor

    def residuals(p):
        try:
            alpha = alpha_for(*p)
        except ValueError:  # no alpha reproduces the anchor quote at this (rho, nu)
            return np.full(int(others.sum()), 1e3)
        return (vols_for(alpha, *p)[others] - vols[others]) * 100

    bounds = ([-RHO_BOUND, NU_BOUNDS[0]], [RHO_BOUND, NU_BOUNDS[1]])
    best = None
    for start in starts:
        start = np.clip(start, [-0.99, 2 * NU_BOUNDS[0]], [0.99, NU_BOUNDS[1] / 2])
        solution = least_squares(residuals, start, bounds=bounds, **options)
        if best is None or solution.cost < best.cost:
            best = solution
    rho, nu = (float(v) for v in best.x)
    return alpha_for(rho, nu), rho, nu, float(np.sqrt(np.mean(best.fun ** 2)))


def fit_hagan(forward, T, strikes, vols, anchor, beta=1.0):
    """Hagan's formula fitted to one smile: alpha reproduces vols[anchor] exactly and (rho, nu)
    minimise the squared vol errors at the other strikes. Strikes are absolute levels.
    Returns {alpha, rho, nu, rmse (vol points)}."""
    strikes, vols = np.asarray(strikes, float), np.asarray(vols, float)
    scale = vols[anchor] * forward ** (1 - beta)

    def alpha_for(rho, nu):
        return brentq(lambda a: float(hagan_vol(forward, strikes[anchor], T, a, beta, rho, nu))
                      - vols[anchor], scale * 1e-3, scale * 10, xtol=1e-14)

    alpha, rho, nu, rmse = _fit(
        alpha_for, lambda a, rho, nu: hagan_vol(forward, strikes, T, a, beta, rho, nu), vols, anchor,
        [(-0.5, 0.8), (-0.7, 1.5), (-0.2, 0.3), (0.0, 0.6)], xtol=1e-12, ftol=1e-12)
    return {"alpha": alpha, "rho": rho, "nu": nu, "rmse": rmse}


# --------------------------------------------------------------------------- Black, per unit forward

def black_otm(k, w):
    """Undiscounted Black price per unit of forward of the out-of-the-money option at log
    moneyness k with total variance w: a put for k < 0, a call for k >= 0."""
    k, w = np.asarray(k, float), np.asarray(w, float)
    s = np.sqrt(w)
    d1 = -k / s + s / 2
    d2 = d1 - s
    return np.where(k < 0, np.exp(k) * ndtr(-d2) - ndtr(-d1), ndtr(d1) - np.exp(k) * ndtr(d2))


def implied_vol(k, price, T):
    """Black vol of an out-of-the-money price per unit of forward; NaN if the price is outside
    the no-arbitrage range or too small to invert."""
    if not 1e-14 < price < min(1.0, math.exp(k)):
        return float("nan")
    return math.sqrt(brentq(lambda w: float(black_otm(k, w)) - price, 1e-12, 400.0, xtol=1e-15) / T)


# --------------------------------------------------------------------------- the model

class VolPaths:
    """Vol paths on a unit time grid, shared by every smile and maturity.

    For x = nu sqrt(T), at(x) returns for each path I(x), the time average of (alpha_u / alpha)^2,
    and alpha_T / alpha - 1. The paths are not rescaled to the exact mean of I,
    (exp(x^2) - 1) / x^2: its sample mean is driven by a few very large paths, and rescaling
    would pass that error on to every average.
    The paths come in `batches` independent batches. Within a batch the end point of the Brownian
    path is stratified and half the paths mirror the other half; the batch averages give a
    standard error."""

    def __init__(self, n_paths=100_000, n_steps=128, batches=10, seed=2026):
        half = n_paths // (2 * batches)
        rng = np.random.default_rng(seed)
        self.u = np.arange(1, n_steps + 1) / n_steps
        blocks = []
        for _ in range(batches):
            walk = np.cumsum(rng.standard_normal((half, n_steps)), axis=1) / math.sqrt(n_steps)
            end = ndtri((rng.permutation(half) + rng.random(half)) / half)
            path = walk + np.outer(end - walk[:, -1], self.u)   # bridge + stratified end point
            blocks += [path, -path]
        self.B = np.vstack(blocks)
        self.batches = batches
        self._cache = {}
        # Time average of each Brownian path (trapezoid, like I) and its exact standard deviation.
        weights = np.full(n_steps, 1.0 / n_steps)
        weights[-1] /= 2
        self.J = self.B @ weights
        self.j_sd = math.sqrt(weights @ np.minimum.outer(self.u, self.u) @ weights)

    def at(self, x):
        key = round(float(x), 13)
        if key not in self._cache:
            if len(self._cache) >= 64:
                self._cache.clear()
            e2 = np.exp(2 * x * self.B - x * x * self.u)
            integral = (e2[:, :-1].sum(axis=1) + 0.5 * (1.0 + e2[:, -1])) / len(self.u)
            self._cache[key] = (integral, np.expm1(x * self.B[:, -1] - x * x / 2))
        return self._cache[key]

    def batch_means(self, values):
        return np.asarray(values, float).reshape(self.batches, -1).mean(axis=1)

    def mean(self, values):
        """(average over the paths, its standard error)."""
        means = self.batch_means(values)
        return float(means.mean()), float(means.std(ddof=1) / math.sqrt(self.batches))

    def expectation(self, x, function):
        """(E function(I(x)), its standard error, the batch estimates). The geometric time
        average G(x) of (alpha_u / alpha)^2 along a path is lognormal, so E function(G) is a
        one-dimensional integral. The paths only have to average function(I) - function(G),
        which is small, and that removes most of the sampling error."""
        integral, _ = self.at(x)
        z = np.linspace(-9.0, 9.0, 3601)
        density = np.exp(-z * z / 2) * (z[1] - z[0]) / math.sqrt(2 * math.pi)
        known = float(np.sum(function(np.exp(2 * x * self.j_sd * z - x * x / 2)) * density))
        batches = known + self.batch_means(function(integral) - function(np.exp(2 * x * self.J - x * x / 2)))
        return float(batches.mean()), float(batches.std(ddof=1) / math.sqrt(self.batches)), batches


def sabr_otm_prices(paths, k, T, alpha, rho, nu):
    """Model prices per unit of forward of the out-of-the-money options at log moneyness k:
    the Black price given the vol path, averaged over the paths."""
    integral, growth = paths.at(nu * math.sqrt(T))
    w = alpha * alpha * T * integral
    drift = rho * alpha * growth / nu - 0.5 * rho * rho * w      # ln(E[F_T | vol path] / F)
    drift -= math.log(np.mean(np.exp(drift)))                    # the forward is a martingale
    s = np.sqrt((1 - rho * rho) * w)
    forward = np.exp(drift)
    prices = []
    for kk in np.atleast_1d(np.asarray(k, float)):
        d1 = (drift - kk) / s + s / 2
        d2 = d1 - s
        price = (forward * ndtr(d1) - math.exp(kk) * ndtr(d2) if kk >= 0
                 else math.exp(kk) * ndtr(-d2) - forward * ndtr(-d1))
        prices.append(price.mean())
    return np.array(prices)


def sabr_vols(paths, k, T, alpha, rho, nu):
    """The model's Black implied vols at log moneyness k."""
    k = np.atleast_1d(np.asarray(k, float))
    return np.array([implied_vol(kk, p, T) for kk, p in zip(k, sabr_otm_prices(paths, k, T, alpha, rho, nu))])


def fit_sabr(paths, forward, T, strikes, vols, anchor):
    """Lognormal SABR fitted to one smile with the model's own implied vols: alpha reproduces
    vols[anchor] exactly and (rho, nu) minimise the squared vol errors at the other strikes.
    The fit starts from Hagan's formula. Strikes are absolute levels.
    Returns {alpha, rho, nu, rmse (vol points), fitted (model vols), hagan (that fit)}."""
    strikes, vols = np.asarray(strikes, float), np.asarray(vols, float)
    k = np.log(strikes / forward)
    hagan = fit_hagan(forward, T, strikes, vols, anchor)

    def alpha_for(rho, nu):
        return brentq(lambda a: sabr_vols(paths, k[anchor], T, a, rho, nu)[0] - vols[anchor],
                      0.3 * vols[anchor], 3 * vols[anchor], xtol=1e-12)

    alpha, rho, nu, rmse = _fit(
        alpha_for, lambda a, rho, nu: sabr_vols(paths, k, T, a, rho, nu), vols, anchor,
        [(hagan["rho"], hagan["nu"])], xtol=1e-9, ftol=1e-9, diff_step=1e-3)
    return {"alpha": alpha, "rho": rho, "nu": nu, "rmse": rmse,
            "fitted": sabr_vols(paths, k, T, alpha, rho, nu), "hagan": hagan}


# --------------------------------------------------------------------------- volatility swaps

def volatility_strike(paths, alpha, nu, T):
    """(fair strike of an uncapped volatility swap over [0, T], its standard error):
    E sqrt(realized variance)."""
    mean, se, _ = paths.expectation(nu * math.sqrt(T), np.sqrt)
    return alpha * mean, alpha * se


def expected_frv(paths, alpha, nu, T, sum_sq_returns, n_remaining, expected_n, cap=None):
    """Expected final realized vol, vol points, of a swap with n_remaining of its expected_n
    observation days still to come: FRV^2 = 100^2 (252 x sum of the squared returns seen +
    n_remaining x V) / expected_n, where V is the model's annualised variance over [0, T].

    Returns {capped: E min(FRV, cap), uncapped: E FRV, se: standard error of capped, batches:
    the batch averages of the capped FRV}."""
    x = nu * math.sqrt(T)
    seen = TRADING_DAYS_PER_YEAR * sum_sq_returns
    has_cap = cap is not None and not np.isnan(cap)

    def frv(integral):
        return 100 * np.sqrt((seen + n_remaining * alpha * alpha * integral) / expected_n)

    uncapped, se, batches = paths.expectation(x, frv)
    capped = uncapped
    if has_cap:
        capped, se, batches = paths.expectation(x, lambda integral: np.minimum(frv(integral), cap))
    return {"capped": capped, "uncapped": uncapped, "se": se, "batches": batches}


# --------------------------------------------------------------------------- from a smile

def zero_vanna_vol(vol, T):
    """(implied vol, log moneyness) at the strike where d2 = 0: k = -vol(k)^2 T / 2. It
    approximates the fair strike of a volatility swap (Rolloos and Arslan), from below in this
    model.
    vol(k) returns the implied vol at one log moneyness."""
    centre = -vol(0.0) ** 2 * T / 2
    k = brentq(lambda k: k + vol(k) ** 2 * T / 2, 4 * centre - 0.01, 0.01, xtol=1e-12)
    return vol(k), k
