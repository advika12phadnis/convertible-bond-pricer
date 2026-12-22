"""
Black-Scholes price of a European call on a stock with a continuous dividend yield.

    call = S * exp(-q T) * N(d1) - K * exp(-r T) * N(d2)
    d1   = [ln(S / K) + (r - q + sigma^2 / 2) T] / (sigma sqrt(T))
    d2   = d1 - sigma sqrt(T)

r and q are continuously compounded.
"""

from __future__ import annotations

import math


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution, N(x), from the error function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_call(spot: float, strike: float, T: float, r: float, q: float, sigma: float) -> float:
    """
    European call price per share.

    r, q  : continuously compounded risk-free rate and dividend yield
    sigma : annualized volatility (e.g. 0.35 for 35%)
    """
    if min(spot, strike, T, sigma) <= 0:
        raise ValueError("spot, strike, T and sigma must be positive")
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(spot / strike) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return spot * math.exp(-q * T) * norm_cdf(d1) - strike * math.exp(-r * T) * norm_cdf(d2)
