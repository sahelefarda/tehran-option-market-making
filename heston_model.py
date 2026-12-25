"""Heston stochastic volatility pricing and central-difference delta."""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class HestonParams:
    v0: float
    kappa: float
    theta: float
    sigma: float
    rho: float

    def __post_init__(self) -> None:
        if self.v0 <= 0 or self.theta <= 0 or self.sigma <= 0:
            raise ValueError("v0, theta, and sigma must be positive")
        if self.kappa <= 0:
            raise ValueError("kappa must be positive")
        if not -0.999 <= self.rho <= 0.999:
            raise ValueError("rho must be strictly between -1 and 1")


def _heston_char_func(
    u: complex,
    spot: float,
    strike: float,
    time_years: float,
    risk_free_rate: float,
    dividend_yield: float,
    params: HestonParams,
) -> complex:
    """Numerically stable Heston characteristic function."""
    i = 1j
    kappa, theta, sigma, rho, v0 = (
        params.kappa,
        params.theta,
        params.sigma,
        params.rho,
        params.v0,
    )
    x = math.log(spot / strike)
    drift = risk_free_rate - dividend_yield

    d = cmath.sqrt((rho * sigma * i * u - kappa) ** 2 + sigma**2 * (i * u + u * u))
    g = (kappa - rho * sigma * i * u - d) / (kappa - rho * sigma * i * u + d)

    exp_dt = cmath.exp(-d * time_years)
    one_minus_g_exp = 1.0 - g * exp_dt
    one_minus_g = 1.0 - g

    c_term = i * u * (x + drift * time_years) + (kappa * theta / (sigma**2)) * (
        (kappa - rho * sigma * i * u - d) * time_years
        - 2.0 * cmath.log(one_minus_g_exp / one_minus_g)
    )
    d_term = (
        (kappa - rho * sigma * i * u - d)
        / (sigma**2)
        * ((1.0 - exp_dt) / one_minus_g_exp)
    )
    return cmath.exp(c_term + d_term * v0)


def _simpson_integrate_heston_call(
    spot: float,
    strike: float,
    time_years: float,
    risk_free_rate: float,
    dividend_yield: float,
    params: HestonParams,
    u_max: float = 100.0,
    n_intervals: int = 400,
) -> float:
    if n_intervals % 2 == 1:
        n_intervals += 1
    du = u_max / n_intervals
    disc_r = math.exp(-risk_free_rate * time_years)
    disc_q = math.exp(-dividend_yield * time_years)

    def integrand(u: float) -> float:
        if u == 0.0:
            return 0.0
        phi_shift = _heston_char_func(
            u - 1j, spot, strike, time_years, risk_free_rate, dividend_yield, params
        )
        phi = _heston_char_func(
            u, spot, strike, time_years, risk_free_rate, dividend_yield, params
        )
        term1 = (phi_shift / (1j * u)).real
        term2 = (strike * disc_r / (spot * disc_q)) * (phi / (1j * u)).real
        return (term1 - term2) / math.pi

    total = integrand(0.0) + integrand(u_max)
    for k in range(1, n_intervals):
        weight = 4.0 if k % 2 == 1 else 2.0
        total += weight * integrand(k * du)

    call_price = spot * disc_q * (0.5 + total * du / 3.0)
    return max(call_price, 0.0)


def heston_price_delta(
    spot: float,
    strike: float,
    time_years: float,
    risk_free_rate: float,
    params: HestonParams,
    option_type: str,
    dividend_yield: float = 0.0,
    spot_bump_rel: float = 1e-3,
) -> tuple[float, float]:
    """Return European Heston option value and central-difference spot delta."""
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be positive")
    opt = option_type.lower()
    if opt not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")

    disc_q = math.exp(-dividend_yield * max(time_years, 0.0))
    disc_r = math.exp(-risk_free_rate * max(time_years, 0.0))

    if time_years <= 0:
        if opt == "call":
            price = max(spot - strike, 0.0)
            delta = 1.0 if spot > strike else (0.5 if spot == strike else 0.0)
        else:
            price = max(strike - spot, 0.0)
            delta = -1.0 if spot < strike else (-0.5 if spot == strike else 0.0)
        return price, delta

    call_val = _simpson_integrate_heston_call(
        spot, strike, time_years, risk_free_rate, dividend_yield, params
    )
    h = max(spot * spot_bump_rel, 1e-4)
    p_up = _simpson_integrate_heston_call(
        spot + h, strike, time_years, risk_free_rate, dividend_yield, params
    )
    p_dn = _simpson_integrate_heston_call(
        max(spot - h, 1e-6), strike, time_years, risk_free_rate, dividend_yield, params
    )
    call_delta = (p_up - p_dn) / (2.0 * h)

    if opt == "call":
        return call_val, call_delta
    put_val = max(call_val - spot * disc_q + strike * disc_r, 0.0)
    return put_val, call_delta - disc_q
