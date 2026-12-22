r"""Black-76 and Black–Scholes prices and Greeks, vectorized.

Black-76 prices an option on a forward :math:`F` with discount factor :math:`D`:

.. math::

    V = D\,\theta\,[F\,\Phi(\theta d_1) - K\,\Phi(\theta d_2)], \qquad
    d_{1,2} = \frac{\ln(F/K)}{\sigma\sqrt{T}} \pm \frac{\sigma\sqrt{T}}{2},

with :math:`\theta = +1` for a call and :math:`-1` for a put (Black, 1976). Black–Scholes
with a continuous dividend yield :math:`q` is the same formula with
:math:`F = S e^{(r-q)T}` and :math:`D = e^{-rT}` (Black and Scholes, 1973; Merton, 1973).

Prices are computed through the normalized Black function of Jäckel (2015), so a deep
out-of-the-money price keeps full relative accuracy instead of rounding to zero or
going negative.

References:
    Black, F. (1976). The pricing of commodity contracts. *Journal of Financial
    Economics*, 3(1–2), 167–179. https://doi.org/10.1016/0304-405X(76)90024-6

    Black, F. and Scholes, M. (1973). The pricing of options and corporate liabilities.
    *Journal of Political Economy*, 81(3), 637–654. https://doi.org/10.1086/260062

    Merton, R. C. (1973). Theory of rational option pricing. *Bell Journal of Economics
    and Management Science*, 4(1), 141–183. https://doi.org/10.2307/3003143

    Haug, E. G. (2007). *The Complete Guide to Option Pricing Formulas* (2nd ed.).
    McGraw-Hill.

    Jäckel, P. (2015). Let's be rational. *Wilmott*, 2015(75), 40–53.
    https://doi.org/10.1002/wilm.10395
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import ndtr

from vollum._normalized import ONE_OVER_SQRT_TWO_PI, normalized_black
from vollum._typing import ArrayLike, FloatArray, OptionKind, as_float_array, option_sign

__all__ = [
    "Greeks",
    "black76_greeks",
    "black76_price",
    "black_scholes_greeks",
    "black_scholes_price",
]


@dataclass(frozen=True, slots=True)
class Greeks:
    r"""Sensitivities of an option's value, one array per Greek.

    Units are per unit of the underlying (delta), per unit of underlying squared
    (gamma), per unit of volatility (vega, vanna, volga; so a vega of ``0.38`` means
    ``0.0038`` per volatility point), per year (theta), per unit of rate (rho), per
    unit of underlying squared for ``speed`` (:math:`\partial\Gamma/\partial S`, or
    :math:`\partial\Gamma/\partial F` for Black-76), per unit of volatility for
    ``zomma`` (:math:`\partial\Gamma/\partial\sigma`) and ``ultima``
    (:math:`\partial\text{volga}/\partial\sigma`), and per year for ``color``
    (:math:`-\partial\Gamma/\partial T`, gamma lost per year, matching the sign
    convention of :attr:`theta`; note Haug (2007, chapter 2) defines color with the
    opposite sign :math:`+\partial\Gamma/\partial T`).

    References:
        Black (1976) and Haug (2007, chapter 2) for the closed-form Greeks.

    Attributes:
        delta: First derivative in the underlying (forward for Black-76, spot for
            Black–Scholes).
        gamma: Second derivative in the underlying.
        vega: First derivative in volatility.
        theta: Value lost per year as expiry approaches, :math:`-\partial V/\partial T`.
        rho: First derivative in the interest rate.
        vanna: Cross derivative in the underlying and volatility.
        volga: Second derivative in volatility, also called vomma.
        speed: Third derivative in the underlying, :math:`\partial\Gamma/\partial S`.
        zomma: Cross derivative of gamma in volatility, :math:`\partial\Gamma/\partial\sigma`.
        color: Gamma lost per year as expiry approaches, :math:`-\partial\Gamma/\partial T`.
        ultima: Third derivative in volatility, :math:`\partial\text{volga}/\partial\sigma`.
    """

    delta: FloatArray
    gamma: FloatArray
    vega: FloatArray
    theta: FloatArray
    rho: FloatArray
    vanna: FloatArray
    volga: FloatArray
    speed: FloatArray
    zomma: FloatArray
    color: FloatArray
    ultima: FloatArray

    def to_dict(self) -> dict[str, FloatArray]:
        """Return the Greeks as a plain dictionary of arrays."""
        return asdict(self)


def black76_price(
    forward: ArrayLike,
    strike: ArrayLike,
    expiry: ArrayLike,
    vol: ArrayLike,
    *,
    discount: ArrayLike = 1.0,
    kind: OptionKind = "call",
) -> FloatArray:
    r"""Black-76 price of European options on a forward or future.

    Args:
        forward: Forward prices.
        strike: Strikes.
        expiry: Year fractions to expiry. Zero gives the discounted intrinsic value.
        vol: Black volatilities, per year.
        discount: Discount factors to expiry, :math:`D = e^{-rT}`.
        kind: ``"call"`` or ``"put"``, or an array of them, or of ``+1`` and ``-1``.

    Returns:
        Discounted prices as a ``float64`` array of the broadcast shape. NaN where an
        input is outside its domain (non-positive forward, strike or discount factor,
        negative expiry or volatility).

    Examples:
        Haug (2007, section 1.1.4): an option on a future with :math:`F = K = 19`,
        :math:`T = 0.75`, :math:`r = 10\%` and :math:`\sigma = 28\%` is worth 1.7011.

        >>> import math
        >>> from vollum import black76_price
        >>> round(float(black76_price(19.0, 19.0, 0.75, 0.28, discount=math.exp(-0.075))), 4)
        1.7011
    """
    f, k, t, v, d, theta = np.broadcast_arrays(
        as_float_array(forward),
        as_float_array(strike),
        as_float_array(expiry),
        as_float_array(vol),
        as_float_array(discount),
        option_sign(kind),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        valid = (f > 0.0) & (k > 0.0) & (t >= 0.0) & (v >= 0.0) & (d > 0.0)
        # Intrinsic value straight from F - K, so an in-the-money price keeps the full
        # accuracy of its inputs; only the time value goes through b(x, s).
        intrinsic = np.maximum(theta * (f - k), 0.0)
        x = -np.abs(np.log(f / k))
        s = v * np.sqrt(t)
        time_value = np.sqrt(f * k) * normalized_black(x, s)
        price = d * (intrinsic + time_value)
    return np.where(valid, price, np.nan)


def black_scholes_price(
    spot: ArrayLike,
    strike: ArrayLike,
    expiry: ArrayLike,
    vol: ArrayLike,
    *,
    rate: ArrayLike = 0.0,
    dividend_yield: ArrayLike = 0.0,
    kind: OptionKind = "call",
) -> FloatArray:
    r"""Black–Scholes–Merton price of European options with a continuous dividend yield.

    Args:
        spot: Spot prices.
        strike: Strikes.
        expiry: Year fractions to expiry.
        vol: Volatilities, per year.
        rate: Continuously compounded risk-free rate, per year.
        dividend_yield: Continuously compounded dividend yield (or foreign rate, or
            convenience yield), per year.
        kind: ``"call"`` or ``"put"``, or an array of them, or of ``+1`` and ``-1``.

    Returns:
        Prices as a ``float64`` array of the broadcast shape.

    Examples:
        Hull (2022, Example 15.6): :math:`S = 42`, :math:`K = 40`, :math:`r = 10\%`,
        :math:`\sigma = 20\%`, six months. The call is worth 4.76 and the put 0.81.

        >>> from vollum import black_scholes_price
        >>> [
        ...     round(float(black_scholes_price(42, 40, 0.5, 0.2, rate=0.1, kind=k)), 2)
        ...     for k in ("call", "put")
        ... ]
        [4.76, 0.81]
    """
    s0, t, r, q = (as_float_array(a) for a in (spot, expiry, rate, dividend_yield))
    return black76_price(
        s0 * np.exp((r - q) * t), strike, t, vol, discount=np.exp(-r * t), kind=kind
    )


def black76_greeks(
    forward: ArrayLike,
    strike: ArrayLike,
    expiry: ArrayLike,
    vol: ArrayLike,
    *,
    discount: ArrayLike = 1.0,
    kind: OptionKind = "call",
) -> Greeks:
    r"""Black-76 Greeks, with the forward as the underlying.

    Delta and gamma are in the forward. Theta (:math:`-\partial V/\partial T`) and
    color (:math:`-\partial\Gamma/\partial T`) hold the forward and the continuously
    compounded rate :math:`r = -\ln(D)/T` fixed. Rho holds the forward fixed, so it is
    :math:`-TV`. Formulas follow Black (1976) and Haug (2007, chapter 2) with
    :math:`S = F` and :math:`q = r`.

    At zero expiry or zero volatility the Greeks take their limits; gamma, vega,
    vanna, volga, speed, zomma, color and ultima are NaN there for an option exactly at
    the money, where those limits do not exist.

    Returns:
        A :class:`Greeks` of arrays of the broadcast shape.
    """
    f, k, t, v, d, theta = np.broadcast_arrays(
        as_float_array(forward),
        as_float_array(strike),
        as_float_array(expiry),
        as_float_array(vol),
        as_float_array(discount),
        option_sign(kind),
    )
    price = black76_price(f, k, t, v, discount=d, kind=theta)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        rate = np.where(t > 0.0, -np.log(d) / t, 0.0)
        sqrt_t = np.sqrt(t)
        total_vol = v * sqrt_t
        d1, d2, pdf = _d1_d2_pdf(f, k, total_vol)
        n1 = ndtr(theta * d1)

        delta = theta * d * n1
        gamma = d * pdf / (f * total_vol)
        vega = d * f * pdf * sqrt_t
        vanna = -d * pdf * d2 / v
        volga = vega * d1 * d2 / v
        theta_ = -d * f * pdf * v / (2.0 * sqrt_t) + rate * price
        rho = -t * price
        speed = -gamma / f * (1.0 + d1 / total_vol)
        zomma = gamma * (d1 * d2 - 1.0) / v
        color = d * pdf / (2.0 * f * t * total_vol) * (2.0 * rate * t + 1.0 - d1 * d2)
        ultima = -(vega / (v * v)) * (d1 * d2 * (1.0 - d1 * d2) + d1 * d1 + d2 * d2)
    return _with_limits(
        Greeks(delta, gamma, vega, theta_, rho, vanna, volga, speed, zomma, color, ultima),
        price=price,
        moneyness_sign=np.sign(f - k),
        theta=theta,
        scale=d,
        degenerate=total_vol == 0.0,
        rate_theta=rate * price,
    )


def black_scholes_greeks(
    spot: ArrayLike,
    strike: ArrayLike,
    expiry: ArrayLike,
    vol: ArrayLike,
    *,
    rate: ArrayLike = 0.0,
    dividend_yield: ArrayLike = 0.0,
    kind: OptionKind = "call",
) -> Greeks:
    r"""Black–Scholes–Merton Greeks, with spot as the underlying.

    Theta (:math:`-\partial V/\partial T`) and color (:math:`-\partial\Gamma/\partial T`,
    opposite to the :math:`+\partial\Gamma/\partial T` sign in Haug, 2007) hold spot,
    rate and dividend yield fixed, per year. Rho is the derivative in the rate with
    spot fixed.

    Returns:
        A :class:`Greeks` of arrays of the broadcast shape.

    Examples:
        >>> from vollum import black_scholes_greeks
        >>> g = black_scholes_greeks(42, 40, 0.5, 0.2, rate=0.1)
        >>> round(float(g.delta), 4), round(float(g.gamma), 4)
        (0.7791, 0.05)
    """
    s0, k, t, v, r, q, theta = np.broadcast_arrays(
        as_float_array(spot),
        as_float_array(strike),
        as_float_array(expiry),
        as_float_array(vol),
        as_float_array(rate),
        as_float_array(dividend_yield),
        option_sign(kind),
    )
    growth = np.exp(-q * t)
    disc = np.exp(-r * t)
    forward = s0 * np.exp((r - q) * t)
    price = black76_price(forward, k, t, v, discount=disc, kind=theta)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        sqrt_t = np.sqrt(t)
        total_vol = v * sqrt_t
        d1, d2, pdf = _d1_d2_pdf(forward, k, total_vol)
        n1 = ndtr(theta * d1)
        n2 = ndtr(theta * d2)

        delta = theta * growth * n1
        gamma = growth * pdf / (s0 * total_vol)
        vega = s0 * growth * pdf * sqrt_t
        vanna = -growth * pdf * d2 / v
        volga = vega * d1 * d2 / v
        theta_ = (
            -s0 * growth * pdf * v / (2.0 * sqrt_t)
            - theta * r * k * disc * n2
            + theta * q * s0 * growth * n1
        )
        rho = theta * k * t * disc * n2
        speed = -gamma / s0 * (1.0 + d1 / total_vol)
        zomma = gamma * (d1 * d2 - 1.0) / v
        color = (
            growth
            * pdf
            / (2.0 * s0 * t * total_vol)
            * (2.0 * q * t + 1.0 + d1 * (2.0 * (r - q) * t - d2 * total_vol) / total_vol)
        )
        ultima = -(vega / (v * v)) * (d1 * d2 * (1.0 - d1 * d2) + d1 * d1 + d2 * d2)
    rate_theta = -theta * r * k * disc * n2 + theta * q * s0 * growth * n1
    return _with_limits(
        Greeks(delta, gamma, vega, theta_, rho, vanna, volga, speed, zomma, color, ultima),
        price=price,
        moneyness_sign=np.sign(forward - k),
        theta=theta,
        scale=growth,
        degenerate=total_vol == 0.0,
        rate_theta=rate_theta,
        rho_limit=theta * k * t * disc * (theta * np.sign(forward - k) > 0.0),
    )


def _d1_d2_pdf(
    forward: FloatArray, strike: FloatArray, total_vol: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    x = np.log(forward / strike)
    d1 = x / total_vol + 0.5 * total_vol
    d2 = d1 - total_vol
    pdf = ONE_OVER_SQRT_TWO_PI * np.exp(-0.5 * d1 * d1)
    return d1, d2, pdf


def _with_limits(
    g: Greeks,
    *,
    price: FloatArray,
    moneyness_sign: FloatArray,
    theta: FloatArray,
    scale: FloatArray,
    degenerate: FloatArray,
    rate_theta: FloatArray,
    rho_limit: FloatArray | None = None,
) -> Greeks:
    """Replace the 0/0 forms at zero total volatility by their limits."""
    if not np.any(degenerate):
        return g
    itm = theta * moneyness_sign > 0.0
    atm = moneyness_sign == 0.0
    zero_or_nan = np.where(atm, np.nan, 0.0)
    delta_limit = np.where(atm, theta * scale * 0.5, theta * scale * itm)
    fixes = {
        "delta": delta_limit,
        "gamma": zero_or_nan,
        "vega": zero_or_nan,
        "vanna": zero_or_nan,
        "volga": zero_or_nan,
        "speed": zero_or_nan,
        "zomma": zero_or_nan,
        "color": zero_or_nan,
        "ultima": zero_or_nan,
        "theta": np.where(atm, np.nan, rate_theta),
        "rho": rho_limit if rho_limit is not None else g.rho,
    }
    nan_in = np.isnan(price)
    values = {
        name: np.where(nan_in, np.nan, np.where(degenerate, fixes[name], getattr(g, name)))
        for name in fixes
    }
    return Greeks(**values)
