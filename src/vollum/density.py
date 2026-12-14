r"""The risk-neutral density of the underlying at expiry, read off a smile.

Breeden and Litzenberger (1978) showed that the second derivative of the call price in
the strike is the discounted risk-neutral density of the underlying at expiry,
:math:`\partial^2 C / \partial K^2 = D\,q(K)`. Differentiating prices numerically
amplifies every wiggle in them, so Vollum differentiates the smile instead. With total
variance :math:`w(k)` at log-moneyness :math:`k = \ln(K/F)`, the density per unit of
strike is

.. math::

    q(K) = \frac{g(k)}{K\sqrt{2\pi w(k)}}\,\exp\!\left(-\frac{d_-(k)^2}{2}\right),
    \qquad d_-(k) = -\frac{k}{\sqrt{w(k)}} - \frac{\sqrt{w(k)}}{2},

where :math:`g` is Durrleman's function (Gatheral and Jacquier, 2014, lemma 2.2). It is
exact for any smile with two derivatives, it is negative exactly where the smile has
butterfly arbitrage, and with a flat smile it is the lognormal density of Black's
model.

The distribution function comes the same way from the first derivative of the call
price, a digital option:

.. math::

    \mathbb{P}(S_T \le K) = 1 + \frac{1}{D}\frac{\partial C}{\partial K}
    = \Phi(-d_-) + \varphi(d_-)\,\frac{w'(k)}{2\sqrt{w(k)}}.

The second term is the smile's correction to Black's model: with a downward skew,
:math:`w' < 0`, so a fall below a low strike is more likely than a flat smile says.

References:
    Breeden, D. T. and Litzenberger, R. H. (1978). Prices of state-contingent claims
    implicit in option prices. *The Journal of Business*, 51(4), 621–651.
    https://doi.org/10.1086/296025

    Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces.
    *Quantitative Finance*, 14(1), 59–71. https://doi.org/10.1080/14697688.2013.819986
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.special import ndtr

from vollum._dates import iso
from vollum._typing import ArrayLike, FloatArray, as_float_array, read_only
from vollum.arbitrage import durrleman_g

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["Density"]

_SQRT_TWO_PI = math.sqrt(2.0 * math.pi)
_DEFAULT_POINTS = 401
_TAIL = 1e-4
"""The default strike grid leaves out this much probability in each tail."""
_COARSE_WIDTH = 40.0
_COARSE_POINTS = 1_601
_MIN_VARIANCE = 1e-8


@dataclass(frozen=True, slots=True, repr=False)
class Density:
    r"""The risk-neutral distribution of the underlying at one expiry.

    Made by :meth:`vollum.SVISmile.density` and :meth:`vollum.SSVISurface.density`.
    The arrays are read-only and have one entry per strike.

    Attributes:
        expiry: The expiry.
        time: Year fraction to it, ACT/365 Fixed.
        forward: The forward, which is the distribution's mean.
        discount: The discount factor to the expiry.
        strike: The strikes, increasing.
        pdf: Density per unit of strike, :math:`q(K)`. Negative where the smile has
            butterfly arbitrage.
        cdf: :math:`\mathbb{P}(S_T \le K)`.
    """

    expiry: np.datetime64
    time: float
    forward: float
    discount: float
    strike: FloatArray
    pdf: FloatArray
    cdf: FloatArray

    def __post_init__(self) -> None:
        for name in ("strike", "pdf", "cdf"):
            object.__setattr__(self, name, read_only(as_float_array(getattr(self, name))))
        if not self.strike.shape == self.pdf.shape == self.cdf.shape or self.strike.ndim != 1:
            raise ValueError("strike, pdf and cdf must be one-dimensional and the same length.")

    @property
    def log_moneyness(self) -> FloatArray:
        r"""Log-moneyness :math:`\ln(K/F)` of each strike."""
        return np.asarray(np.log(self.strike / self.forward), dtype=np.float64)

    @property
    def ok(self) -> bool:
        """The density is nowhere negative on these strikes."""
        return bool(np.all(self.pdf >= 0.0))

    def quantile(self, probability: ArrayLike) -> FloatArray:
        """The strikes below which the underlying ends with the given probabilities.

        Between the strikes held, the distribution function is inverted by cubic
        Hermite interpolation, using the density as its exact slope, so the answer is
        accurate to far better than the grid spacing. NaN for a probability outside the
        range the grid covers.

        Raises:
            ValueError: if the distribution function is not increasing on the grid,
                which happens only where the density is negative.
        """
        p = as_float_array(probability)
        if not (np.all(np.diff(self.cdf) > 0.0) and np.all(self.pdf > 0.0)):
            raise ValueError(
                "The distribution function is not increasing everywhere, because the "
                "density is negative or zero somewhere; quantiles are not defined."
            )
        inverse = CubicHermiteSpline(self.cdf, self.strike, 1.0 / self.pdf, extrapolate=False)
        return np.asarray(inverse(p), dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """The density as plain Python types, ready for JSON."""
        return {
            "expiry": iso(self.expiry),
            "time": self.time,
            "forward": self.forward,
            "discount": self.discount,
            "strike": self.strike.tolist(),
            "pdf": self.pdf.tolist(),
            "cdf": self.cdf.tolist(),
        }

    def __repr__(self) -> str:
        return (
            f"Density({iso(self.expiry)}, forward {self.forward:,.4g}, "
            f"{self.strike.size} strikes from {self.strike[0]:,.6g} to {self.strike[-1]:,.6g})"
        )


def density_from_smile(
    strike: FloatArray,
    forward: float,
    w: FloatArray,
    dw: FloatArray,
    d2w: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    r"""Density per unit strike and distribution function, from :math:`w, w', w''`.

    Inputs are at the log-moneyness :math:`\ln(K/F)` of each strike. Returns
    ``(pdf, cdf)``; both are NaN where :math:`w \le 0`.
    """
    k = np.log(strike / forward)
    g = durrleman_g(k, w, dw, d2w)
    with np.errstate(divide="ignore", invalid="ignore"):
        root = np.sqrt(np.where(w > 0.0, w, np.nan))
        d_minus = -k / root - 0.5 * root
        gauss = np.exp(-0.5 * d_minus * d_minus)
        pdf = g * gauss / (strike * _SQRT_TWO_PI * root)
        cdf = ndtr(-d_minus) + gauss / _SQRT_TWO_PI * dw / (2.0 * root)
    return np.asarray(pdf, dtype=np.float64), np.asarray(cdf, dtype=np.float64)


def default_strikes(
    forward: float,
    derivatives: Callable[[FloatArray], tuple[FloatArray, FloatArray, FloatArray]],
) -> FloatArray:
    r"""Strikes from the 0.01% quantile of the distribution to the 99.99% quantile.

    The grid is uniform in log-moneyness, with 401 points. The quantiles are found on a
    coarse grid reaching forty at-the-money standard deviations either side of the
    forward, which is far enough for any wing slope up to two; if the distribution
    puts more than 0.01% beyond that, the grid stops there.

    Args:
        forward: The forward.
        derivatives: The smile's :math:`(w, w', w'')` as a function of log-moneyness.
    """
    atm = float(derivatives(np.zeros(1))[0][0])
    sd = math.sqrt(max(atm, _MIN_VARIANCE)) if math.isfinite(atm) else 1.0
    k = sd * np.linspace(-_COARSE_WIDTH, _COARSE_WIDTH, _COARSE_POINTS)
    strike = forward * np.exp(k)
    _, cdf = density_from_smile(strike, forward, *derivatives(k))
    below = np.flatnonzero(np.nan_to_num(cdf, nan=0.0) <= _TAIL)
    above = np.flatnonzero(np.nan_to_num(cdf, nan=1.0) >= 1.0 - _TAIL)
    lo = k[below[-1]] if below.size and below[-1] < k.size - 1 else k[0]
    hi = k[above[0]] if above.size and above[0] > 0 else k[-1]
    if not hi > lo:
        lo, hi = k[0], k[-1]
    return np.asarray(forward * np.exp(np.linspace(lo, hi, _DEFAULT_POINTS)), dtype=np.float64)
