r"""Raw SVI smiles: the parameterization, a robust fit, and its arbitrage check.

Gatheral's stochastic volatility inspired (SVI) parameterization writes total implied
variance :math:`w = \sigma_{\text{BS}}^2 T` at log-moneyness :math:`k = \ln(K/F)` as

.. math::

    w(k) = a + b\left(\rho\,(k - m) + \sqrt{(k - m)^2 + \sigma^2}\right),

a hyperbola with vertex near :math:`k = m`, curvature set by :math:`\sigma`, and wings
that grow linearly with slopes :math:`b(1 - \rho)` on the left and :math:`b(1 + \rho)`
on the right (Gatheral, 2004). Five numbers describe a whole expiry, the wings agree
with Lee's moment formula, and the smile is smooth enough to differentiate for
densities and local volatility.

**The fit.** :func:`fit_svi` uses the quasi-explicit method of Zeliade Systems (2009):
for fixed :math:`m` and :math:`\sigma`, total variance is linear in the other three
parameters, so the best :math:`a` and wing slopes follow from a small least-squares
problem, solved exactly with the wing slopes kept between 0 and 2. Only :math:`m` and
:math:`\sigma` are searched, first on a grid, then by Nelder–Mead from the three best
grid points, and the result is polished by a bounded trust-region least-squares step on
all five parameters. The search cannot wander into a smile with negative variance or a
wing steeper than Lee's bound, and it does not depend on a starting guess.

**What is fitted.** Errors are measured in implied volatility: each quote's residual in
total variance is weighted by :math:`1/w`, which to first order turns a total-variance
error into a volatility error (:math:`\delta\sigma \approx \delta w / (2\sigma T)`). All
quotes count equally unless you pass ``weights``.

**Arbitrage.** A good fit is not the same as an arbitrage-free one: SVI can fit a smile
closely and still imply a negative density somewhere. :meth:`RawSVI.check_arbitrage`
says whether it does; see :mod:`vollum.arbitrage`.

References:
    Gatheral, J. (2004). A parsimonious arbitrage-free implied volatility
    parameterization with application to the valuation of volatility derivatives.
    Presentation at Global Derivatives & Risk Management, Madrid.

    Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces.
    *Quantitative Finance*, 14(1), 59–71. https://doi.org/10.1080/14697688.2013.819986

    Zeliade Systems (2009). Quasi-explicit calibration of Gatheral's SVI model.
    Zeliade white paper ZWP-0005.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from scipy.optimize import least_squares, minimize

from vollum._dates import DateLike, as_datetime, as_datetime_array, iso
from vollum._normalized import normalized_black
from vollum._typing import ArrayLike, FloatArray, as_float_array
from vollum.arbitrage import (
    MAX_WING_SLOPE,
    ButterflyReport,
    check_calendar,
    durrleman_g,
    scan_butterfly,
)
from vollum.black import black76_greeks
from vollum.density import Density, default_strikes, density_from_smile
from vollum.iv import normalized_implied_vol

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vollum.iv import ImpliedVols

__all__ = [
    "JumpWingsSVI",
    "NaturalSVI",
    "RawSVI",
    "SVISmile",
    "SVISurface",
    "fit_svi",
    "quote_weights",
]

type WeightPreset = Literal["equal", "vega", "spread"]
"""Built-in weighting scheme for :func:`fit_svi` and :func:`~vollum.fit_ssvi`."""

MIN_SPREAD_WIDTH = 1e-4
"""Floor on the bid-ask volatility spread (0.01 vol point) for ``weights="spread"``."""

_SLOPE_LIMIT = MAX_WING_SLOPE * (1.0 - 1e-6)
"""Steepest wing a fit may return: just inside Lee's bound, so it passes the check."""

_MIN_QUOTES = 5
_GRID_SIZE = 21
_STARTS = 3
_MIN_VARIANCE_FRACTION = 1e-6
"""A fit whose smallest variance would be negative is lifted to this fraction of the
smallest observed variance."""

_SCAN_HALF_WIDTH = 1e4
"""The arbitrage scan covers log-moneyness within this distance of the vertex."""

_SCAN_POINTS = 8_001


@dataclass(frozen=True, slots=True)
class RawSVI:
    r"""A raw SVI smile in total variance.

    Attributes:
        a: Vertical level. The smallest total variance is
            :math:`a + b\sigma\sqrt{1 - \rho^2}`.
        b: Overall slope of the wings. Not negative.
        rho: Skew, strictly between -1 and 1.
        m: Horizontal position of the vertex, in log-moneyness.
        sigma: Curvature at the vertex. Positive.

    Examples:
        >>> from vollum import RawSVI
        >>> svi = RawSVI(a=0.01, b=0.1, rho=-0.5, m=0.05, sigma=0.2)
        >>> round(float(svi.total_variance(0.0)), 10)
        0.0331155281
        >>> svi.check_arbitrage().ok
        True
    """

    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def __post_init__(self) -> None:
        for name in ("a", "b", "rho", "m", "sigma"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"SVI parameter {name} must be finite, not {value}.")
            object.__setattr__(self, name, value)
        if self.b < 0.0:
            raise ValueError(f"SVI parameter b must not be negative; got {self.b}.")
        if not -1.0 < self.rho < 1.0:
            raise ValueError(
                f"SVI parameter rho must be strictly between -1 and 1; got {self.rho}."
            )
        if self.sigma <= 0.0:
            raise ValueError(f"SVI parameter sigma must be positive; got {self.sigma}.")

    # ------------------------------------------------------------------ evaluation

    def total_variance(self, log_moneyness: ArrayLike) -> FloatArray:
        r"""Total implied variance :math:`w(k)`."""
        x = as_float_array(log_moneyness) - self.m
        return self.a + self.b * (self.rho * x + np.hypot(x, self.sigma))

    def vol(self, log_moneyness: ArrayLike, time: ArrayLike) -> FloatArray:
        r"""Implied volatility :math:`\sqrt{w(k)/T}`. NaN where :math:`w < 0`."""
        w = self.total_variance(log_moneyness)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.asarray(np.sqrt(w / as_float_array(time)), dtype=np.float64)

    def derivatives(self, log_moneyness: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
        r"""Total variance and its first two derivatives in :math:`k`, :math:`(w, w', w'')`."""
        x = as_float_array(log_moneyness) - self.m
        root = np.hypot(x, self.sigma)
        w = self.a + self.b * (self.rho * x + root)
        dw = self.b * (self.rho + x / root)
        d2w = self.b * self.sigma**2 / root**3
        return w, dw, d2w

    def durrleman_g(self, log_moneyness: ArrayLike) -> FloatArray:
        """Durrleman's :math:`g(k)`; negative where the smile has butterfly arbitrage.

        See :func:`vollum.durrleman_g`.
        """
        k = as_float_array(log_moneyness)
        return durrleman_g(k, *self.derivatives(k))

    @property
    def wing_slopes(self) -> tuple[float, float]:
        r"""Slopes of total variance in the far wings, :math:`(b(1-\rho), b(1+\rho))`."""
        return self.b * (1.0 - self.rho), self.b * (1.0 + self.rho)

    @property
    def min_total_variance(self) -> float:
        r"""The smallest total variance, :math:`a + b\sigma\sqrt{1-\rho^2}`."""
        return self.a + self.b * self.sigma * math.sqrt(1.0 - self.rho * self.rho)

    # ------------------------------------------------------------------ arbitrage

    def check_arbitrage(
        self, *, forward: float | None = None, tolerance: float = 1e-10
    ) -> ButterflyReport:
        r"""Check the smile for butterfly arbitrage.

        Evaluates Durrleman's :math:`g` on a grid uniform in
        :math:`u = \operatorname{arsinh}((k - m)/\sigma)`, which is dense near the
        vertex, where violations happen, and reaches :math:`10^4` from it in
        log-moneyness. Each local minimum and each sign change is then refined with
        Brent's method, and the wing slopes and smallest variance are checked exactly.

        Args:
            forward: The forward, to report the bad region as strikes too.
            tolerance: How far below zero :math:`g` may go and still count as zero.

        Returns:
            A :class:`~vollum.arbitrage.ButterflyReport`.

        Examples:
            Gatheral and Jacquier's (2014, example 3.1) smile, due to Axel Vogt, has
            butterfly arbitrage although its variance and wings are fine:

            >>> from vollum import RawSVI
            >>> vogt = RawSVI(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
            >>> report = vogt.check_arbitrage()
            >>> report.ok, report.variance_ok, report.wings_ok
            (False, True, True)
        """
        if not tolerance >= 0.0:
            raise ValueError(f"tolerance must not be negative; got {tolerance}.")
        b, rho, m, s = self.b, self.rho, self.m, self.sigma
        u_max = math.asinh(_SCAN_HALF_WIDTH / s)
        u_vertex = math.atanh(-rho)  # where w is smallest
        grid = np.concatenate(
            [
                np.linspace(-u_max, u_max, _SCAN_POINTS),
                np.linspace(u_vertex - 0.25, u_vertex + 0.25, 1_001),
                np.linspace(-0.25, 0.25, 1_001),
            ]
        )

        def g_of_u(u: FloatArray) -> FloatArray:
            x = s * np.sinh(u)
            cosh = np.cosh(u)
            w = self.a + b * s * (rho * np.sinh(u) + cosh)
            dw = b * (rho + np.tanh(u))
            d2w = b / (s * cosh**3)
            return durrleman_g(m + x, w, dw, d2w)

        def k_of_u(u: FloatArray) -> FloatArray:
            return m + s * np.sinh(u)

        return scan_butterfly(
            g_of_u,
            k_of_u,
            grid,
            wing_slopes=self.wing_slopes,
            min_total_variance=self.min_total_variance,
            forward=forward,
            tolerance=tolerance,
        )

    # ------------------------------------------------------------------ fitting and IO

    @classmethod
    def fit(
        cls,
        log_moneyness: ArrayLike,
        total_variance: ArrayLike,
        *,
        weights: ArrayLike | None = None,
    ) -> RawSVI:
        r"""Fit raw SVI to one smile, given as arrays.

        Args:
            log_moneyness: :math:`k = \ln(K/F)` of each quote.
            total_variance: Total implied variance :math:`\sigma^2 T` of each quote.
            weights: Relative importance of each quote's implied volatility error.
                ``None`` (the default) weights all quotes equally. Quotes with zero
                weight, or a non-finite or non-positive variance, are left out.

        Returns:
            The fitted smile. See the module notes for the method.

        Raises:
            ValueError: if fewer than five quotes at distinct strikes are usable.

        Examples:
            >>> import numpy as np
            >>> from vollum import RawSVI
            >>> true = RawSVI(a=0.02, b=0.15, rho=-0.6, m=0.03, sigma=0.12)
            >>> k = np.linspace(-0.6, 0.4, 15)
            >>> fitted = RawSVI.fit(k, true.total_variance(k))
            >>> round(fitted.rho, 8), round(fitted.sigma, 8)
            (-0.6, 0.12)
        """
        k = as_float_array(log_moneyness)
        w = as_float_array(total_variance)
        if k.ndim != 1 or k.shape != w.shape:
            raise ValueError(
                "log_moneyness and total_variance must be one-dimensional and the same "
                f"length; got shapes {k.shape} and {w.shape}."
            )
        user = np.ones(k.shape) if weights is None else as_float_array(weights)
        if user.shape != k.shape:
            raise ValueError(f"weights must have shape {k.shape}; got {user.shape}.")
        with np.errstate(invalid="ignore"):
            use = np.isfinite(k) & np.isfinite(w) & (w > 0.0) & np.isfinite(user) & (user > 0.0)
            if np.any(user < 0.0):
                raise ValueError("weights must not be negative.")
        distinct = np.unique(k[use]).size
        if distinct < _MIN_QUOTES:
            raise ValueError(
                f"Raw SVI has five parameters, so it needs at least {_MIN_QUOTES} quotes at "
                f"distinct strikes; {distinct} are usable."
            )
        return _fit(k[use], w[use], user[use] / w[use])

    def to_dict(self) -> dict[str, float]:
        """The parameters as a dictionary, ready for JSON."""
        return {"a": self.a, "b": self.b, "rho": self.rho, "m": self.m, "sigma": self.sigma}

    @classmethod
    def from_dict(cls, params: dict[str, float]) -> RawSVI:
        """Rebuild a smile from :meth:`to_dict` output."""
        return cls(**{name: params[name] for name in ("a", "b", "rho", "m", "sigma")})


@dataclass(frozen=True, slots=True)
class JumpWingsSVI:
    r"""Gatheral and Jacquier's jump-wings SVI smile parameterization.

    Describes a smile at expiry :math:`t` in trader-readable terms derived from total
    implied variance :math:`w(k)` via equation (3.5) and Lemma 3.2 of Gatheral and
    Jacquier (2014).

    Attributes:
        v: At-the-money implied variance per year, :math:`w(0) / t` (year\ :sup:`-1`).
        psi: At-the-money skew scaled by volatility, :math:`w'(0) / (2\sqrt{w(0)})`.
        p: Left (put) wing slope scaled by :math:`\sqrt{w(0)}`.
        c: Right (call) wing slope scaled by :math:`\sqrt{w(0)}`.
        v_min: Minimum implied variance per year along the smile (year\ :sup:`-1`).
        time: Time to expiry :math:`t` in years.
    """

    v: float
    psi: float
    p: float
    c: float
    v_min: float
    time: float

    def __post_init__(self) -> None:
        for name in ("v", "psi", "p", "c", "v_min", "time"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"Jump-wings SVI parameter {name} must be finite, not {value}.")
            object.__setattr__(self, name, value)
        if self.time <= 0.0:
            raise ValueError(f"Jump-wings SVI time must be positive; got {self.time}.")
        if self.v <= 0.0:
            raise ValueError(f"Jump-wings SVI v must be positive; got {self.v}.")
        if self.p < 0.0 or self.c < 0.0:
            raise ValueError(
                f"Jump-wings SVI wing slopes p and c must not be negative; got {self.p}, {self.c}."
            )

    @classmethod
    def from_raw(cls, raw: RawSVI, time: float) -> JumpWingsSVI:
        """Convert :class:`RawSVI` to jump-wings parameters using equation (3.5)."""
        t = float(time)
        if not math.isfinite(t) or t <= 0.0:
            raise ValueError(f"time must be positive and finite; got {t}.")
        w0 = float(raw.total_variance(0.0))
        if not w0 > 0.0:
            raise ValueError(f"At-the-money total variance must be positive; got {w0}.")
        root_w0 = math.sqrt(w0)
        dw0 = float(raw.derivatives(0.0)[1])
        left_slope, right_slope = raw.wing_slopes
        return cls(
            v=w0 / t,
            psi=dw0 / (2.0 * root_w0),
            p=left_slope / root_w0,
            c=right_slope / root_w0,
            v_min=raw.min_total_variance / t,
            time=t,
        )

    def to_raw(self) -> RawSVI:
        """Convert to :class:`RawSVI` using Gatheral and Jacquier's Lemma 3.2."""
        if self.p <= 0.0 or self.c <= 0.0:
            raise ValueError(
                "Cannot invert jump-wings SVI to raw SVI unless both p and c are positive "
                f"(|rho| < 1 requires both wings positive); got p={self.p}, c={self.c}."
            )
        w0 = self.v * self.time
        w_min = self.v_min * self.time
        if w_min > w0:
            raise ValueError(
                f"Minimum variance v_min ({self.v_min}) cannot exceed ATM variance v ({self.v})."
            )
        root_w0 = math.sqrt(w0)
        p_plus_c = self.p + self.c
        b = 0.5 * root_w0 * p_plus_c
        rho = (self.c - self.p) / p_plus_c
        delta = 4.0 * self.psi / p_plus_c
        beta = rho - delta
        if not -1.0 < beta < 1.0:
            raise ValueError(
                f"ATM skew psi={self.psi} implies |beta| >= 1 ({beta}), which has no raw SVI."
            )
        if delta == 0.0:
            raise ValueError(
                "Jump-wings SVI curvature is underdetermined when ATM skew psi is zero "
                "(the smile minimum lies at log-moneyness 0)."
            )
        denom = (delta * delta) / (
            1.0 - rho * beta + math.sqrt((1.0 - rho * rho) * (1.0 - beta * beta))
        )
        diff = w0 - w_min
        if diff <= 0.0:
            raise ValueError(
                "Jump-wings SVI requires v > v_min when psi != 0; "
                f"got v={self.v}, v_min={self.v_min}."
            )
        radius = diff / (b * denom)
        m = beta * radius
        sigma = radius * math.sqrt(1.0 - beta * beta)
        a = w_min - b * sigma * math.sqrt(1.0 - rho * rho)
        return RawSVI(a=a, b=b, rho=rho, m=m, sigma=sigma)


@dataclass(frozen=True, slots=True)
class NaturalSVI:
    r"""Gatheral and Jacquier's natural SVI smile parameterization.

    Writes total implied variance at log-moneyness :math:`k = \ln(K/F)` as

    .. math::

        w(k) = \Delta + \frac{\omega}{2}\left(
            1 + \zeta\rho(k - \mu) + \sqrt{(\zeta(k - \mu) + \rho)^2 + 1 - \rho^2}
        \right),

    following Lemma 3.1 of Gatheral and Jacquier (2014). SSVI is the special case
    :math:`\Delta = \mu = 0`, :math:`\omega = \theta` and :math:`\zeta = \varphi(\theta)`.

    Attributes:
        delta: Total-variance level shift :math:`\Delta` (not an option delta).
        mu: Horizontal location parameter :math:`\mu` in log-moneyness.
        rho: Skew parameter :math:`\rho`, strictly between -1 and 1.
        omega: Total-variance scale :math:`\omega` (not negative).
        zeta: Wing/curvature scale :math:`\zeta` (positive).
    """

    delta: float
    mu: float
    rho: float
    omega: float
    zeta: float

    def __post_init__(self) -> None:
        for name in ("delta", "mu", "rho", "omega", "zeta"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"Natural SVI parameter {name} must be finite, not {value}.")
            object.__setattr__(self, name, value)
        if self.omega < 0.0:
            raise ValueError(f"Natural SVI parameter omega must not be negative; got {self.omega}.")
        if self.zeta <= 0.0:
            raise ValueError(f"Natural SVI parameter zeta must be positive; got {self.zeta}.")
        if not -1.0 < self.rho < 1.0:
            raise ValueError(
                f"Natural SVI parameter rho must be strictly between -1 and 1; got {self.rho}."
            )

    def total_variance(self, log_moneyness: ArrayLike) -> FloatArray:
        r"""Total implied variance :math:`w(k)`."""
        shifted = self.zeta * (as_float_array(log_moneyness) - self.mu)
        root = np.hypot(shifted + self.rho, math.sqrt(1.0 - self.rho * self.rho))
        return np.asarray(
            self.delta + 0.5 * self.omega * (1.0 + self.rho * shifted + root),
            dtype=np.float64,
        )

    def to_raw(self) -> RawSVI:
        """Convert to :class:`RawSVI` using Gatheral and Jacquier's Lemma 3.1."""
        complement = math.sqrt(1.0 - self.rho * self.rho)
        return RawSVI(
            a=self.delta + 0.5 * self.omega * (1.0 - self.rho * self.rho),
            b=0.5 * self.omega * self.zeta,
            rho=self.rho,
            m=self.mu - self.rho / self.zeta,
            sigma=complement / self.zeta,
        )

    @classmethod
    def from_raw(cls, raw: RawSVI) -> NaturalSVI:
        """Convert a :class:`RawSVI` smile to natural parameters via Lemma 3.1."""
        complement = math.sqrt(1.0 - raw.rho * raw.rho)
        zeta = complement / raw.sigma
        omega = 2.0 * raw.b / zeta
        mu = raw.m + raw.rho / zeta
        delta = raw.a - 0.5 * omega * (1.0 - raw.rho * raw.rho)
        return cls(delta=delta, mu=mu, rho=raw.rho, omega=omega, zeta=zeta)

    def to_dict(self) -> dict[str, float]:
        """The parameters as a dictionary, ready for JSON."""
        return {
            "delta": self.delta,
            "mu": self.mu,
            "rho": self.rho,
            "omega": self.omega,
            "zeta": self.zeta,
        }

    @classmethod
    def from_dict(cls, params: dict[str, float]) -> NaturalSVI:
        """Rebuild a smile from :meth:`to_dict` output."""
        return cls(**{name: params[name] for name in ("delta", "mu", "rho", "omega", "zeta")})


@dataclass(frozen=True, slots=True, repr=False)
class SVISmile:
    """A raw SVI fit to one expiry of a chain.

    Attributes:
        expiry: The expiry.
        time: Year fraction to it, ACT/365 Fixed.
        forward: The forward the smile is centred on.
        discount: The discount factor to the expiry.
        params: The fitted :class:`RawSVI`, in log-moneyness ``ln(K / forward)``.
        n_quotes: Quotes the fit used.
        rmse: Root-mean-square error of the fitted implied volatility against the
            quotes' mid vols, in volatility units (0.01 is one vol point).
        max_error: Largest absolute error, in the same units.
    """

    expiry: np.datetime64
    time: float
    forward: float
    discount: float
    params: RawSVI
    n_quotes: int
    rmse: float
    max_error: float

    def log_moneyness(self, strike: ArrayLike) -> FloatArray:
        r"""Log-moneyness :math:`\ln(K/F)` of the given strikes."""
        return np.asarray(np.log(as_float_array(strike) / self.forward), dtype=np.float64)

    def total_variance(self, strike: ArrayLike) -> FloatArray:
        """Fitted total implied variance at the given strikes."""
        return self.params.total_variance(self.log_moneyness(strike))

    def vol(self, strike: ArrayLike) -> FloatArray:
        """Fitted implied volatility at the given strikes."""
        return self.params.vol(self.log_moneyness(strike), self.time)

    def check_arbitrage(self, *, tolerance: float = 1e-10) -> ButterflyReport:
        """Check the fitted smile for butterfly arbitrage.

        Works as :meth:`RawSVI.check_arbitrage` does, and the report also gives any bad
        region as strikes.
        """
        return self.params.check_arbitrage(forward=self.forward, tolerance=tolerance)

    def density(self, strikes: ArrayLike | None = None) -> Density:
        """The risk-neutral density of the underlying at this expiry.

        Computed exactly from the smile's derivatives; see :mod:`vollum.density`. It is
        negative wherever the smile has butterfly arbitrage.

        Args:
            strikes: Where to evaluate it. By default, 401 strikes evenly spaced in
                log-moneyness from the 0.01% quantile to the 99.99% quantile.

        Returns:
            A :class:`~vollum.Density`.
        """
        if strikes is None:
            strike = default_strikes(self.forward, self.params.derivatives)
        else:
            strike = as_float_array(strikes)
        pdf, cdf = density_from_smile(
            strike, self.forward, *self.params.derivatives(self.log_moneyness(strike))
        )
        return Density(
            expiry=self.expiry,
            time=self.time,
            forward=self.forward,
            discount=self.discount,
            strike=strike,
            pdf=pdf,
            cdf=cdf,
        )

    def to_dict(self) -> dict[str, Any]:
        """The fit as plain Python types, ready for JSON."""
        return {
            "expiry": iso(self.expiry),
            "time": self.time,
            "forward": self.forward,
            "discount": self.discount,
            "params": self.params.to_dict(),
            "n_quotes": self.n_quotes,
            "rmse": self.rmse,
            "max_error": self.max_error,
        }

    def __repr__(self) -> str:
        p = self.params
        return (
            f"SVISmile({iso(self.expiry)}, a={p.a:.6g}, b={p.b:.6g}, rho={p.rho:.6g}, "
            f"m={p.m:.6g}, sigma={p.sigma:.6g}; {self.n_quotes} quotes, "
            f"rmse {self.rmse:.3g})"
        )


def _gatheral_jacquier_alpha(
    theta1: ArrayLike, theta2: ArrayLike, theta_t: ArrayLike
) -> FloatArray:
    """Equation (5.2) mixing weight from Gatheral and Jacquier (2014), section 5.3."""
    th1 = as_float_array(theta1)
    th2 = as_float_array(theta2)
    th_t = as_float_array(theta_t)
    denom = np.sqrt(th2) - np.sqrt(th1)
    num = np.sqrt(th2) - np.sqrt(th_t)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.where(denom > 0.0, num / denom, 0.5), dtype=np.float64)


@dataclass(frozen=True, slots=True, repr=False)
class SVISurface:
    r"""An arbitrage-free SVI surface interpolated in time across fitted slices.

    Between fitted expiries, total implied variance follows Lemma 5.1 of Gatheral and
    Jacquier (2014, section 5.3): undiscounted call prices at the same log-moneyness
    are blended with weight

    .. math::

        \alpha_t = \frac{\sqrt{\theta_2} - \sqrt{\theta_t}}{\sqrt{\theta_2} - \sqrt{\theta_1}},
        \qquad \theta_t = \theta_1 + \frac{t - t_1}{t_2 - t_1}(\theta_2 - \theta_1),

    and inverted back to total variance through :func:`~vollum.normalized_implied_vol`.
    Forwards and discount factors interpolate linearly in :math:`\ln F` and :math:`\ln D`.

    Attributes:
        smiles: Fitted :class:`SVISmile` slices, ordered earliest first.
    """

    smiles: tuple[SVISmile, ...]

    def __post_init__(self) -> None:
        if not self.smiles:
            raise ValueError("At least one SVISmile is required to build an SVISurface.")
        ordered = tuple(
            sorted(
                self.smiles, key=lambda s: int(s.expiry.astype("datetime64[s]").astype(np.int64))
            )
        )
        for i, smile in enumerate(ordered):
            if not math.isfinite(smile.time) or smile.time <= 0.0:
                raise ValueError(f"Smile at {iso(smile.expiry)} must have positive time to expiry.")
            if not math.isfinite(smile.forward) or smile.forward <= 0.0:
                raise ValueError(f"Smile at {iso(smile.expiry)} must have positive forward.")
            if not math.isfinite(smile.discount) or smile.discount <= 0.0:
                raise ValueError(f"Smile at {iso(smile.expiry)} must have positive discount.")
            if i > 0:
                prev = ordered[i - 1]
                if smile.expiry == prev.expiry or smile.time <= prev.time:
                    raise ValueError(
                        "Expiries must be strictly increasing; duplicate or out-of-order near "
                        f"{iso(smile.expiry)}."
                    )
        object.__setattr__(self, "smiles", ordered)

    @classmethod
    def from_smiles(cls, smiles: Sequence[SVISmile], *, check: bool = True) -> SVISurface:
        """Build an :class:`SVISurface` from per-expiry SVI fits, sorted earliest first.

        Args:
            smiles: Per-expiry fits from :func:`fit_svi` (in any order).
            check: When ``True`` (the default), run each slice's butterfly check and
                :func:`vollum.check_calendar`, raising :class:`ValueError` naming the
                failing expiry or pair if any arbitrage is found.

        Returns:
            A validated :class:`SVISurface`.
        """
        surface = cls(tuple(smiles))
        if check:
            for smile in surface.smiles:
                bfly = smile.check_arbitrage()
                if not bfly.ok:
                    raise ValueError(f"Butterfly arbitrage at expiry {iso(smile.expiry)}: {bfly}")
            if len(surface.smiles) >= 2:
                cal = check_calendar(surface.smiles)
                if not cal.ok:
                    raise ValueError(str(cal))
        return surface

    def _resolve_expiry(
        self, expiry: ArrayLike | DateLike
    ) -> tuple[tuple[int, ...], FloatArray, np.ndarray, FloatArray]:
        """Map expiries to broadcastable seconds, times, segment indices, and fractions."""
        exp_shape = np.shape(np.asarray(expiry, dtype=object))
        when = as_datetime_array(expiry)
        if np.any(np.isnat(when)):
            raise ValueError("expiry must not contain missing dates (NaT).")
        when_sec = when.astype("datetime64[s]").astype(np.int64)
        node_secs = np.array(
            [int(s.expiry.astype("datetime64[s]").astype(np.int64)) for s in self.smiles],
            dtype=np.int64,
        )
        node_times = np.array([s.time for s in self.smiles], dtype=np.float64)

        lo, hi = int(node_secs[0]), int(node_secs[-1])
        bad_mask = (when_sec < lo) | (when_sec > hi)
        if np.any(bad_mask):
            bad_iso = iso(when[bad_mask][0])
            raise ValueError(
                f"Expiry {bad_iso} is outside the fitted expiries "
                f"[{iso(self.smiles[0].expiry)}, {iso(self.smiles[-1].expiry)}]."
            )

        if len(self.smiles) == 1:
            t_arr = np.full(when_sec.shape, node_times[0], dtype=np.float64).reshape(exp_shape)
            idx = np.zeros(when_sec.shape, dtype=np.intp).reshape(exp_shape)
            frac = np.zeros(when_sec.shape, dtype=np.float64).reshape(exp_shape)
            return exp_shape, t_arr, idx, frac

        idx_flat = np.clip(
            np.searchsorted(node_secs, when_sec, side="right") - 1, 0, len(self.smiles) - 2
        )
        s0 = node_secs[idx_flat]
        s1 = node_secs[idx_flat + 1]
        frac_flat = (when_sec - s0) / (s1 - s0)
        t_flat = node_times[idx_flat] + frac_flat * (
            node_times[idx_flat + 1] - node_times[idx_flat]
        )
        return (
            exp_shape,
            t_flat.reshape(exp_shape),
            idx_flat.reshape(exp_shape),
            frac_flat.reshape(exp_shape),
        )

    def total_variance(self, strike: ArrayLike, expiry: ArrayLike | DateLike) -> FloatArray:
        r"""Total implied variance :math:`w(K, t)` interpolated across fitted slices.

        At any fitted expiry, returns that slice's exact SVI total variance. Between two
        expiries, blends forward-normalized OTM Black call prices using Gatheral and
        Jacquier's (2014) Lemma 5.1 mixing weight and inverts back to total variance.
        Raises :class:`ValueError` for dates outside the fitted expiry range.
        """
        strike_arr = as_float_array(strike)
        _, _, idx_arr, frac_arr = self._resolve_expiry(expiry)
        k_b, idx_b, frac_b = np.broadcast_arrays(strike_arr, idx_arr, frac_arr)
        out = np.full(k_b.shape, np.nan, dtype=np.float64)

        if len(self.smiles) == 1:
            smile = self.smiles[0]
            valid = k_b > 0.0
            with np.errstate(divide="ignore", invalid="ignore"):
                out[valid] = smile.total_variance(k_b[valid])
            return out

        for seg in range(len(self.smiles) - 1):
            mask = (idx_b == seg) & (k_b > 0.0)
            if not np.any(mask):
                continue
            s1, s2 = self.smiles[seg], self.smiles[seg + 1]
            strikes_seg = k_b[mask]
            f_seg = frac_b[mask]

            log_fwd = (1.0 - f_seg) * math.log(s1.forward) + f_seg * math.log(s2.forward)
            fwd_seg = np.exp(log_fwd)
            log_m = np.log(strikes_seg / fwd_seg)

            w1 = s1.params.total_variance(log_m)
            w2 = s2.params.total_variance(log_m)

            on_left = f_seg == 0.0
            on_right = f_seg == 1.0
            interior = ~(on_left | on_right)

            w_seg = np.empty_like(w1)
            w_seg[on_left] = w1[on_left]
            w_seg[on_right] = w2[on_right]
            if np.any(interior):
                th1 = float(s1.params.total_variance(0.0))
                th2 = float(s2.params.total_variance(0.0))
                th_t = th1 + f_seg[interior] * (th2 - th1)
                alpha = _gatheral_jacquier_alpha(th1, th2, th_t)

                # Work in OTM forward-normalized coordinates (-|k|); e^{k/2} cancels at fixed k
                # and normalized intrinsic is identically zero on both sides.
                x_otm = -np.abs(log_m[interior])
                with np.errstate(invalid="ignore"):
                    c1 = normalized_black(x_otm, np.sqrt(np.maximum(w1[interior], 0.0)))
                    c2 = normalized_black(x_otm, np.sqrt(np.maximum(w2[interior], 0.0)))
                    s_mix = normalized_implied_vol(alpha * c1 + (1.0 - alpha) * c2, x_otm)
                w_seg[interior] = s_mix * s_mix

            out[mask] = w_seg

        return out

    def vol(self, strike: ArrayLike, expiry: ArrayLike | DateLike) -> FloatArray:
        """Interpolated implied volatility, broadcasting strikes against expiries."""
        strike_arr = as_float_array(strike)
        _, t_arr, _, _ = self._resolve_expiry(expiry)
        w = self.total_variance(strike_arr, expiry)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.asarray(np.sqrt(w / t_arr), dtype=np.float64)

    def __repr__(self) -> str:
        n = len(self.smiles)
        unit = "expiry" if n == 1 else "expiries"
        if n == 1:
            return f"SVISurface(1 expiry, {iso(self.smiles[0].expiry)})"
        return (
            f"SVISurface({n} {unit}, {iso(self.smiles[0].expiry)} to {iso(self.smiles[-1].expiry)})"
        )


def quote_weights(vols: ImpliedVols, by: WeightPreset) -> FloatArray:
    r"""One weight per quote in ``vols``, for the given preset.

    Both :func:`fit_svi` and :func:`~vollum.fit_ssvi` minimize the weighted sum of squared
    implied-volatility errors :math:`\sum w_i (\sigma_i^{\text{model}} - \sigma_i)^2`
    within an expiry, so each preset chooses a statistical or economic loss function
    (Christoffersen and Jacobs, 2004):

    - ``"equal"``: all ones, minimizing unweighted mean squared volatility error.
    - ``"vega"``: :math:`\text{vega}_i^2`, using Black-76 vega from
      :func:`~vollum.black76_greeks` at each quote's mid volatility, forward, discount,
      and expiry. Because a first-order option price error is
      :math:`\Delta V_i \approx \text{vega}_i\,\Delta\sigma_i`, weighting by
      :math:`\text{vega}_i^2` turns the fit into least squares in option price (unlike
      libraries that weight linearly by vega, which corresponds to a different objective).
    - ``"spread"``: :math:`1 / \max(\text{ask\_vol}_i - \text{bid\_vol}_i,\;
      \text{MIN\_SPREAD\_WIDTH})^2`, scaling each residual by its own bid–ask width.
      Where ``bid_vol`` is ``NaN``, the width falls back to twice the distance from the
      mid vol to the ask vol, ``2 * (ask_vol - vol)``, and where ``ask_vol`` is ``NaN``,
      to ``2 * (vol - bid_vol)``. A quote with neither has no width, so its weight is
      ``NaN``. Widths are floored at :data:`MIN_SPREAD_WIDTH` (1e-4) so locked quotes
      cannot dominate the fit.

    Both fits leave out any quote whose weight is ``NaN``, zero or infinite, just as they
    leave out a quote with no implied volatility.

    Args:
        vols: Implied volatilities returned by :func:`~vollum.implied_vol`.
        by: One of ``"equal"``, ``"vega"``, or ``"spread"``.

    Returns:
        A one-dimensional ``float64`` array with one entry per quote in ``vols``.

    Raises:
        ValueError: if ``by`` is not one of ``"equal"``, ``"vega"``, or ``"spread"``.

    References:
        Christoffersen, P. and Jacobs, K. (2004). The importance of the loss function in
        option valuation. *Journal of Financial Economics*, 72(2), 291–318.
        https://doi.org/10.1016/j.jfineco.2003.02.001
    """
    if by == "equal":
        return np.ones(len(vols), dtype=np.float64)
    if by == "vega":
        greeks = black76_greeks(
            vols.forward, vols.strike, vols.time, vols.vol, discount=vols.discount
        )
        return np.asarray(greeks.vega * greeks.vega, dtype=np.float64)
    if by == "spread":
        with np.errstate(invalid="ignore"):
            width = np.where(
                np.isnan(vols.bid_vol),
                2.0 * (vols.ask_vol - vols.vol),
                np.where(
                    np.isnan(vols.ask_vol),
                    2.0 * (vols.vol - vols.bid_vol),
                    vols.ask_vol - vols.bid_vol,
                ),
            )
            floored = np.maximum(width, MIN_SPREAD_WIDTH)
            return np.asarray(1.0 / (floored * floored), dtype=np.float64)
    raise ValueError(f"Unknown weight preset {by!r}; expected one of 'equal', 'vega', or 'spread'.")


def fit_svi(
    vols: ImpliedVols,
    expiry: DateLike | None = None,
    *,
    weights: ArrayLike | WeightPreset | None = None,
) -> SVISmile:
    """Fit raw SVI to one expiry of a chain's implied vols.

    Args:
        vols: Implied vols from :func:`vollum.implied_vol`. Quotes with no mid vol are
            left out.
        expiry: Which expiry to fit. May be left out when ``vols`` has only one.
        weights: Relative importance of each quote, aligned with ``vols`` (one entry
            per quote across all expiries), or one of the presets ``"equal"``,
            ``"vega"``, or ``"spread"`` from :func:`quote_weights`. ``None`` (the
            default) weights all quotes equally in implied volatility. A quote whose
            weight is ``NaN``, zero or infinite is left out of the fit.

    Returns:
        An :class:`SVISmile`.

    Raises:
        ValueError: if the expiry is missing or ambiguous, or has fewer than five
            usable quotes, or an unknown weight preset is passed.

    Examples:
        See the quickstart in the README, which runs from a raw chain to a fitted and
        checked smile.
    """
    if expiry is None:
        if vols.expiries.size != 1:
            shown = ", ".join(iso(e) for e in vols.expiries) or "none"
            raise ValueError(f"Say which expiry to fit; these vols have {shown}.")
        when = vols.expiries[0]
    else:
        when = as_datetime(expiry)
    if isinstance(weights, str):
        user: FloatArray | None = quote_weights(vols, cast("WeightPreset", weights))
    elif weights is None:
        user = None
    else:
        user = as_float_array(weights)
    if user is not None and user.shape != (len(vols),):
        raise ValueError(
            f"weights must have one entry per quote in vols, {len(vols)}; got {user.shape}."
        )
    one = vols.select(when)
    in_expiry = vols.expiry == when
    k = one.log_moneyness
    w = one.total_variance
    t = float(one.time[0])
    usable = np.isfinite(k) & np.isfinite(w) & (w > 0.0)
    if t <= 0.0:
        raise ValueError(f"The expiry {iso(when)} is not after the valuation time.")
    params = RawSVI.fit(
        k[usable],
        w[usable],
        weights=None if user is None else user[in_expiry][usable],
    )
    model = params.vol(k[usable], t)
    error = model - one.vol[usable]
    return SVISmile(
        expiry=when,
        time=t,
        forward=float(one.forward[0]),
        discount=float(one.discount[0]),
        params=params,
        n_quotes=int(np.count_nonzero(usable)),
        rmse=float(np.sqrt(np.mean(error * error))),
        max_error=float(np.max(np.abs(error))),
    )


# --------------------------------------------------------------------------------------
# The quasi-explicit fit
# --------------------------------------------------------------------------------------


def _fit(k: FloatArray, w: FloatArray, weight: FloatArray) -> RawSVI:
    """Weighted least-squares raw SVI fit; inputs already validated and filtered."""
    sw = np.sqrt(weight / weight.mean())
    target = w * sw
    floor = _MIN_VARIANCE_FRACTION * float(w.min())
    k_lo, k_hi = float(k.min()), float(k.max())
    span = k_hi - k_lo
    m_bounds = (k_lo - span, k_hi + span)
    log_sigma_bounds = (math.log(1e-4 * span), math.log(10.0 * span))

    def profile(m: float, log_sigma: float) -> tuple[float, FloatArray]:
        return _profile(m, math.exp(log_sigma), k, target, sw, floor)

    def profiled_cost(z: FloatArray) -> float:
        return profile(float(z[0]), float(z[1]))[0]

    # 1. Grid over the two nonlinear parameters.
    m_grid = np.linspace(*m_bounds, _GRID_SIZE)
    ls_grid = np.linspace(*log_sigma_bounds, _GRID_SIZE)
    scores = np.array([[profile(m, ls)[0] for ls in ls_grid] for m in m_grid])
    best = np.argsort(scores, axis=None)[:_STARTS]

    candidates: list[tuple[float, FloatArray]] = []
    for flat in best:
        i, j = np.unravel_index(flat, scores.shape)
        # 2. Nelder–Mead on (m, log sigma), the linear parameters profiled out.
        nm = minimize(
            profiled_cost,
            x0=np.array([m_grid[i], ls_grid[j]], dtype=np.float64),
            method="Nelder-Mead",
            bounds=[m_bounds, log_sigma_bounds],
            options={"xatol": 1e-7, "fatol": 1e-13, "maxiter": 1_000},
        )
        m0, ls0 = (float(v) for v in nm.x)
        _, linear = profile(m0, ls0)
        start = np.array([linear[0], linear[1], linear[2], m0, ls0])
        candidates.append((_objective(start, k, target, sw), start))
        # 3. Trust-region polish of all five parameters together.
        polished = _polish(start, k, target, sw, m_bounds, log_sigma_bounds)
        if polished is not None:
            candidates.append((_objective(polished, k, target, sw), polished))

    _, theta = min(candidates, key=lambda c: c[0])
    a, s_left, s_right, m, log_sigma = (float(v) for v in theta)
    b = 0.5 * (s_left + s_right)
    rho = (s_right - s_left) / (s_right + s_left) if b > 0.0 else 0.0
    return RawSVI(a=a, b=b, rho=rho, m=m, sigma=math.exp(log_sigma))


def _columns(k: FloatArray, m: float, sigma: float) -> tuple[FloatArray, FloatArray]:
    """The left- and right-wing basis functions ``(S - x)/2`` and ``(S + x)/2``."""
    x = k - m
    root = np.hypot(x, sigma)
    return 0.5 * (root - x), 0.5 * (root + x)


def _model(theta: FloatArray, k: FloatArray) -> FloatArray:
    a, s_left, s_right, m, log_sigma = theta
    left, right = _columns(k, float(m), math.exp(log_sigma))
    return np.asarray(a + s_left * left + s_right * right, dtype=np.float64)


def _objective(theta: FloatArray, k: FloatArray, target: FloatArray, sw: FloatArray) -> float:
    r = sw * _model(theta, k) - target
    return float(r @ r)


def _profile(
    m: float, sigma: float, k: FloatArray, target: FloatArray, sw: FloatArray, floor: float
) -> tuple[float, FloatArray]:
    """Best ``(a, left slope, right slope)`` for fixed ``m`` and ``sigma``, and its cost.

    The cost is linear least squares in the three parameters, with both slopes boxed in
    ``[0, _SLOPE_LIMIT]``. A convex problem over a box is solved exactly by trying each
    of the nine combinations of each slope being free, at zero or at the limit, and
    keeping the cheapest whose free slopes land inside the box. The normal equations
    are 3 by 3, so each trial costs next to nothing.
    """
    left, right = _columns(k, m, sigma)
    design = np.stack([sw, sw * left, sw * right])
    gram = design @ design.T
    rhs = design @ target
    base = float(target @ target)
    best_cost, best = math.inf, np.zeros(3)
    for fix_left in (None, 0.0, _SLOPE_LIMIT):
        for fix_right in (None, 0.0, _SLOPE_LIMIT):
            x = np.array([0.0, fix_left or 0.0, fix_right or 0.0])
            free = [0] + [i for i, v in ((1, fix_left), (2, fix_right)) if v is None]
            fixed = [i for i in (1, 2) if i not in free]
            b = rhs[free] - gram[np.ix_(free, fixed)] @ x[fixed]
            try:
                x[free] = np.linalg.solve(gram[np.ix_(free, free)], b)
            except np.linalg.LinAlgError:
                x[free] = np.linalg.lstsq(gram[np.ix_(free, free)], b, rcond=None)[0]
            slopes = x[1:]
            if slopes.min() < -1e-12 or slopes.max() > _SLOPE_LIMIT * (1.0 + 1e-12):
                continue
            x[1:] = np.clip(slopes, 0.0, _SLOPE_LIMIT)
            cost = base - 2.0 * float(rhs @ x) + float(x @ gram @ x)
            if cost < best_cost:
                best_cost, best = cost, x
    lowest = best[0] + sigma * math.sqrt(best[1] * best[2])
    if lowest < floor:
        best = best.copy()
        best[0] += floor - lowest
        best_cost = base - 2.0 * float(rhs @ best) + float(best @ gram @ best)
    return max(best_cost, 0.0) / base, best


def _polish(
    start: FloatArray,
    k: FloatArray,
    target: FloatArray,
    sw: FloatArray,
    m_bounds: tuple[float, float],
    log_sigma_bounds: tuple[float, float],
) -> FloatArray | None:
    """Bounded Gauss–Newton refinement of all five parameters.

    Returns ``None`` if it fails or leaves the smile with non-positive variance.
    """

    def residual(theta: FloatArray) -> FloatArray:
        return sw * _model(theta, k) - target

    def jacobian(theta: FloatArray) -> FloatArray:
        _, s_left, s_right, m, log_sigma = theta
        sigma = math.exp(log_sigma)
        x = k - m
        root = np.hypot(x, sigma)
        d_m = 0.5 * (s_right * (-x / root - 1.0) + s_left * (-x / root + 1.0))
        d_log_sigma = 0.5 * (s_left + s_right) * sigma * sigma / root
        cols = [np.ones_like(k), 0.5 * (root - x), 0.5 * (root + x), d_m, d_log_sigma]
        return np.asarray(sw[:, None] * np.column_stack(cols), dtype=np.float64)

    lower = np.array([-np.inf, 0.0, 0.0, m_bounds[0], log_sigma_bounds[0]])
    upper = np.array([np.inf, _SLOPE_LIMIT, _SLOPE_LIMIT, m_bounds[1], log_sigma_bounds[1]])
    x0 = np.clip(start, lower, upper)
    try:
        res = least_squares(
            residual,
            x0,
            jac=jacobian,
            bounds=(lower, upper),
            method="trf",
            x_scale="jac",
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-13,
            max_nfev=500,
        )
    except (ValueError, np.linalg.LinAlgError):  # pragma: no cover - defensive
        return None
    theta = np.asarray(res.x, dtype=np.float64)
    a, s_left, s_right, _, log_sigma = theta
    if not np.all(np.isfinite(theta)):  # pragma: no cover - defensive
        return None
    if a + math.exp(log_sigma) * math.sqrt(s_left * s_right) <= 0.0:
        return None
    return theta
