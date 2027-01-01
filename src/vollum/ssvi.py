r"""SSVI: one arbitrage-free surface across every expiry.

Gatheral and Jacquier's (2014) surface SVI writes total implied variance at
log-moneyness :math:`k = \ln(K/F_t)` as a function of the at-the-money total variance
:math:`\theta_t = \sigma_{\text{ATM}}(t)^2\,t`:

.. math::

    w(k, \theta_t) = \frac{\theta_t}{2}\left(1 + \rho\,\varphi(\theta_t)\,k
        + \sqrt{\left(\varphi(\theta_t)\,k + \rho\right)^2 + 1 - \rho^2}\right).

One skew :math:`\rho` and one curvature function :math:`\varphi` serve every expiry, so
a whole surface takes two or three numbers beyond the at-the-money term structure, and
each expiry's smile is a raw SVI smile (:meth:`SSVI.smile`). Vollum offers the two
curvature functions of the paper:

- :class:`PowerLawPhi`, :math:`\varphi(\theta) = \eta\,\theta^{-\gamma}(1+\theta)^{\gamma-1}`
  (their equation 4.5). The surface is free of static arbitrage when
  :math:`\eta(1+|\rho|) \le 2` and :math:`0 \le \gamma \le 1/2`.
- :class:`HestonLikePhi`, :math:`\varphi(\theta) = \frac{1}{\lambda\theta}\left(1 -
  \frac{1 - e^{-\lambda\theta}}{\lambda\theta}\right)` (their example 4.1), whose
  smiles mimic the Heston model's. The surface is free of static arbitrage when
  :math:`\lambda \ge (1+|\rho|)/4` (their remark 4.5).

In both cases :math:`\theta_t` must not fall as :math:`t` grows (their theorem 4.1).

**The fit.** :func:`fit_ssvi` fits :math:`\rho`, the curvature parameters and one
:math:`\theta` per expiry to every quote at once, by bounded least squares in implied
volatility. The parameters are written so that every point the optimizer can reach is
an arbitrage-free surface: :math:`\theta` is the first expiry's value plus increments
that cannot be negative, and the curvature is scaled to its bound, so
:math:`\eta(1+|\rho|) \le 2` or :math:`\lambda \ge (1+|\rho|)/4` holds by
construction. A coarse grid over the global parameters, with each :math:`\theta` read
off the quotes near the money, gives three starts; a trust-region solver with the exact
Jacobian refines each.

**Between expiries.** :math:`\theta_t` is interpolated linearly in time between fitted
expiries, which keeps it non-decreasing, and beyond them it is held at the nearest
fitted at-the-money volatility (:math:`\theta_t \propto t`), the linear extrapolation
Gatheral and Jacquier suggest. Forwards and discount factors are interpolated linearly
in :math:`\ln F` and :math:`\ln D`, so rates are flat between expiries.

References:
    Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces.
    *Quantitative Finance*, 14(1), 59–71. https://doi.org/10.1080/14697688.2013.819986
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from scipy.optimize import least_squares

from vollum._dates import (
    DateLike,
    DatetimeArray,
    as_datetime,
    as_datetime_array,
    iso,
    year_fraction,
)
from vollum._typing import ArrayLike, FloatArray, IntArray, as_float_array, read_only
from vollum.arbitrage import CalendarReport, SurfaceReport, calendar_pair
from vollum.density import Density, default_strikes, density_from_smile
from vollum.svi import NaturalSVI, RawSVI, WeightPreset, quote_weights

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vollum.iv import ImpliedVols

__all__ = ["SSVI", "HestonLikePhi", "PowerLawPhi", "SSVISurface", "fit_ssvi"]

type PhiKind = Literal["power_law", "heston"]

_BOUND_SLACK = 1e-12
"""Relative slack allowed when checking a parameter against its no-arbitrage bound."""

_MIN_QUOTES_PER_EXPIRY = 3
_STARTS = 3
_MIN_SCALE = 1e-8
"""Smallest curvature scale the fit may use, as a share of its bound."""

_MAX_HESTON_LOG_MULTIPLE = math.log(1e4)
"""Heston-like λ may reach this multiple of its lower bound, as a logarithm."""

_SERIES_LIMIT = 0.5
"""Below this value of λθ, the Heston-like φ is summed as a power series."""

_SERIES_TERMS = 18


# --------------------------------------------------------------------------------------
# Curvature functions
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PowerLawPhi:
    r"""Power-law curvature, :math:`\varphi(\theta) = \eta\,\theta^{-\gamma}(1+\theta)^{\gamma-1}`.

    Gatheral and Jacquier's (2014) equation 4.5. Near the money the curvature falls like
    :math:`\theta^{-\gamma}` for short expiries, as observed smiles do, and like
    :math:`\theta^{-1}` for long ones.

    Attributes:
        eta: Overall level of the curvature. Positive.
        gamma: How fast the curvature falls with :math:`\theta`, from 0 up to but not
            including 1. The surface is free of static arbitrage only up to 1/2.
    """

    eta: float
    gamma: float

    def __post_init__(self) -> None:
        for name in ("eta", "gamma"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"PowerLawPhi {name} must be finite, not {value}.")
            object.__setattr__(self, name, value)
        if self.eta <= 0.0:
            raise ValueError(f"PowerLawPhi eta must be positive; got {self.eta}.")
        if not 0.0 <= self.gamma < 1.0:
            raise ValueError(f"PowerLawPhi gamma must be in [0, 1); got {self.gamma}.")

    def __call__(self, theta: ArrayLike) -> FloatArray:
        r""":math:`\varphi(\theta)`."""
        t = as_float_array(theta)
        return np.asarray(self.eta * t**-self.gamma * (1.0 + t) ** (self.gamma - 1.0))

    def derivative(self, theta: ArrayLike) -> FloatArray:
        r""":math:`\varphi'(\theta)`."""
        t = as_float_array(theta)
        return np.asarray(self(t) * (-self.gamma / t + (self.gamma - 1.0) / (1.0 + t)))

    def free_of_arbitrage(self, rho: float) -> bool:
        r"""Whether :math:`\eta(1+|\rho|) \le 2` and :math:`\gamma \le 1/2`."""
        return self.gamma <= 0.5 and self.eta * (1.0 + abs(rho)) <= 2.0 * (1.0 + _BOUND_SLACK)

    def to_dict(self) -> dict[str, Any]:
        """The parameters as a dictionary, ready for JSON."""
        return {"kind": "power_law", "eta": self.eta, "gamma": self.gamma}


@dataclass(frozen=True, slots=True)
class HestonLikePhi:
    r"""Heston-like curvature, Gatheral and Jacquier's example 4.1.

    .. math::

        \varphi(\theta) = \frac{1}{\lambda\theta}
            \left(1 - \frac{1 - e^{-\lambda\theta}}{\lambda\theta}\right)

    It matches the way the Heston model's at-the-money skew decays with the expiry. It
    never exceeds 1/2, so it gives shallow smiles at short expiries; the power law
    usually fits equity index options better there.

    Attributes:
        lam: The decay rate :math:`\lambda`. Positive. The surface is free of static
            arbitrage when it is at least :math:`(1+|\rho|)/4`.
    """

    lam: float

    def __post_init__(self) -> None:
        value = float(self.lam)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"HestonLikePhi lam must be positive and finite; got {value}.")
        object.__setattr__(self, "lam", value)

    def __call__(self, theta: ArrayLike) -> FloatArray:
        r""":math:`\varphi(\theta)`."""
        return np.asarray(_heston_g(self.lam * as_float_array(theta))[0])

    def derivative(self, theta: ArrayLike) -> FloatArray:
        r""":math:`\varphi'(\theta)`."""
        return np.asarray(self.lam * _heston_g(self.lam * as_float_array(theta))[1])

    def free_of_arbitrage(self, rho: float) -> bool:
        r"""Whether :math:`\lambda \ge (1+|\rho|)/4`."""
        return self.lam * (1.0 + _BOUND_SLACK) >= 0.25 * (1.0 + abs(rho))

    def to_dict(self) -> dict[str, Any]:
        """The parameters as a dictionary, ready for JSON."""
        return {"kind": "heston", "lam": self.lam}


def _heston_g(x: FloatArray) -> tuple[FloatArray, FloatArray]:
    r""":math:`g(x) = (x - 1 + e^{-x})/x^2` and :math:`g'(x)`.

    The Heston-like curvature is :math:`\varphi(\theta) = g(\lambda\theta)`.

    Both lose every digit to cancellation for small :math:`x`, so below
    ``_SERIES_LIMIT`` they are summed from :math:`g(x) = \sum_n (-x)^n/(n+2)!`.
    """
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < _SERIES_LIMIT
    xs = np.where(small, x, 0.0)
    g_series = np.zeros_like(x)
    dg_series = np.zeros_like(x)
    for n in range(_SERIES_TERMS, -1, -1):  # Horner, highest power first
        c = (-1.0) ** n / math.factorial(n + 2)
        g_series = g_series * xs + c
        if n >= 1:
            dg_series = dg_series * xs + n * c
    xl = np.where(small, 1.0, x)
    e = np.exp(-xl)
    g_closed = (xl - 1.0 + e) / (xl * xl)
    dg_closed = (2.0 - xl - (2.0 + xl) * e) / xl**3
    return np.where(small, g_series, g_closed), np.where(small, dg_series, dg_closed)


type Phi = PowerLawPhi | HestonLikePhi


def _phi_from_dict(params: dict[str, Any]) -> Phi:
    kind = params.get("kind")
    if kind == "power_law":
        return PowerLawPhi(eta=params["eta"], gamma=params["gamma"])
    if kind == "heston":
        return HestonLikePhi(lam=params["lam"])
    raise ValueError(f"Unknown curvature function {kind!r}; expected 'power_law' or 'heston'.")


# --------------------------------------------------------------------------------------
# The parameterization
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SSVI:
    r"""The SSVI formula: a skew and a curvature function shared by every expiry.

    Attributes:
        rho: Skew, strictly between -1 and 1. Negative for the downward skew of equity
            indices.
        phi: The curvature function, :class:`PowerLawPhi` or :class:`HestonLikePhi`.

    Examples:
        At the money, total variance is :math:`\theta` itself, whatever the skew:

        >>> import vollum as vl
        >>> ssvi = vl.SSVI(rho=-0.7, phi=vl.PowerLawPhi(eta=1.1, gamma=0.4))
        >>> float(ssvi.total_variance(0.0, 0.04))
        0.04
        >>> ssvi.free_of_static_arbitrage
        True
    """

    rho: float
    phi: Phi

    def __post_init__(self) -> None:
        rho = float(self.rho)
        if not -1.0 < rho < 1.0:
            raise ValueError(f"SSVI rho must be strictly between -1 and 1; got {rho}.")
        if not isinstance(self.phi, PowerLawPhi | HestonLikePhi):
            raise TypeError("SSVI phi must be a PowerLawPhi or a HestonLikePhi.")
        object.__setattr__(self, "rho", rho)

    def total_variance(self, log_moneyness: ArrayLike, theta: ArrayLike) -> FloatArray:
        r"""Total implied variance :math:`w(k, \theta)`, broadcasting the two arguments."""
        return self.derivatives(log_moneyness, theta)[0]

    def derivatives(
        self, log_moneyness: ArrayLike, theta: ArrayLike
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        r"""Total variance and its first two derivatives in :math:`k`, :math:`(w, w', w'')`."""
        k, t = np.broadcast_arrays(as_float_array(log_moneyness), as_float_array(theta))
        rho = self.rho
        phi = self.phi(t)
        x = phi * k + rho
        root = np.sqrt(x * x + 1.0 - rho * rho)
        w = 0.5 * t * (1.0 + rho * phi * k + root)
        dw = 0.5 * t * phi * (rho + x / root)
        d2w = 0.5 * t * phi * phi * (1.0 - rho * rho) / root**3
        return np.asarray(w), np.asarray(dw), np.asarray(d2w)

    def smile(self, theta: float) -> RawSVI:
        r"""The smile at one value of :math:`\theta`, as raw SVI.

        By Gatheral and Jacquier's lemma 3.1, :math:`a = \tfrac{\theta}{2}(1-\rho^2)`,
        :math:`b = \tfrac{\theta\varphi}{2}`, :math:`m = -\rho/\varphi` and
        :math:`\sigma = \sqrt{1-\rho^2}/\varphi`, with :math:`\rho` unchanged.

        Raises:
            ValueError: if ``theta`` is not positive.
        """
        theta = float(theta)
        if not theta > 0.0:
            raise ValueError(f"theta must be positive; got {theta}.")
        return NaturalSVI(
            delta=0.0, mu=0.0, rho=self.rho, omega=theta, zeta=float(self.phi(theta))
        ).to_raw()

    @property
    def free_of_static_arbitrage(self) -> bool:
        r"""Whether the parameters meet Gatheral and Jacquier's sufficient conditions.

        Then the surface has no butterfly arbitrage at any expiry, and no calendar
        arbitrage either as long as :math:`\theta_t` does not fall with :math:`t`.
        """
        return self.phi.free_of_arbitrage(self.rho)

    def to_dict(self) -> dict[str, Any]:
        """The parameters as a dictionary, ready for JSON."""
        return {"rho": self.rho, "phi": self.phi.to_dict()}

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> SSVI:
        """Rebuild the parameters from :meth:`to_dict` output."""
        return cls(rho=params["rho"], phi=_phi_from_dict(params["phi"]))


# --------------------------------------------------------------------------------------
# A fitted surface
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, repr=False)
class SSVISurface:
    r"""An SSVI surface fitted to a chain: every expiry, every strike, one formula.

    Made by :func:`fit_ssvi`. The arrays have one entry per fitted expiry and are
    read-only.

    Attributes:
        valuation: When the quotes were taken.
        expiry: The fitted expiries, earliest first.
        forward: Forward to each expiry.
        discount: Discount factor to each expiry.
        theta: At-the-money total variance :math:`\theta` at each expiry.
        params: The shared :class:`SSVI` parameters.
        n_quotes: Quotes the fit used.
        rmse: Root-mean-square error of the fitted implied volatility against the
            quotes' mid vols, in volatility units (0.01 is one vol point).
        max_error: Largest absolute error, in the same units.
    """

    valuation: np.datetime64
    expiry: DatetimeArray
    forward: FloatArray
    discount: FloatArray
    theta: FloatArray
    params: SSVI
    n_quotes: int = 0
    rmse: float = math.nan
    max_error: float = math.nan

    def __post_init__(self) -> None:
        object.__setattr__(self, "valuation", as_datetime(self.valuation))
        object.__setattr__(self, "expiry", read_only(as_datetime_array(self.expiry)))
        for name in ("forward", "discount", "theta"):
            object.__setattr__(self, name, read_only(as_float_array(getattr(self, name)).ravel()))
        n = self.expiry.size
        if n == 0 or not self.forward.size == self.discount.size == self.theta.size == n:
            raise ValueError("expiry, forward, discount and theta need one entry per expiry.")
        if np.any(np.diff(self.expiry.astype(np.int64)) <= 0):
            raise ValueError("expiry must be strictly increasing.")
        if not np.all(self.time > 0.0):
            raise ValueError("Every expiry must be after the valuation time.")
        for name in ("forward", "discount", "theta"):
            values = getattr(self, name)
            if not np.all(np.isfinite(values) & (values > 0.0)):
                raise ValueError(f"{name} must be positive and finite at every expiry.")

    # ------------------------------------------------------------------ term structure

    @property
    def time(self) -> FloatArray:
        """Year fraction to each expiry, ACT/365 Fixed."""
        return year_fraction(self.valuation, self.expiry)

    @property
    def atm_vol(self) -> FloatArray:
        r"""At-the-money implied volatility at each expiry, :math:`\sqrt{\theta/T}`."""
        return np.asarray(np.sqrt(self.theta / self.time), dtype=np.float64)

    def at(self, expiry: ArrayLike | DateLike) -> tuple[FloatArray, FloatArray, FloatArray]:
        r"""Forward, discount factor and :math:`\theta` at any expiry, fitted or not.

        Between fitted expiries, :math:`\theta` is linear in time and :math:`\ln F` and
        :math:`\ln D` are linear in time. Beyond them, :math:`\theta` keeps the nearest
        fitted at-the-money volatility, and the forward and discount factor keep the
        nearest rates. See the module notes.

        Args:
            expiry: One expiry or an array of them.

        Returns:
            ``(forward, discount, theta)``, arrays of the shape of ``expiry``. NaN for an
            expiry at or before the valuation time.
        """
        t = self._times(expiry)
        return self._at_time(t)

    def _times(self, expiry: ArrayLike | DateLike) -> FloatArray:
        shape = np.shape(np.asarray(expiry, dtype=object))
        when = as_datetime_array(expiry)
        return year_fraction(self.valuation, when).reshape(shape)

    def _at_time(self, t: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        nodes = self.time
        with np.errstate(divide="ignore", invalid="ignore"):
            valid = t > 0.0
            theta = np.interp(t, nodes, self.theta)
            theta = np.where(t < nodes[0], self.theta[0] * t / nodes[0], theta)
            theta = np.where(t > nodes[-1], self.theta[-1] * t / nodes[-1], theta)
            log_f = _linear(t, nodes, np.log(self.forward))
            log_d = _linear(t, np.concatenate([[0.0], nodes]), np.log(np.r_[1.0, self.discount]))
        nan = np.nan
        return (
            np.asarray(np.where(valid, np.exp(log_f), nan), dtype=np.float64),
            np.asarray(np.where(valid, np.exp(log_d), nan), dtype=np.float64),
            np.asarray(np.where(valid, theta, nan), dtype=np.float64),
        )

    # ------------------------------------------------------------------ evaluation

    def total_variance(self, strike: ArrayLike, expiry: ArrayLike | DateLike) -> FloatArray:
        """Fitted total implied variance, broadcasting strikes against expiries.

        Examples:
            >>> import vollum as vl
            >>> surface = vl.SSVISurface(
            ...     valuation="2027-01-15",
            ...     expiry=["2027-04-16", "2028-01-15"],
            ...     forward=[4850.0, 4930.0],
            ...     discount=[0.99, 0.96],
            ...     theta=[0.0081, 0.0361],
            ...     params=vl.SSVI(rho=-0.7, phi=vl.PowerLawPhi(eta=1.1, gamma=0.4)),
            ... )
            >>> round(float(surface.vol(4930.0, "2028-01-15")), 12)  # a year out, at the money
            0.19
        """
        f, _, theta = self.at(expiry)
        k = np.log(as_float_array(strike) / f)
        return self.params.total_variance(k, theta)

    def vol(self, strike: ArrayLike, expiry: ArrayLike | DateLike) -> FloatArray:
        """Fitted implied volatility, broadcasting strikes against expiries."""
        w = self.total_variance(strike, expiry)
        t = self._times(expiry)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.asarray(np.sqrt(w / t), dtype=np.float64)

    def smile(self, expiry: DateLike) -> RawSVI:
        """The smile at one expiry, as raw SVI in log-moneyness ``ln(K / F)``.

        Raises:
            ValueError: if the expiry is not after the valuation time.
        """
        _, _, theta = self.at(expiry)
        if not float(theta) > 0.0:
            raise ValueError(f"The expiry {iso(as_datetime(expiry))} is not after valuation.")
        return self.params.smile(float(theta))

    def density(self, expiry: DateLike, strikes: ArrayLike | None = None) -> Density:
        """The risk-neutral density of the underlying at one expiry.

        Computed exactly from the smile's derivatives; see :mod:`vollum.density`.

        Args:
            expiry: Any expiry after the valuation time, fitted or not.
            strikes: Where to evaluate it. By default, 401 strikes evenly spaced in
                log-moneyness from the 0.01% quantile to the 99.99% quantile.

        Returns:
            A :class:`~vollum.Density`.
        """
        when = as_datetime(expiry)
        f, d, theta = (float(v) for v in self.at(when))
        if not theta > 0.0:
            raise ValueError(f"The expiry {iso(when)} is not after the valuation time.")

        def derivatives(k: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
            return self.params.derivatives(k, theta)

        strike = default_strikes(f, derivatives) if strikes is None else as_float_array(strikes)
        pdf, cdf = density_from_smile(strike, f, *derivatives(np.log(strike / f)))
        return Density(
            expiry=when,
            time=float(self._times(when)),
            forward=f,
            discount=d,
            strike=strike,
            pdf=pdf,
            cdf=cdf,
        )

    # ------------------------------------------------------------------ arbitrage

    def check_arbitrage(self, *, tolerance: float = 1e-10) -> SurfaceReport:
        """Check the surface for butterfly and calendar arbitrage.

        Each fitted expiry's smile is checked with Durrleman's condition, as
        :meth:`RawSVI.check_arbitrage` does, and each pair of consecutive expiries with
        :func:`vollum.check_calendar`'s scan. The report also says whether the
        parameters meet Gatheral and Jacquier's sufficient conditions, which cover every
        expiry in between as well. Surfaces from :func:`fit_ssvi` always do.

        Args:
            tolerance: How far below zero Durrleman's :math:`g` or a calendar gap may go
                and still count as zero, to allow for rounding.

        Returns:
            A :class:`~vollum.SurfaceReport`.
        """
        if not tolerance >= 0.0:
            raise ValueError(f"tolerance must not be negative; got {tolerance}.")
        smiles = [self.params.smile(float(theta)) for theta in self.theta]
        butterfly = tuple(
            s.check_arbitrage(forward=float(f), tolerance=tolerance)
            for s, f in zip(smiles, self.forward, strict=True)
        )
        pairs = tuple(
            calendar_pair(
                smiles[i],
                smiles[i + 1],
                expiries=(self.expiry[i], self.expiry[i + 1]),
                tolerance=tolerance,
            )
            for i in range(len(smiles) - 1)
        )
        calendar = CalendarReport(ok=all(p.ok for p in pairs), pairs=pairs, tolerance=tolerance)
        rising = bool(np.all(np.diff(self.theta) >= 0.0))
        return SurfaceReport(
            ok=calendar.ok and all(r.ok for r in butterfly),
            expiry=self.expiry,
            butterfly=butterfly,
            calendar=calendar,
            conditions_ok=rising and self.params.free_of_static_arbitrage,
        )

    # ------------------------------------------------------------------ IO

    def to_dict(self) -> dict[str, Any]:
        """The surface as plain Python types, ready for JSON. Dates are ISO 8601."""
        return {
            "valuation": iso(self.valuation),
            "expiry": [iso(e) for e in self.expiry],
            "forward": self.forward.tolist(),
            "discount": self.discount.tolist(),
            "theta": self.theta.tolist(),
            "params": self.params.to_dict(),
            "n_quotes": self.n_quotes,
            "rmse": self.rmse,
            "max_error": self.max_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SSVISurface:
        """Rebuild a surface from :meth:`to_dict` output."""
        return cls(
            valuation=data["valuation"],
            expiry=np.array(data["expiry"], dtype="datetime64[s]"),
            forward=np.array(data["forward"], dtype=np.float64),
            discount=np.array(data["discount"], dtype=np.float64),
            theta=np.array(data["theta"], dtype=np.float64),
            params=SSVI.from_dict(data["params"]),
            n_quotes=int(data["n_quotes"]),
            rmse=float(data["rmse"]),
            max_error=float(data["max_error"]),
        )

    def _describe_params(self) -> str:
        phi = self.params.phi
        if isinstance(phi, PowerLawPhi):
            shape = f"eta={phi.eta:.4g}, gamma={phi.gamma:.4g}"
        else:
            shape = f"lambda={phi.lam:.4g}"
        return f"rho={self.params.rho:.4g}, {shape}"

    def __repr__(self) -> str:
        n = self.expiry.size
        span = iso(self.expiry[0]) if n == 1 else f"{iso(self.expiry[0])} to {iso(self.expiry[-1])}"
        return (
            f"SSVISurface({n} {'expiry' if n == 1 else 'expiries'}, {span}; "
            f"{self._describe_params()}; {self.n_quotes} quotes, rmse {self.rmse:.3g})"
        )

    def __str__(self) -> str:
        kind = "power-law" if isinstance(self.params.phi, PowerLawPhi) else "Heston-like"
        lines = [
            f"SSVI surface, {kind} curvature: {self._describe_params()}.",
            (
                f"Fitted to {self.n_quotes} quotes; rmse {100 * self.rmse:.2f} vol points, "
                f"worst {100 * self.max_error:.2f}."
            ),
            "",
            f"{'expiry':<10}  {'years':>6}  {'forward':>10}  {'ATM vol':>7}",
        ]
        for e, t, f, v in zip(self.expiry, self.time, self.forward, self.atm_vol, strict=True):
            lines.append(f"{iso(e):<10}  {t:>6.3f}  {f:>10.2f}  {100 * v:>6.2f}%")
        return "\n".join(lines)


def _linear(t: FloatArray, nodes: FloatArray, values: FloatArray) -> FloatArray:
    """Piecewise-linear interpolation, extended past each end along the end segment."""
    if nodes.size == 1:
        return np.full(np.shape(t), values[0])
    inside = np.interp(t, nodes, values)
    lo = values[0] + (t - nodes[0]) * (values[1] - values[0]) / (nodes[1] - nodes[0])
    hi = values[-1] + (t - nodes[-1]) * (values[-1] - values[-2]) / (nodes[-1] - nodes[-2])
    return np.asarray(np.where(t < nodes[0], lo, np.where(t > nodes[-1], hi, inside)))


# --------------------------------------------------------------------------------------
# The fit
# --------------------------------------------------------------------------------------


def fit_ssvi(
    vols: ImpliedVols,
    *,
    phi: PhiKind = "power_law",
    expiries: Sequence[DateLike] | None = None,
    weights: ArrayLike | WeightPreset | None = None,
) -> SSVISurface:
    """Fit an SSVI surface to every expiry of a chain's implied vols at once.

    Args:
        vols: Implied vols from :func:`vollum.implied_vol`. Quotes with no mid vol are
            left out.
        phi: The curvature function: ``"power_law"`` (the default) for
            :class:`PowerLawPhi`, or ``"heston"`` for :class:`HestonLikePhi`.
        expiries: Which expiries to fit. By default, all of them.
        weights: Relative importance of each quote, aligned with ``vols`` (one entry
            per quote across all expiries), or one of ``"equal"``, ``"vega"``, or
            ``"spread"`` from :func:`~vollum.quote_weights`. ``None`` (the default)
            weights all quotes equally in implied volatility. A quote whose weight is
            ``NaN``, zero or infinite is left out of the fit.

    Returns:
        An :class:`SSVISurface`, free of static arbitrage by construction. See the
        module notes for the method.

    Raises:
        ValueError: if an expiry has fewer than three usable quotes, or is not after
            the valuation time, or ``phi`` or ``weights`` preset is unknown.

    Examples:
        The quickstart in the README fits the sample chain from a raw table of quotes to
        a checked surface.
    """
    if phi not in ("power_law", "heston"):
        raise ValueError(f"phi must be 'power_law' or 'heston', not {phi!r}.")
    if isinstance(weights, str):
        user = quote_weights(vols, cast("WeightPreset", weights))
    elif weights is None:
        user = np.ones(len(vols), dtype=np.float64)
    else:
        user = as_float_array(weights)
    if user.shape != (len(vols),):
        raise ValueError(
            f"weights must have one entry per quote in vols, {len(vols)}; got {user.shape}."
        )
    if np.any(user < 0.0):
        raise ValueError("weights must not be negative.")
    chosen = (
        vols.expiries
        if expiries is None
        else np.unique(np.array([as_datetime(e) for e in expiries], dtype="datetime64[s]"))
    )
    for when in chosen:
        vols.select(when)  # raises, naming the expiries, if one is missing
    t_all = vols.time
    k_all = vols.log_moneyness
    with np.errstate(invalid="ignore"):
        usable = (
            np.isin(vols.expiry, chosen)
            & np.isfinite(k_all)
            & np.isfinite(vols.vol)
            & (vols.vol > 0.0)
            & np.isfinite(user)
            & (user > 0.0)
        )
    index = np.searchsorted(chosen, vols.expiry[usable])
    counts = np.bincount(index, minlength=chosen.size)
    short = [iso(chosen[i]) for i in np.flatnonzero(counts < _MIN_QUOTES_PER_EXPIRY)]
    if short:
        raise ValueError(
            f"SSVI needs at least {_MIN_QUOTES_PER_EXPIRY} usable quotes at each expiry; "
            f"{', '.join(short)} {'has' if len(short) == 1 else 'have'} fewer. Pass "
            "expiries= to leave them out."
        )
    times = year_fraction(vols.valuation, chosen)
    if np.any(times <= 0.0):
        bad = ", ".join(iso(e) for e in chosen[times <= 0.0])
        raise ValueError(f"These expiries are not after the valuation time: {bad}.")
    data = _Data(
        k=k_all[usable],
        vol=vols.vol[usable],
        time=t_all[usable],
        index=index.astype(np.int64),
        sw=np.sqrt(user[usable] / user[usable].mean()),
        n=chosen.size,
    )
    z, cost = _solve(data, phi)
    rho, curvature, theta = _unpack(z, phi, data.n)
    params = SSVI(rho=rho, phi=curvature)
    model = np.sqrt(params.total_variance(data.k, theta[data.index]) / data.time)
    error = model - data.vol
    first = np.array([np.flatnonzero(vols.expiry == e)[0] for e in chosen])
    del cost
    return SSVISurface(
        valuation=vols.valuation,
        expiry=chosen,
        forward=vols.forward[first],
        discount=vols.discount[first],
        theta=theta,
        params=params,
        n_quotes=int(data.k.size),
        rmse=float(np.sqrt(np.mean(error * error))),
        max_error=float(np.max(np.abs(error))),
    )


@dataclass(frozen=True, slots=True)
class _Data:
    k: FloatArray
    vol: FloatArray
    time: FloatArray
    index: IntArray
    sw: FloatArray
    n: int


def _unpack(z: FloatArray, kind: PhiKind, n: int) -> tuple[float, Phi, FloatArray]:
    r"""Parameters ``z`` of the optimizer to ``(rho, phi, theta)``.

    ``z`` is ``[rho, scale, (gamma), theta_1, step_2, ..., step_n]``: for the power law
    :math:`\eta = 2\,\text{scale}/(1+|\rho|)`, and for the Heston-like curvature
    :math:`\lambda = (1+|\rho|)\,e^{\text{scale}}/4`.
    """
    rho = float(z[0])
    if kind == "power_law":
        phi: Phi = PowerLawPhi(eta=2.0 * float(z[1]) / (1.0 + abs(rho)), gamma=float(z[2]))
        rest = z[3:]
    else:
        phi = HestonLikePhi(lam=0.25 * (1.0 + abs(rho)) * math.exp(float(z[1])))
        rest = z[2:]
    theta = np.cumsum(rest[:n])
    return rho, phi, np.asarray(theta, dtype=np.float64)


def _residual_and_jacobian(
    z: FloatArray, data: _Data, kind: PhiKind, *, jacobian: bool
) -> tuple[FloatArray, FloatArray | None]:
    """Vol residuals ``sw * (model - market)`` and, if asked, their exact Jacobian."""
    rho, phi_fn, theta_nodes = _unpack(z, kind, data.n)
    theta = theta_nodes[data.index]
    k = data.k
    phi = phi_fn(theta)
    x = phi * k + rho
    root = np.sqrt(x * x + 1.0 - rho * rho)
    w = 0.5 * theta * (1.0 + rho * phi * k + root)
    model = np.sqrt(w / data.time)
    r = data.sw * (model - data.vol)
    if not jacobian:
        return r, None

    dr_dw = data.sw / (2.0 * np.sqrt(w * data.time))
    dw_dphi = 0.5 * theta * k * (rho + x / root)
    dw_drho = 0.5 * theta * phi * k * (1.0 + 1.0 / root)  # with phi held fixed
    sign = math.copysign(1.0, rho) if rho != 0.0 else 0.0
    columns: list[FloatArray] = []
    if isinstance(phi_fn, PowerLawPhi):
        scale = float(z[1])
        dphi_drho = -phi * sign / (1.0 + abs(rho))
        columns.append(dw_drho + dw_dphi * dphi_drho)
        columns.append(dw_dphi * phi / scale)
        columns.append(dw_dphi * phi * np.log1p(1.0 / theta))
    else:
        lam = phi_fn.lam
        dg = _heston_g(lam * theta)[1]
        dphi_dlam = theta * dg
        columns.append(dw_drho + dw_dphi * dphi_dlam * lam * sign / (1.0 + abs(rho)))
        columns.append(dw_dphi * dphi_dlam * lam)
    dw_dtheta = w / theta + dw_dphi * phi_fn.derivative(theta)
    per_node = np.zeros((k.size, data.n))
    per_node[np.arange(k.size), data.index] = dw_dtheta
    # theta_i = theta_1 + step_2 + ... + step_i, so each step moves every later node.
    steps = np.cumsum(per_node[:, ::-1], axis=1)[:, ::-1]
    jac = np.column_stack([*columns, steps]) * dr_dw[:, None]
    return r, np.asarray(jac, dtype=np.float64)


def _initial_theta(data: _Data) -> FloatArray:
    """At-the-money total variance at each expiry, read off the quotes near the money."""
    theta = np.empty(data.n)
    for i in range(data.n):
        mine = data.index == i
        order = np.argsort(data.k[mine])
        k = data.k[mine][order]
        w = (data.vol[mine] ** 2 * data.time[mine])[order]
        theta[i] = np.interp(0.0, k, w)
    return np.maximum.accumulate(theta)


def _solve(data: _Data, kind: PhiKind) -> tuple[FloatArray, float]:
    theta0 = _initial_theta(data)
    nodes = np.concatenate([[theta0[0]], np.diff(theta0)])
    rhos = np.linspace(-0.9, 0.9, 7)
    if kind == "power_law":
        shapes: list[list[float]] = [
            [s, g] for s in (0.1, 0.35, 0.65, 0.95) for g in (0.1, 0.3, 0.5)
        ]
        lower_shape = [_MIN_SCALE, 0.0]
        upper_shape = [1.0, 0.5]
    else:
        shapes = [[v] for v in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)]
        lower_shape = [0.0]
        upper_shape = [_MAX_HESTON_LOG_MULTIPLE]
    starts = [np.array([rho, *shape, *nodes]) for rho in rhos for shape in shapes]

    def residual(z: FloatArray) -> FloatArray:
        return _residual_and_jacobian(z, data, kind, jacobian=False)[0]

    def jacobian(z: FloatArray) -> FloatArray:
        return cast("FloatArray", _residual_and_jacobian(z, data, kind, jacobian=True)[1])

    def cost(z: FloatArray) -> float:
        r = residual(z)
        return float(r @ r)

    starts.sort(key=cost)
    tiny = 1e-12 * float(theta0.max())
    lower = np.array([-1.0 + 1e-9, *lower_shape, tiny] + [0.0] * (data.n - 1))
    upper = np.array([1.0 - 1e-9, *upper_shape] + [np.inf] * data.n)

    best_z, best_cost = starts[0], cost(starts[0])
    for start in starts[:_STARTS]:
        x0 = np.clip(start, lower, upper)
        res = least_squares(
            residual,
            x0,
            jac=jacobian,
            bounds=(lower, upper),
            method="trf",
            x_scale="jac",
            ftol=1e-14,
            xtol=1e-14,
            gtol=1e-14,
            max_nfev=2_000,
        )
        c = cost(res.x)
        if c < best_cost:
            best_z, best_cost = np.asarray(res.x, dtype=np.float64), c
    return best_z, best_cost
