r"""Extended SSVI: a skew that varies with expiry, fitted slice by slice.

SSVI (:mod:`vollum.ssvi`) shares one skew :math:`\rho` across every expiry, which is why
it fits index surfaces well at the front and less well at the back, where the skew
flattens. Extended SSVI (eSSVI) of Hendriks and Martini (2019) gives each expiry its own
slice of three numbers, the at-the-money total variance :math:`\theta`, the skew
:math:`\rho` and :math:`\psi = \theta\,\varphi(\theta)`, and writes total implied variance
at log-moneyness :math:`k = \ln(K/F_t)` as

.. math::

    w(k) = \frac{\theta}{2}\left(1 + \frac{\rho\psi k}{\theta}
        + \sqrt{\left(\frac{\psi k}{\theta} + \rho\right)^2 + 1 - \rho^2}\right).

With :math:`\varphi = \psi/\theta`, each slice is an SSVI smile and so a raw SVI smile
(:meth:`ESSVISlice.smile`). Both :math:`\theta` and :math:`\psi` are in units of total
variance (annualized variance times years).

**No butterfly arbitrage** in a slice follows from Gatheral and Jacquier's (2014)
theorem 4.2, written in :math:`\psi` as Corbetta et al. (2019, section 5) do:

.. math::

    \psi < \frac{4}{1 + |\rho|}, \qquad \psi \le 2\sqrt{\frac{\theta}{1 + |\rho|}}.

**No calendar arbitrage** between consecutive slices :math:`(\theta_1, \rho_1, \psi_1)`
and :math:`(\theta_2, \rho_2, \psi_2)` needs both wing slopes :math:`\psi(1 \pm \rho)/2`
not to fall and :math:`\theta` not to fall (Hendriks and Martini, 2019, proposition 3.5):

.. math::

    \theta_2 \ge \theta_1, \qquad
    \psi_2 \ge \psi_1 \max\left(\frac{1 + \rho_1}{1 + \rho_2},
        \frac{1 - \rho_1}{1 - \rho_2}\right),

the second being the same as :math:`|\rho_2\psi_2 - \rho_1\psi_1| \le \psi_2 - \psi_1`.
These alone do not keep the slices from crossing. The same proposition makes them
sufficient with either of

.. math::

    \frac{\psi_2}{\theta_2} \le \frac{\psi_1}{\theta_1}
    \qquad\text{or}\qquad
    (\rho_1 - c\rho_2)^2 \le (p - 1)\left(\frac{c^2}{p} - 1\right),
    \quad p = \frac{\theta_2}{\theta_1},\ c = \frac{\psi_2}{\psi_1}.

The first says the curvature :math:`\varphi = \psi/\theta` does not rise with
:math:`\theta`, as it falls in every SSVI curvature function of :mod:`vollum.ssvi`.

**The fit.** :func:`fit_essvi` fits one slice at a time, earliest first, as Corbetta et
al. (2019) propose. Each slice is parameterized so that every point the optimizer can
reach meets the butterfly bounds and the calendar conditions with the first of the two
sufficient alternatives, :math:`\psi/\theta` not rising, against the slice before it:
:math:`\rho` is held to the interval where the first butterfly bound can still be met,
:math:`\theta` starts at the least value the other bounds allow, and :math:`\psi` runs
between the wing-slope bound and the smallest of the upper bounds. A global fit of all
slices at once is not offered.

**Between and beyond the slices.** Between two fitted expiries :math:`T_i < t < T_{i+1}`,
with :math:`\lambda = (t - T_i)/(T_{i+1} - T_i)`, :math:`\theta`, :math:`\psi` and
:math:`\rho\psi` are interpolated linearly in :math:`\lambda` (Corbetta et al., 2019,
section 5.1), which keeps every interpolated slice free of static arbitrage. Before the
first expiry, :math:`\theta_t = \lambda\theta_1` and :math:`\psi_t = \lambda\psi_1` with
:math:`\lambda = t/T_1` and :math:`\rho_t = \rho_1` (their section 5.2), which keeps the
first at-the-money volatility, as :class:`~vollum.SSVISurface` does. Beyond the last,
:math:`\theta_t = \theta_N t / T_N` keeps the last at-the-money volatility, again as
:class:`~vollum.SSVISurface` does, while :math:`\psi_t = \psi_N` and
:math:`\rho_t = \rho_N` are held (their section 5.3). Forwards and discount factors are
interpolated linearly in :math:`\ln F` and :math:`\ln D`.

References:
    Hendriks, S. and Martini, C. (2019). The extended SSVI volatility surface. *Journal
    of Computational Finance*, 22(5), 25–39. https://doi.org/10.21314/JCF.2019.365

    Corbetta, J., Cohort, P., Laachir, I. and Martini, C. (2019). Robust calibration and
    arbitrage-free interpolation of SSVI slices. *Decisions in Economics and Finance*,
    42(2), 665–677. https://doi.org/10.1007/s10203-019-00249-8

    Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces.
    *Quantitative Finance*, 14(1), 59–71. https://doi.org/10.1080/14697688.2013.819986
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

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
from vollum._typing import ArrayLike, FloatArray, as_float_array, read_only
from vollum.arbitrage import CalendarReport, SurfaceReport, calendar_pair
from vollum.density import Density, default_strikes, density_from_smile
from vollum.ssvi import _linear
from vollum.svi import NaturalSVI, RawSVI, WeightPreset, quote_weights

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vollum.iv import ImpliedVols

__all__ = ["ESSVISlice", "ESSVISurface", "fit_essvi"]

_BOUND_SLACK = 1e-12
"""Relative slack allowed when checking a slice against a no-arbitrage bound."""

_PSI_MARGIN = 1e-9
r"""The fit keeps :math:`\psi(1+|\rho|)` this far, relatively, below 4, the strict bound."""

_RHO_LIMIT = 1.0 - 1e-6
r"""Largest :math:`|\rho|` the fit tries."""

_MIN_QUOTES_PER_EXPIRY = 3
_RHO_STARTS = (-0.7, -0.35, 0.0, 0.35)
_SHARE_STARTS = (0.25, 0.6, 0.95)
_STARTS = 4
_BISECTIONS = 80


# --------------------------------------------------------------------------------------
# One slice
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ESSVISlice:
    r"""One eSSVI slice: an SSVI smile with its own skew.

    Attributes:
        theta: At-the-money total variance :math:`\theta > 0`, in annualized variance
            times years.
        rho: Skew of this slice, strictly between -1 and 1.
        psi: :math:`\psi = \theta\,\varphi(\theta) > 0` for this slice, in the same
            units as ``theta``; it sets the at-the-money slope of total variance,
            :math:`\partial_k w(0) = \rho\psi`.

    Examples:
        >>> import vollum as vl
        >>> piece = vl.ESSVISlice(theta=0.04, rho=-0.6, psi=0.2)
        >>> float(piece.total_variance(0.0))
        0.04
        >>> piece.free_of_butterfly_arbitrage
        True
    """

    theta: float
    rho: float
    psi: float

    def __post_init__(self) -> None:
        for name in ("theta", "rho", "psi"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"ESSVISlice {name} must be finite, not {value}.")
            object.__setattr__(self, name, value)
        if self.theta <= 0.0:
            raise ValueError(f"ESSVISlice theta must be positive; got {self.theta}.")
        if not -1.0 < self.rho < 1.0:
            raise ValueError(f"ESSVISlice rho must be strictly between -1 and 1; got {self.rho}.")
        if self.psi <= 0.0:
            raise ValueError(f"ESSVISlice psi must be positive; got {self.psi}.")

    def total_variance(self, log_moneyness: ArrayLike) -> FloatArray:
        r"""Total implied variance :math:`w(k)` at log-moneyness :math:`k = \ln(K/F)`."""
        return self.derivatives(log_moneyness)[0]

    def derivatives(self, log_moneyness: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
        r"""Total variance and its first two derivatives in :math:`k`, :math:`(w, w', w'')`."""
        k = as_float_array(log_moneyness)
        theta, rho, psi = self.theta, self.rho, self.psi
        phi = psi / theta
        x = phi * k + rho
        root = np.sqrt(x * x + 1.0 - rho * rho)
        w = 0.5 * theta * (1.0 + rho * phi * k + root)
        dw = 0.5 * psi * (rho + x / root)
        d2w = 0.5 * psi * phi * (1.0 - rho * rho) / root**3
        return np.asarray(w), np.asarray(dw), np.asarray(d2w)

    def smile(self) -> RawSVI:
        r"""The slice as raw SVI.

        By Gatheral and Jacquier's lemma 3.1 with :math:`\varphi = \psi/\theta`,
        :math:`a = \tfrac{\theta}{2}(1-\rho^2)`, :math:`b = \tfrac{\psi}{2}`,
        :math:`m = -\rho\theta/\psi` and :math:`\sigma = \theta\sqrt{1-\rho^2}/\psi`.
        """
        return NaturalSVI(
            delta=0.0, mu=0.0, rho=self.rho, omega=self.theta, zeta=self.psi / self.theta
        ).to_raw()

    @property
    def free_of_butterfly_arbitrage(self) -> bool:
        r"""Whether :math:`\psi < 4/(1+|\rho|)` and :math:`\psi \le 2\sqrt{\theta/(1+|\rho|)}`.

        Gatheral and Jacquier's (2014) theorem 4.2, written in :math:`\psi`. The first
        bound is strict in the theorem and is checked with a relative slack of
        ``1e-12`` for rounding, as the second is.
        """
        s = 1.0 + abs(self.rho)
        slack = 1.0 + _BOUND_SLACK
        return self.psi * s < 4.0 * slack and self.psi**2 * s <= 4.0 * self.theta * slack

    def free_of_calendar_arbitrage_before(self, later: ESSVISlice) -> bool:
        r"""Whether ``later`` lies on or above this slice everywhere, by the conditions.

        Hendriks and Martini's (2019) proposition 3.5: :math:`\theta_2 \ge \theta_1`, both
        wing slopes :math:`\psi(1 \pm \rho)` not falling, and either :math:`\psi_2/\theta_2
        \le \psi_1/\theta_1` or :math:`(\rho_1 - c\rho_2)^2 \le (p - 1)(c^2/p - 1)` with
        :math:`p = \theta_2/\theta_1` and :math:`c = \psi_2/\psi_1`. Each is checked with a
        relative slack of ``1e-12`` for rounding. The conditions are sufficient, so a
        pair that fails them may still not cross; :func:`vollum.check_calendar`'s scan in
        :meth:`ESSVISurface.check_arbitrage` looks for an actual crossing.
        """
        slack = _BOUND_SLACK
        if later.theta < self.theta * (1.0 - slack):
            return False
        for sign in (1.0, -1.0):
            if later.psi * (1.0 + sign * later.rho) < self.psi * (1.0 + sign * self.rho) * (
                1.0 - slack
            ):
                return False
        if later.psi * self.theta <= self.psi * later.theta * (1.0 + slack):
            return True
        p = later.theta / self.theta
        c = later.psi / self.psi
        return (self.rho - c * later.rho) ** 2 <= (p - 1.0) * (c * c / p - 1.0) + slack

    def to_dict(self) -> dict[str, float]:
        """The slice as a dictionary, ready for JSON."""
        return {"theta": self.theta, "rho": self.rho, "psi": self.psi}

    @classmethod
    def from_dict(cls, params: dict[str, float]) -> ESSVISlice:
        """Rebuild a slice from :meth:`to_dict` output."""
        return cls(theta=params["theta"], rho=params["rho"], psi=params["psi"])


# --------------------------------------------------------------------------------------
# A surface of slices
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, repr=False)
class ESSVISurface:
    r"""An eSSVI surface: one :class:`ESSVISlice` per expiry, joined without arbitrage.

    Made by :func:`fit_essvi`, or by hand. The arrays have one entry per expiry and are
    read-only. See the module notes for how the surface runs between and beyond the
    expiries.

    Attributes:
        valuation: When the quotes were taken.
        expiry: The expiries, earliest first.
        forward: Forward to each expiry.
        discount: Discount factor to each expiry.
        slices: One :class:`ESSVISlice` per expiry, in the same order.
        n_quotes: Quotes the fit used.
        rmse: Root-mean-square error of the fitted implied volatility against the
            quotes' mid vols, in volatility units (0.01 is one vol point).
        max_error: Largest absolute error, in the same units.
    """

    valuation: np.datetime64
    expiry: DatetimeArray
    forward: FloatArray
    discount: FloatArray
    slices: tuple[ESSVISlice, ...]
    n_quotes: int = 0
    rmse: float = math.nan
    max_error: float = math.nan

    def __post_init__(self) -> None:
        object.__setattr__(self, "valuation", as_datetime(self.valuation))
        object.__setattr__(self, "expiry", read_only(as_datetime_array(self.expiry)))
        for name in ("forward", "discount"):
            object.__setattr__(self, name, read_only(as_float_array(getattr(self, name)).ravel()))
        object.__setattr__(self, "slices", tuple(self.slices))
        n = self.expiry.size
        if n == 0 or not self.forward.size == self.discount.size == len(self.slices) == n:
            raise ValueError("expiry, forward, discount and slices need one entry per expiry.")
        if not all(isinstance(s, ESSVISlice) for s in self.slices):
            raise TypeError("slices must be ESSVISlice objects.")
        if np.any(np.diff(self.expiry.astype(np.int64)) <= 0):
            raise ValueError("expiry must be strictly increasing.")
        if not np.all(self.time > 0.0):
            raise ValueError("Every expiry must be after the valuation time.")
        for name in ("forward", "discount"):
            values = getattr(self, name)
            if not np.all(np.isfinite(values) & (values > 0.0)):
                raise ValueError(f"{name} must be positive and finite at every expiry.")

    # ------------------------------------------------------------------ term structure

    @property
    def time(self) -> FloatArray:
        """Year fraction to each expiry, ACT/365 Fixed."""
        return year_fraction(self.valuation, self.expiry)

    @property
    def theta(self) -> FloatArray:
        r"""At-the-money total variance :math:`\theta` of each slice."""
        return np.array([s.theta for s in self.slices], dtype=np.float64)

    @property
    def rho(self) -> FloatArray:
        r"""Skew :math:`\rho` of each slice."""
        return np.array([s.rho for s in self.slices], dtype=np.float64)

    @property
    def psi(self) -> FloatArray:
        r""":math:`\psi` of each slice."""
        return np.array([s.psi for s in self.slices], dtype=np.float64)

    @property
    def atm_vol(self) -> FloatArray:
        r"""At-the-money implied volatility at each expiry, :math:`\sqrt{\theta/T}`."""
        return np.asarray(np.sqrt(self.theta / self.time), dtype=np.float64)

    def at(
        self, expiry: ArrayLike | DateLike
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        r"""Forward, discount factor, :math:`\theta`, :math:`\rho` and :math:`\psi` at any expiry.

        See the module notes for the rules between and beyond the fitted expiries.

        Args:
            expiry: One expiry or an array of them.

        Returns:
            ``(forward, discount, theta, rho, psi)``, arrays of the shape of ``expiry``.
            NaN for an expiry at or before the valuation time.
        """
        return self._at_time(self._times(expiry))

    def _times(self, expiry: ArrayLike | DateLike) -> FloatArray:
        shape = np.shape(np.asarray(expiry, dtype=object))
        when = as_datetime_array(expiry)
        return year_fraction(self.valuation, when).reshape(shape)

    def _at_time(
        self, t: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        nodes = self.time
        theta_n, rho_n, psi_n = self.theta, self.rho, self.psi
        lever = rho_n * psi_n
        with np.errstate(divide="ignore", invalid="ignore"):
            valid = t > 0.0
            theta = np.interp(t, nodes, theta_n)
            psi = np.interp(t, nodes, psi_n)
            p = np.interp(t, nodes, lever)
            before = t < nodes[0]
            share = t / nodes[0]
            theta = np.where(before, theta_n[0] * share, theta)
            psi = np.where(before, psi_n[0] * share, psi)
            p = np.where(before, lever[0] * share, p)
            theta = np.where(t > nodes[-1], theta_n[-1] * t / nodes[-1], theta)
            rho = np.where(psi > 0.0, p / psi, rho_n[0])
            log_f = _linear(t, nodes, np.log(self.forward))
            log_d = _linear(t, np.concatenate([[0.0], nodes]), np.log(np.r_[1.0, self.discount]))
        nan = np.nan

        def keep(values: FloatArray) -> FloatArray:
            return np.asarray(np.where(valid, values, nan), dtype=np.float64)

        return keep(np.exp(log_f)), keep(np.exp(log_d)), keep(theta), keep(rho), keep(psi)

    def slice(self, expiry: DateLike) -> ESSVISlice:
        """The slice at one expiry, fitted or interpolated.

        Raises:
            ValueError: if the expiry is not after the valuation time.
        """
        _, _, theta, rho, psi = (float(v) for v in self.at(expiry))
        if not theta > 0.0:
            raise ValueError(f"The expiry {iso(as_datetime(expiry))} is not after valuation.")
        return ESSVISlice(theta=theta, rho=rho, psi=psi)

    # ------------------------------------------------------------------ evaluation

    def total_variance(self, strike: ArrayLike, expiry: ArrayLike | DateLike) -> FloatArray:
        """Total implied variance, broadcasting strikes against expiries.

        Examples:
            >>> import vollum as vl
            >>> surface = vl.ESSVISurface(
            ...     valuation="2027-01-15",
            ...     expiry=["2027-04-16", "2028-01-15"],
            ...     forward=[4850.0, 4930.0],
            ...     discount=[0.99, 0.96],
            ...     slices=(
            ...         vl.ESSVISlice(theta=0.0081, rho=-0.7, psi=0.08),
            ...         vl.ESSVISlice(theta=0.0361, rho=-0.5, psi=0.16),
            ...     ),
            ... )
            >>> round(float(surface.vol(4930.0, "2028-01-15")), 12)  # a year out, at the money
            0.19
        """
        f, _, theta, rho, psi = self.at(expiry)
        k = np.log(as_float_array(strike) / f)
        k, theta, rho, psi = np.broadcast_arrays(k, theta, rho, psi)
        with np.errstate(invalid="ignore", divide="ignore"):
            x = psi / theta * k + rho
            root = np.sqrt(x * x + 1.0 - rho * rho)
            w = 0.5 * (theta + rho * psi * k + theta * root)
        return np.asarray(w, dtype=np.float64)

    def vol(self, strike: ArrayLike, expiry: ArrayLike | DateLike) -> FloatArray:
        """Implied volatility, broadcasting strikes against expiries."""
        w = self.total_variance(strike, expiry)
        t = self._times(expiry)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.asarray(np.sqrt(w / t), dtype=np.float64)

    def smile(self, expiry: DateLike) -> RawSVI:
        """The smile at one expiry, as raw SVI in log-moneyness ``ln(K / F)``.

        Raises:
            ValueError: if the expiry is not after the valuation time.
        """
        return self.slice(expiry).smile()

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
        piece = self.slice(when)
        f, d = (float(v) for v in self.at(when)[:2])
        derivatives = piece.derivatives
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

        Each slice is checked with Durrleman's condition, as
        :meth:`~vollum.RawSVI.check_arbitrage` does, and each pair of consecutive slices
        with :func:`vollum.check_calendar`'s scan. ``conditions_ok`` in the report says
        whether every slice meets the butterfly bounds and every consecutive pair the
        calendar conditions of the module notes, which then cover every interpolated
        expiry as well. Surfaces from :func:`fit_essvi` always do.

        Args:
            tolerance: How far below zero Durrleman's :math:`g` or a calendar gap may go
                and still count as zero, to allow for rounding.

        Returns:
            A :class:`~vollum.SurfaceReport`.
        """
        if not tolerance >= 0.0:
            raise ValueError(f"tolerance must not be negative; got {tolerance}.")
        smiles = [s.smile() for s in self.slices]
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
        conditions = all(s.free_of_butterfly_arbitrage for s in self.slices) and all(
            a.free_of_calendar_arbitrage_before(b)
            for a, b in zip(self.slices[:-1], self.slices[1:], strict=True)
        )
        return SurfaceReport(
            ok=calendar.ok and all(r.ok for r in butterfly),
            expiry=self.expiry,
            butterfly=butterfly,
            calendar=calendar,
            conditions_ok=conditions,
        )

    # ------------------------------------------------------------------ IO

    def to_dict(self) -> dict[str, Any]:
        """The surface as plain Python types, ready for JSON. Dates are ISO 8601."""
        return {
            "valuation": iso(self.valuation),
            "expiry": [iso(e) for e in self.expiry],
            "forward": self.forward.tolist(),
            "discount": self.discount.tolist(),
            "slices": [s.to_dict() for s in self.slices],
            "n_quotes": self.n_quotes,
            "rmse": self.rmse,
            "max_error": self.max_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ESSVISurface:
        """Rebuild a surface from :meth:`to_dict` output."""
        return cls(
            valuation=data["valuation"],
            expiry=np.array(data["expiry"], dtype="datetime64[s]"),
            forward=np.array(data["forward"], dtype=np.float64),
            discount=np.array(data["discount"], dtype=np.float64),
            slices=tuple(ESSVISlice.from_dict(s) for s in data["slices"]),
            n_quotes=int(data["n_quotes"]),
            rmse=float(data["rmse"]),
            max_error=float(data["max_error"]),
        )

    def __repr__(self) -> str:
        n = self.expiry.size
        span = iso(self.expiry[0]) if n == 1 else f"{iso(self.expiry[0])} to {iso(self.expiry[-1])}"
        rho = self.rho
        return (
            f"ESSVISurface({n} {'expiry' if n == 1 else 'expiries'}, {span}; "
            f"rho {rho[0]:.3g} to {rho[-1]:.3g}; {self.n_quotes} quotes, rmse {self.rmse:.3g})"
        )

    def __str__(self) -> str:
        lines = [
            f"eSSVI surface, {self.expiry.size} slices.",
            (
                f"Fitted to {self.n_quotes} quotes; rmse {100 * self.rmse:.2f} vol points, "
                f"worst {100 * self.max_error:.2f}."
            ),
            "",
            (
                f"{'expiry':<10}  {'years':>6}  {'forward':>10}  {'ATM vol':>7}  "
                f"{'rho':>6}  {'psi':>7}"
            ),
        ]
        for e, t, f, v, s in zip(
            self.expiry, self.time, self.forward, self.atm_vol, self.slices, strict=True
        ):
            lines.append(
                f"{iso(e):<10}  {t:>6.3f}  {f:>10.2f}  {100 * v:>6.2f}%  {s.rho:>6.3f}  "
                f"{s.psi:>7.4f}"
            )
        return "\n".join(lines)


# --------------------------------------------------------------------------------------
# The fit
# --------------------------------------------------------------------------------------


def fit_essvi(
    vols: ImpliedVols,
    *,
    expiries: Sequence[DateLike] | None = None,
    weights: ArrayLike | WeightPreset | None = None,
) -> ESSVISurface:
    r"""Fit eSSVI one slice at a time, earliest first, inside the no-arbitrage conditions.

    Each slice's :math:`(\theta, \rho, \psi)` minimizes the weighted sum of squared
    implied-volatility errors at its expiry by :func:`scipy.optimize.least_squares`, over
    a parameterization in which every reachable slice meets Gatheral and Jacquier's
    butterfly bounds and Hendriks and Martini's calendar conditions against the slice
    fitted before it (see the module notes). A few starting points over :math:`\rho` and
    the position of :math:`\psi` between its bounds are tried, and the best kept.

    Args:
        vols: Implied vols from :func:`vollum.implied_vol`. Quotes with no mid vol are
            left out.
        expiries: Which expiries to fit. By default, all of them.
        weights: Relative importance of each quote, aligned with ``vols`` (one entry per
            quote across all expiries), or one of ``"equal"``, ``"vega"`` or ``"spread"``
            from :func:`~vollum.quote_weights`. ``None`` (the default) weights all quotes
            equally in implied volatility. A quote whose weight is ``NaN``, zero or
            infinite is left out of the fit.

    Returns:
        An :class:`ESSVISurface`, free of static arbitrage by construction, with ``rmse``
        and ``max_error`` in volatility units (0.01 is one vol point).

    Raises:
        ValueError: if an expiry has fewer than three usable quotes, or is not after
            the valuation time, or a ``weights`` preset is unknown or the weights do not
            line up with ``vols``.

    References:
        Corbetta, J., Cohort, P., Laachir, I. and Martini, C. (2019). Robust calibration
        and arbitrage-free interpolation of SSVI slices. *Decisions in Economics and
        Finance*, 42(2), 665–677. https://doi.org/10.1007/s10203-019-00249-8

    Examples:
        >>> import datetime as dt
        >>> import vollum as vl
        >>> from vollum.data import sample_chain
        >>> chain = sample_chain().clean(max_age=dt.timedelta(minutes=15))
        >>> surface = vl.fit_essvi(vl.implied_vol(chain, vl.forwards(chain)))
        >>> surface.check_arbitrage().ok
        True
    """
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
    times = year_fraction(vols.valuation, chosen)
    if np.any(times <= 0.0):
        bad = ", ".join(iso(e) for e in chosen[times <= 0.0])
        raise ValueError(f"These expiries are not after the valuation time: {bad}.")
    k_all = vols.log_moneyness
    with np.errstate(invalid="ignore"):
        usable = (
            np.isfinite(k_all)
            & np.isfinite(vols.vol)
            & (vols.vol > 0.0)
            & np.isfinite(user)
            & (user > 0.0)
        )
    masks = [usable & (vols.expiry == when) for when in chosen]
    short = [
        iso(when)
        for when, mask in zip(chosen, masks, strict=True)
        if np.count_nonzero(mask) < _MIN_QUOTES_PER_EXPIRY
    ]
    if short:
        raise ValueError(
            f"eSSVI needs at least {_MIN_QUOTES_PER_EXPIRY} usable quotes at each expiry; "
            f"{', '.join(short)} {'has' if len(short) == 1 else 'have'} fewer. Pass "
            "expiries= to leave them out."
        )
    slices: list[ESSVISlice] = []
    errors: list[FloatArray] = []
    previous: ESSVISlice | None = None
    for mask, t in zip(masks, times, strict=True):
        k, vol, weight = k_all[mask], vols.vol[mask], user[mask]
        piece = _fit_slice(k, vol, np.sqrt(weight / weight.mean()), float(t), previous)
        slices.append(piece)
        errors.append(np.sqrt(piece.total_variance(k) / t) - vol)
        previous = piece
    error = np.concatenate(errors)
    first = np.array([np.flatnonzero(vols.expiry == e)[0] for e in chosen])
    return ESSVISurface(
        valuation=vols.valuation,
        expiry=chosen,
        forward=vols.forward[first],
        discount=vols.discount[first],
        slices=tuple(slices),
        n_quotes=int(error.size),
        rmse=float(np.sqrt(np.mean(error * error))),
        max_error=float(np.max(np.abs(error))),
    )


@dataclass(frozen=True, slots=True)
class _Bounds:
    """What the slice before allows: ``theta``, ``psi`` and ``rho * psi`` at least."""

    theta: float
    psi: float
    lever: float
    rho_lo: float
    rho_hi: float

    def psi_floor(self, rho: float) -> float:
        r"""Least :math:`\psi` with both wing slopes at least those of the slice before."""
        if self.psi == 0.0:
            return 0.0
        return max((self.psi + self.lever) / (1.0 + rho), (self.psi - self.lever) / (1.0 - rho))

    def theta_floor(self, rho: float) -> float:
        r"""Least :math:`\theta` at which every upper bound on :math:`\psi` admits ``psi_floor``.

        The second butterfly bound needs :math:`\theta \ge \psi^2(1+|\rho|)/4`, and
        :math:`\psi/\theta` not rising needs :math:`\theta \ge \theta_1\psi/\psi_1`.
        """
        floor = self.psi_floor(rho)
        least = max(self.theta, 0.25 * floor * floor * (1.0 + abs(rho)))
        if self.psi > 0.0:
            least = max(least, self.theta * floor / self.psi)
        return least

    def psi_ceiling(self, rho: float, theta: float) -> float:
        r"""Largest :math:`\psi` the butterfly bounds and :math:`\psi/\theta` not rising allow."""
        s = 1.0 + abs(rho)
        ceiling = min(4.0 * (1.0 - _PSI_MARGIN) / s, 2.0 * math.sqrt(theta / s))
        if self.psi > 0.0:
            ceiling = min(ceiling, self.psi * theta / self.theta)
        return ceiling

    def slice_at(self, z: FloatArray) -> ESSVISlice:
        """The slice for optimizer parameters ``z = [rho, extra theta, share]``."""
        rho = float(np.clip(z[0], self.rho_lo, self.rho_hi))
        floor = self.psi_floor(rho)
        theta = self.theta_floor(rho) + float(z[1])
        ceiling = self.psi_ceiling(rho, theta)
        psi = floor + float(z[2]) * max(ceiling - floor, 0.0)
        return ESSVISlice(theta=theta, rho=rho, psi=max(psi, floor, 1e-300))


def _bounds(previous: ESSVISlice | None) -> _Bounds:
    """The feasible region for the next slice, given the one before."""
    if previous is None:
        return _Bounds(0.0, 0.0, 0.0, -_RHO_LIMIT, _RHO_LIMIT)
    probe = _Bounds(previous.theta, previous.psi, previous.rho * previous.psi, 0.0, 0.0)
    cap = 4.0 * (1.0 - _PSI_MARGIN)

    def fits(rho: float) -> bool:
        return probe.psi_floor(rho) * (1.0 + abs(rho)) <= cap

    def edge(outward: float) -> float:
        # psi_floor(rho) * (1 + |rho|) does not fall as rho moves away from the previous
        # skew, so the feasible skews form an interval around it, found by bisection.
        inside, outside = previous.rho, outward
        if fits(outside):
            return outside
        for _ in range(_BISECTIONS):
            middle = 0.5 * (inside + outside)
            if fits(middle):
                inside = middle
            else:
                outside = middle
        return inside

    return _Bounds(probe.theta, probe.psi, probe.lever, edge(-_RHO_LIMIT), edge(_RHO_LIMIT))


def _fit_slice(
    k: FloatArray, vol: FloatArray, sw: FloatArray, t: float, previous: ESSVISlice | None
) -> ESSVISlice:
    """Least-squares fit of one slice inside the region the slice before allows."""
    region = _bounds(previous)
    order = np.argsort(k)
    atm = float(np.interp(0.0, k[order], (vol * vol * t)[order]))
    least = region.theta if previous is not None else 1e-12 * atm

    def residual(z: FloatArray) -> FloatArray:
        piece = region.slice_at(z)
        return np.asarray(sw * (np.sqrt(piece.total_variance(k) / t) - vol), dtype=np.float64)

    def cost(z: FloatArray) -> float:
        r = residual(z)
        return float(r @ r)

    lower = np.array([region.rho_lo, 0.0 if previous is not None else least, 0.0])
    upper = np.array([region.rho_hi, np.inf, 1.0])
    starts = []
    for rho in _RHO_STARTS:
        r0 = float(np.clip(rho, region.rho_lo, region.rho_hi))
        extra = max(atm - region.theta_floor(r0), lower[1])
        starts += [np.array([r0, extra, share]) for share in _SHARE_STARTS]
    starts.sort(key=cost)
    best_z, best_cost = starts[0], cost(starts[0])
    for start in starts[:_STARTS]:
        found = least_squares(
            residual,
            np.clip(start, lower, upper),
            bounds=(lower, upper),
            method="trf",
            x_scale="jac",
            ftol=1e-15,
            xtol=1e-15,
            gtol=1e-15,
            max_nfev=3_000,
        )
        c = cost(found.x)
        if c < best_cost:
            best_z, best_cost = np.asarray(found.x, dtype=np.float64), c
    return region.slice_at(best_z)
