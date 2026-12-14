r"""Static arbitrage checks for implied volatility smiles.

A smile is free of butterfly arbitrage when the call prices it implies are convex in
the strike, so that every butterfly spread costs something and the risk-neutral
density is never negative. In total implied variance :math:`w(k)` as a function of
log-moneyness :math:`k = \ln(K/F)`, that density is

.. math::

    p(k) = \frac{g(k)}{\sqrt{2\pi w(k)}}\,\exp\!\left(-\frac{d_-(k)^2}{2}\right),
    \qquad d_\pm(k) = -\frac{k}{\sqrt{w(k)}} \pm \frac{\sqrt{w(k)}}{2},

per unit of :math:`k`, where Durrleman's function is

.. math::

    g(k) = \left(1 - \frac{k\,w'(k)}{2\,w(k)}\right)^2
         - \frac{w'(k)^2}{4}\left(\frac{1}{w(k)} + \frac{1}{4}\right)
         + \frac{w''(k)}{2}.

Gatheral and Jacquier (2014, lemma 2.2) show that a smile is free of butterfly
arbitrage exactly when :math:`w > 0`, :math:`g \ge 0` everywhere, and
:math:`d_+(k) \to -\infty` as :math:`k \to \infty`, which keeps call prices falling to
zero at very high strikes. For smiles whose total variance grows linearly in the wings,
as SVI's does, that last condition holds when both wing slopes are below 2, which is
also the bound of Lee's (2004) moment formula.

A surface is free of calendar spread arbitrage when total variance never falls as the
expiry lengthens at a fixed log-moneyness: :math:`\partial_t w(k, t) \ge 0` for every
:math:`k` (Gatheral and Jacquier, 2014, lemma 2.1, for an underlying that pays
proportional dividends). Then a calendar spread struck at the same moneyness never has
a negative price. :func:`check_calendar` tests this between consecutive expiries.

References:
    Durrleman, V. (2010). From implied to spot volatilities. *Finance and Stochastics*,
    14(2), 157–177. https://doi.org/10.1007/s00780-009-0112-1

    Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces.
    *Quantitative Finance*, 14(1), 59–71. https://doi.org/10.1080/14697688.2013.819986

    Lee, R. W. (2004). The moment formula for implied volatility at extreme strikes.
    *Mathematical Finance*, 14(3), 469–480.
    https://doi.org/10.1111/j.0960-1627.2004.00200.x
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from vollum._dates import DatetimeArray, as_datetime, iso
from vollum._typing import ArrayLike, FloatArray, as_float_array, read_only

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from vollum.svi import RawSVI, SVISmile

__all__ = [
    "ButterflyReport",
    "CalendarPair",
    "CalendarReport",
    "SurfaceReport",
    "check_calendar",
    "durrleman_g",
]

MAX_WING_SLOPE = 2.0
"""Largest slope of total variance in either wing that is free of arbitrage, exclusive."""


def durrleman_g(
    log_moneyness: ArrayLike,
    total_variance: ArrayLike,
    first_derivative: ArrayLike,
    second_derivative: ArrayLike,
) -> FloatArray:
    r"""Durrleman's function :math:`g(k)`, negative where a smile has butterfly arbitrage.

    Works for any smile: pass :math:`w(k)`, :math:`w'(k)` and :math:`w''(k)` at the
    points :math:`k` of interest. :math:`g(k)` is the risk-neutral density at
    :math:`k`, up to a positive factor (see the module notes).

    Args:
        log_moneyness: :math:`k = \ln(K/F)`.
        total_variance: :math:`w(k) = \sigma(k)^2 T`. Must be positive.
        first_derivative: :math:`w'(k)`.
        second_derivative: :math:`w''(k)`.

    Returns:
        :math:`g(k)` as a ``float64`` array of the broadcast shape. NaN where
        :math:`w \le 0`.

    Examples:
        A flat smile has no arbitrage, and :math:`g = 1` everywhere:

        >>> import vollum as vl
        >>> vl.durrleman_g([-0.5, 0.0, 0.5], 0.04, 0.0, 0.0)
        array([1., 1., 1.])
    """
    k, w, dw, d2w = np.broadcast_arrays(
        as_float_array(log_moneyness),
        as_float_array(total_variance),
        as_float_array(first_derivative),
        as_float_array(second_derivative),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        positive = w > 0.0
        w_safe = np.where(positive, w, np.nan)
        first = 1.0 - k * dw / (2.0 * w_safe)
        g = first * first - 0.25 * dw * dw * (1.0 / w_safe + 0.25) + 0.5 * d2w
    return np.asarray(g, dtype=np.float64)


@dataclass(frozen=True, slots=True, repr=False)
class ButterflyReport:
    r"""Whether a smile is free of butterfly arbitrage, and where it is not.

    Attributes:
        ok: ``True`` when the smile has no butterfly arbitrage: positive variance,
            :math:`g \ge -\text{tolerance}` everywhere, and wing slopes below 2.
        min_g: Smallest value of Durrleman's :math:`g` found.
        argmin: Log-moneyness where it was found.
        intervals: Log-moneyness intervals ``(lo, hi)`` where :math:`g` is below
            ``-tolerance``, in increasing order. An end can be infinite when a wing
            is too steep.
        wing_slopes: Slopes ``(left, right)`` of total variance in the far wings.
        min_total_variance: Smallest total variance anywhere on the smile.
        tolerance: How far below zero :math:`g` may go before it counts, to allow for
            rounding.
        forward: The forward, when the smile belongs to an expiry of a chain, so that
            the intervals can be given as strikes too.
    """

    ok: bool
    min_g: float
    argmin: float
    intervals: tuple[tuple[float, float], ...]
    wing_slopes: tuple[float, float]
    min_total_variance: float
    tolerance: float
    forward: float | None = field(default=None)

    @property
    def wings_ok(self) -> bool:
        """Both wing slopes are below 2, so call prices fall to zero at high strikes."""
        return max(self.wing_slopes) < MAX_WING_SLOPE

    @property
    def variance_ok(self) -> bool:
        """Total variance is positive everywhere."""
        return self.min_total_variance > 0.0

    @property
    def density_ok(self) -> bool:
        """Durrleman's :math:`g` stays at or above ``-tolerance``."""
        return not self.intervals

    @property
    def strike_intervals(self) -> tuple[tuple[float, float], ...]:
        """The :attr:`intervals` as strikes, :math:`K = F e^k`.

        Raises:
            ValueError: if the report has no forward.
        """
        if self.forward is None:
            raise ValueError("This report has no forward, so it cannot give strikes.")
        f = self.forward
        return tuple((f * math.exp(lo), f * math.exp(hi)) for lo, hi in self.intervals)

    def to_dict(self) -> dict[str, Any]:
        """The report as plain Python types, ready for JSON.

        Infinite ends of an interval are kept as ``float("inf")``.
        """
        return {
            "ok": self.ok,
            "min_g": self.min_g,
            "argmin": self.argmin,
            "intervals": [list(i) for i in self.intervals],
            "wing_slopes": list(self.wing_slopes),
            "min_total_variance": self.min_total_variance,
            "tolerance": self.tolerance,
            "forward": self.forward,
        }

    def __str__(self) -> str:
        if self.ok:
            left, right = self.wing_slopes
            return (
                f"No butterfly arbitrage: g stays at or above {self.min_g:.4g}, and the "
                f"wing slopes are {left:.4f} and {right:.4f}."
            )
        lines = ["Butterfly arbitrage."]
        if not self.variance_ok:
            lines.append(f"  Total variance falls to {self.min_total_variance:.4g}.")
        if not self.wings_ok:
            left, right = self.wing_slopes
            lines.append(f"  Wing slopes {left:.4f} and {right:.4f}; both must be below 2.")
        if self.intervals:
            lines.append(f"  g falls to {self.min_g:.4g} at k = {self.argmin:.4f}, negative on")
            for i, (lo, hi) in enumerate(self.intervals):
                where = f"    k from {lo:.4f} to {hi:.4f}"
                if self.forward is not None:
                    k_lo, k_hi = self.strike_intervals[i]
                    where += f" (strikes {k_lo:,.2f} to {k_hi:,.2f})"
                lines.append(where)
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"ButterflyReport(ok={self.ok}, min_g={self.min_g:.6g})"


def scan_butterfly(
    g_of_u: Callable[[FloatArray], FloatArray],
    k_of_u: Callable[[FloatArray], FloatArray],
    grid: FloatArray,
    *,
    wing_slopes: tuple[float, float],
    min_total_variance: float,
    forward: float | None,
    tolerance: float,
) -> ButterflyReport:
    """Find where ``g`` is below ``-tolerance`` along a sorted grid of a coordinate ``u``.

    ``k_of_u`` maps the coordinate to log-moneyness and must be increasing. See
    :func:`negative_regions` for how the grid is refined. An interval that reaches an end
    of the grid runs on to infinity when the wing on that side is too steep, because
    :math:`g` then stays negative from there on; otherwise it is closed at the grid's
    edge.
    """
    left_steep = wing_slopes[0] >= MAX_WING_SLOPE
    right_steep = wing_slopes[1] >= MAX_WING_SLOPE
    min_g, argmin, intervals = negative_regions(
        g_of_u,
        k_of_u,
        grid,
        tolerance=tolerance,
        open_left=left_steep,
        open_right=right_steep,
    )
    density_ok = not intervals
    ok = density_ok and min_total_variance > 0.0 and not (left_steep or right_steep)
    return ButterflyReport(
        ok=ok,
        min_g=min_g,
        argmin=argmin,
        intervals=intervals,
        wing_slopes=wing_slopes,
        min_total_variance=min_total_variance,
        tolerance=tolerance,
        forward=forward,
    )


_MAX_REFINED = 32
"""At most this many local minima on a scan's grid are refined, the lowest first."""


def negative_regions(
    f_of_u: Callable[[FloatArray], FloatArray],
    x_of_u: Callable[[FloatArray], FloatArray],
    grid: FloatArray,
    *,
    tolerance: float,
    open_left: bool,
    open_right: bool,
) -> tuple[float, float, tuple[tuple[float, float], ...]]:
    """Where a function of one variable falls below ``-tolerance``, found on a grid.

    Each interior local minimum of ``f`` on the grid (the 32 lowest, if there are more)
    is refined with Brent's method, and every sign change of ``f + tolerance`` is located
    with Brent's root finder, so a dip narrower than the grid spacing is still found as
    long as the grid sees the minimum's neighbourhood. ``x_of_u`` maps the grid coordinate
    to the variable that is reported, and must be increasing.

    Args:
        f_of_u: The function, on the grid coordinate.
        x_of_u: The reported variable as a function of the grid coordinate.
        grid: Points of the grid coordinate, in any order.
        tolerance: How far below zero ``f`` may go and still count as zero.
        open_left: Run an interval that reaches the first grid point on to ``-inf``.
        open_right: Run an interval that reaches the last grid point on to ``+inf``.

    Returns:
        ``(min_f, argmin, intervals)``: the smallest value found, where it was found, and
        the intervals in increasing order.
    """
    u = np.unique(grid)
    f = f_of_u(u)

    def scalar_f(x: float) -> float:
        return float(f_of_u(np.array([x]))[0])

    # Refine each interior local minimum, then add the refined points to the grid. A
    # function that is level to rounding, like the gap between two equal smiles, has a
    # minimum at almost every point, so only the lowest few are refined.
    interior = np.flatnonzero((f[1:-1] < f[:-2]) & (f[1:-1] <= f[2:])) + 1
    if interior.size > _MAX_REFINED:
        interior = np.sort(interior[np.argsort(f[interior], kind="stable")[:_MAX_REFINED]])
    refined = []
    for i in interior:
        res = minimize_scalar(
            scalar_f, bounds=(u[i - 1], u[i + 1]), method="bounded", options={"xatol": 1e-12}
        )
        refined.append(float(res.x))
    if refined:
        u = np.unique(np.concatenate([u, refined]))
        f = f_of_u(u)

    i_min = int(np.nanargmin(f))
    negative = f + tolerance < 0.0

    def root(lo: float, hi: float) -> float:
        return float(brentq(lambda x: scalar_f(x) + tolerance, lo, hi, xtol=1e-14, rtol=1e-15))

    def x_at(v: float) -> float:
        return float(x_of_u(np.array([v]))[0])

    intervals: list[tuple[float, float]] = []
    start = 0
    while start < u.size:
        if not negative[start]:
            start += 1
            continue
        end = start
        while end + 1 < u.size and negative[end + 1]:
            end += 1
        if start == 0:
            lo = -math.inf if open_left else x_at(u[0])
        else:
            lo = x_at(root(u[start - 1], u[start]))
        if end == u.size - 1:
            hi = math.inf if open_right else x_at(u[-1])
        else:
            hi = x_at(root(u[end], u[end + 1]))
        intervals.append((lo, hi))
        start = end + 1
    return float(f[i_min]), x_at(u[i_min]), tuple(intervals)


# --------------------------------------------------------------------------------------
# Calendar spreads
# --------------------------------------------------------------------------------------

_CALENDAR_HALF_WIDTH = 1e4
"""The calendar scan covers log-moneyness within this distance of each vertex."""

_CALENDAR_POINTS = 4_001
_FLAT_SLOPE = 1e-12
"""Wing slopes closer than this are treated as equal when deciding whether a gap that
is negative at the edge of the scan stays negative for ever."""


@dataclass(frozen=True, slots=True, repr=False)
class CalendarPair:
    r"""The calendar check between two consecutive expiries.

    Attributes:
        earlier: The nearer expiry.
        later: The farther expiry.
        ok: ``True`` when the later smile's total variance is at or above the earlier
            one's at every log-moneyness, to within the tolerance.
        min_gap: Smallest value found of :math:`w_{\text{later}}(k) -
            w_{\text{earlier}}(k)`.
        argmin: Log-moneyness where it was found.
        intervals: Log-moneyness intervals ``(lo, hi)`` where the gap is below
            ``-tolerance``, in increasing order. An end is infinite when the later
            smile's wing is flatter than the earlier one's on that side.
    """

    earlier: np.datetime64
    later: np.datetime64
    ok: bool
    min_gap: float
    argmin: float
    intervals: tuple[tuple[float, float], ...]

    def to_dict(self) -> dict[str, Any]:
        """The pair as plain Python types, ready for JSON."""
        return {
            "earlier": iso(self.earlier),
            "later": iso(self.later),
            "ok": self.ok,
            "min_gap": self.min_gap,
            "argmin": self.argmin,
            "intervals": [list(i) for i in self.intervals],
        }

    def __str__(self) -> str:
        head = f"{iso(self.earlier)} to {iso(self.later)}"
        if self.ok:
            return f"{head}: total variance rises by at least {self.min_gap:.4g}."
        spans = " and ".join(_span(lo, hi) for lo, hi in self.intervals)
        if self.intervals[0][0] == -math.inf or self.intervals[-1][1] == math.inf:
            return (
                f"{head}: total variance falls {spans}, and by more the further out the wing goes."
            )
        return (
            f"{head}: total variance falls by up to {-self.min_gap:.4g} "
            f"(at k = {self.argmin:.4f}), {spans}."
        )

    def __repr__(self) -> str:
        return (
            f"CalendarPair({iso(self.earlier)} to {iso(self.later)}, ok={self.ok}, "
            f"min_gap={self.min_gap:.6g})"
        )


def _span(lo: float, hi: float) -> str:
    """Where on the log-moneyness axis a stretch lies, in words."""
    if lo == -math.inf and hi == math.inf:
        return "at every k"
    if lo == -math.inf:
        return f"for every k below {hi:.4f}"
    if hi == math.inf:
        return f"for every k above {lo:.4f}"
    return f"on k from {lo:.4f} to {hi:.4f}"


@dataclass(frozen=True, slots=True, repr=False)
class CalendarReport:
    """Whether a set of smiles is free of calendar spread arbitrage, and where it is not.

    Attributes:
        ok: ``True`` when every pair of consecutive expiries passes.
        pairs: One :class:`CalendarPair` per pair of consecutive expiries, earliest
            first.
        tolerance: How far total variance may fall and still count as level, to allow
            for rounding.
    """

    ok: bool
    pairs: tuple[CalendarPair, ...]
    tolerance: float

    @property
    def failures(self) -> tuple[CalendarPair, ...]:
        """The pairs that fail."""
        return tuple(p for p in self.pairs if not p.ok)

    def to_dict(self) -> dict[str, Any]:
        """The report as plain Python types, ready for JSON."""
        return {
            "ok": self.ok,
            "pairs": [p.to_dict() for p in self.pairs],
            "tolerance": self.tolerance,
        }

    def __str__(self) -> str:
        n = len(self.pairs)
        if self.ok:
            what = "the one pair" if n == 1 else f"all {n} pairs"
            return (
                f"No calendar arbitrage: total variance rises with the expiry at every "
                f"strike, across {what} of consecutive expiries."
            )
        bad = self.failures
        lines = [f"Calendar arbitrage between {len(bad)} of {n} pairs of expiries."]
        lines += [f"  {p}" for p in bad]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"CalendarReport(ok={self.ok}, {len(self.failures)} of {len(self.pairs)} fail)"


def calendar_pair(
    earlier: RawSVI,
    later: RawSVI,
    *,
    expiries: tuple[np.datetime64, np.datetime64],
    tolerance: float,
) -> CalendarPair:
    r"""Compare two raw SVI smiles, both in log-moneyness :math:`\ln(K/F_t)`.

    The gap :math:`w_2(k) - w_1(k)` is scanned on the union of each smile's arsinh grid
    around its vertex, reaching :math:`10^4` either side, and refined as in
    :func:`negative_regions`. Far in a wing the gap grows like the difference of the
    wing slopes, so a negative stretch that reaches the edge of the scan runs on to
    infinity when the later wing is no steeper than the earlier one.
    """
    grids = []
    for smile in (earlier, later):
        u_max = math.asinh(_CALENDAR_HALF_WIDTH / smile.sigma)
        u = np.linspace(-u_max, u_max, _CALENDAR_POINTS)
        grids.append(smile.m + smile.sigma * np.sinh(u))
    grid = np.concatenate(grids)

    def gap(k: FloatArray) -> FloatArray:
        return np.asarray(later.total_variance(k) - earlier.total_variance(k), dtype=np.float64)

    def identity(k: FloatArray) -> FloatArray:
        return k

    (left_1, right_1), (left_2, right_2) = earlier.wing_slopes, later.wing_slopes
    min_gap, argmin, intervals = negative_regions(
        gap,
        identity,
        grid,
        tolerance=tolerance,
        open_left=left_2 - left_1 <= _FLAT_SLOPE,
        open_right=right_2 - right_1 <= _FLAT_SLOPE,
    )
    return CalendarPair(
        earlier=expiries[0],
        later=expiries[1],
        ok=not intervals,
        min_gap=min_gap,
        argmin=argmin,
        intervals=intervals,
    )


def check_calendar(smiles: Sequence[SVISmile], *, tolerance: float = 1e-10) -> CalendarReport:
    r"""Check raw SVI fits to several expiries for calendar spread arbitrage.

    Total variance must not fall from one expiry to the next at any log-moneyness
    :math:`k = \ln(K/F_t)`, measured against each expiry's own forward. Each pair of
    consecutive expiries is scanned on a grid reaching :math:`10^4` in :math:`k` from
    each vertex, and every dip and crossing is refined with Brent's method, so the
    report gives the exact stretches of moneyness where the later smile sits below the
    earlier one.

    Args:
        smiles: Fits from :func:`vollum.fit_svi`, one per expiry, in any order.
        tolerance: How far total variance may fall and still count as level.

    Returns:
        A :class:`CalendarReport`.

    Raises:
        ValueError: if fewer than two smiles are given, or two share an expiry.

    Examples:
        Two smiles that cross: the later one has a lower floor but steeper wings, so
        it dips below the earlier one near the money.

        >>> import numpy as np
        >>> import vollum as vl
        >>> def smile(expiry, a, b):
        ...     return vl.SVISmile(
        ...         expiry=np.datetime64(expiry),
        ...         time=0.25,  # not used by the check
        ...         forward=100.0,
        ...         discount=1.0,
        ...         params=vl.RawSVI(a=a, b=b, rho=-0.4, m=0.0, sigma=0.2),
        ...         n_quotes=0,
        ...         rmse=0.0,
        ...         max_error=0.0,
        ...     )
        >>> report = vl.check_calendar(
        ...     [smile("2027-03-19", a=0.020, b=0.10), smile("2027-06-18", a=0.005, b=0.15)]
        ... )
        >>> report.ok
        False
        >>> pair = report.pairs[0]
        >>> round(pair.min_gap, 6), round(pair.argmin, 4)
        (-0.005835, 0.0873)
        >>> [(round(lo, 4), round(hi, 4)) for lo, hi in pair.intervals]
        [(-0.1399, 0.4256)]
    """
    if not tolerance >= 0.0:
        raise ValueError(f"tolerance must not be negative; got {tolerance}.")
    ordered = sorted(smiles, key=lambda s: as_datetime(s.expiry))
    if len(ordered) < 2:
        raise ValueError("A calendar check needs smiles for at least two expiries.")
    pairs = []
    for first, second in itertools.pairwise(ordered):
        if first.expiry == second.expiry:
            raise ValueError(f"Two smiles share the expiry {iso(first.expiry)}.")
        pairs.append(
            calendar_pair(
                first.params,
                second.params,
                expiries=(first.expiry, second.expiry),
                tolerance=tolerance,
            )
        )
    return CalendarReport(ok=all(p.ok for p in pairs), pairs=tuple(pairs), tolerance=tolerance)


# --------------------------------------------------------------------------------------
# Whole surfaces
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, repr=False)
class SurfaceReport:
    """Static arbitrage across a fitted surface: butterflies, calendars, and the theory.

    Made by :meth:`vollum.SSVISurface.check_arbitrage`.

    Attributes:
        ok: ``True`` when no butterfly arbitrage is found at any fitted expiry and no
            calendar arbitrage between consecutive ones.
        expiry: The fitted expiries, earliest first.
        butterfly: One :class:`ButterflyReport` per expiry, in the same order.
        calendar: The :class:`CalendarReport` between consecutive expiries.
        conditions_ok: ``True`` when the surface's parameters meet Gatheral and
            Jacquier's (2014) sufficient conditions for no static arbitrage at all, so
            that every expiry in between the fitted ones is covered too, not only the
            ones checked here.
    """

    ok: bool
    expiry: DatetimeArray
    butterfly: tuple[ButterflyReport, ...]
    calendar: CalendarReport
    conditions_ok: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "expiry", read_only(np.asarray(self.expiry)))

    @property
    def butterfly_ok(self) -> bool:
        """No butterfly arbitrage at any fitted expiry."""
        return all(r.ok for r in self.butterfly)

    @property
    def calendar_ok(self) -> bool:
        """No calendar arbitrage between consecutive fitted expiries."""
        return self.calendar.ok

    def to_dict(self) -> dict[str, Any]:
        """The report as plain Python types, ready for JSON."""
        return {
            "ok": self.ok,
            "expiry": [iso(e) for e in self.expiry],
            "butterfly": [r.to_dict() for r in self.butterfly],
            "calendar": self.calendar.to_dict(),
            "conditions_ok": self.conditions_ok,
        }

    def __str__(self) -> str:
        n = self.expiry.size
        if self.ok:
            lines = [
                (
                    f"No static arbitrage at the {n} fitted expiries: every smile passes "
                    "Durrleman's condition, and total variance rises with the expiry at "
                    "every strike."
                )
            ]
        else:
            lines = ["Static arbitrage."]
            for when, report in zip(self.expiry, self.butterfly, strict=True):
                if not report.ok:
                    detail = str(report).replace("\n", "\n  ")
                    lines.append(f"  {iso(when)}: {detail}")
            lines += [f"  {p}" for p in self.calendar.failures]
        if self.conditions_ok:
            lines.append(
                "The parameters meet Gatheral and Jacquier's conditions, so expiries in "
                "between are free of static arbitrage too."
            )
        else:
            lines.append(
                "The parameters do not meet Gatheral and Jacquier's conditions, so only "
                "the fitted expiries are covered."
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"SurfaceReport(ok={self.ok}, butterfly_ok={self.butterfly_ok}, "
            f"calendar_ok={self.calendar_ok}, conditions_ok={self.conditions_ok})"
        )
