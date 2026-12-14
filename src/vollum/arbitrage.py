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

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from vollum._typing import ArrayLike, FloatArray, as_float_array

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["ButterflyReport", "durrleman_g"]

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

    ``k_of_u`` maps the coordinate to log-moneyness and must be increasing. Every local
    minimum on the grid is refined with Brent's method, and every sign change of
    ``g + tolerance`` is located with Brent's root finder, so a dip narrower than the
    grid spacing is still found as long as the grid sees the minimum's neighbourhood.
    Ends at the first and last grid point are extended to infinity when the wing on
    that side is too steep, because :math:`g` then stays negative from there on.
    """
    u = np.unique(grid)
    g = g_of_u(u)

    def scalar_g(x: float) -> float:
        return float(g_of_u(np.array([x]))[0])

    # Refine each interior local minimum, then add the refined points to the grid.
    interior = np.flatnonzero((g[1:-1] <= g[:-2]) & (g[1:-1] <= g[2:])) + 1
    refined = []
    for i in interior:
        res = minimize_scalar(
            scalar_g, bounds=(u[i - 1], u[i + 1]), method="bounded", options={"xatol": 1e-12}
        )
        refined.append(float(res.x))
    if refined:
        u = np.unique(np.concatenate([u, refined]))
        g = g_of_u(u)

    i_min = int(np.nanargmin(g))
    level = g + tolerance
    negative = level < 0.0

    def root(lo: float, hi: float) -> float:
        return float(brentq(lambda x: scalar_g(x) + tolerance, lo, hi, xtol=1e-14, rtol=1e-15))

    intervals_u: list[list[float]] = []
    start = 0
    while start < u.size:
        if not negative[start]:
            start += 1
            continue
        end = start
        while end + 1 < u.size and negative[end + 1]:
            end += 1
        lo = -math.inf if start == 0 else root(u[start - 1], u[start])
        hi = math.inf if end == u.size - 1 else root(u[end], u[end + 1])
        intervals_u.append([lo, hi])
        start = end + 1

    left_steep = wing_slopes[0] >= MAX_WING_SLOPE
    right_steep = wing_slopes[1] >= MAX_WING_SLOPE
    intervals: list[tuple[float, float]] = []
    for lo, hi in intervals_u:
        k_lo = -math.inf if lo == -math.inf else float(k_of_u(np.array([lo]))[0])
        k_hi = math.inf if hi == math.inf else float(k_of_u(np.array([hi]))[0])
        intervals.append((k_lo, k_hi))
    # A wing that is too steep, or a grid end that is negative, runs to infinity on
    # that side; a negative end with a gentle wing is closed at the grid's edge.
    if intervals and intervals[0][0] == -math.inf and not left_steep:
        intervals[0] = (float(k_of_u(u[:1])[0]), intervals[0][1])
    if intervals and intervals[-1][1] == math.inf and not right_steep:
        intervals[-1] = (intervals[-1][0], float(k_of_u(u[-1:])[0]))

    density_ok = not intervals
    ok = density_ok and min_total_variance > 0.0 and not (left_steep or right_steep)
    return ButterflyReport(
        ok=ok,
        min_g=float(g[i_min]),
        argmin=float(k_of_u(u[i_min : i_min + 1])[0]),
        intervals=tuple(intervals),
        wing_slopes=wing_slopes,
        min_total_variance=min_total_variance,
        tolerance=tolerance,
        forward=forward,
    )
