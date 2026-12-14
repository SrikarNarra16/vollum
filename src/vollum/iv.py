r"""Implied volatility, vectorized over a whole option chain.

The inversion follows Jäckel's "Let's Be Rational" (2015): the price is reduced to an
out-of-the-money normalized price, an initial guess comes from one of four rational
cubic interpolations of the normalized Black function, and Householder's third-order
method refines it on a transformed objective chosen so that the iteration is close to
linear in each region. Two iterations reach the accuracy the input allows.

Vollum adds two things around that core. The whole procedure runs on NumPy arrays, so
a chain of ten thousand options is one call. Any entry whose Householder iterations do
not settle is finished by bisection on a bracket that always contains the root, so an
answer is never silently wrong.

References:
    Jäckel, P. (2015). Let's be rational. *Wilmott*, 2015(75), 40–53.
    https://doi.org/10.1002/wilm.10395

    Delbourgo, R. and Gregory, J. A. (1985). Shape preserving piecewise rational
    interpolation. *SIAM Journal on Scientific and Statistical Computing*, 6(4),
    967–976. https://doi.org/10.1137/0906065
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import narwhals as nw
import numpy as np
from scipy.special import ndtr, ndtri

from vollum._dates import DateLike, DatetimeArray, as_datetime, iso, year_fraction
from vollum._normalized import (
    DBL_EPSILON,
    DBL_MAX,
    DBL_MIN,
    ONE_OVER_SQRT_TWO_PI,
    SQRT_PI_OVER_TWO,
    _normalized_black_otm,
    normalized_intrinsic,
    normalized_vega,
)
from vollum._typing import (
    ArrayLike,
    BoolArray,
    FloatArray,
    IntArray,
    OptionKind,
    as_float_array,
    option_sign,
    read_only,
)

if TYPE_CHECKING:
    from vollum.chain import Backend, OptionChain
    from vollum.forward import ForwardCurve

__all__ = [
    "ImpliedVolError",
    "ImpliedVols",
    "implied_vol",
    "implied_vol_black76",
    "implied_vol_black_scholes",
    "normalized_implied_vol",
]

OnError = Literal["nan", "raise"]

_SQRT_DBL_MAX = math.sqrt(DBL_MAX)
_SQRT_THREE = math.sqrt(3.0)
_SQRT_ONE_OVER_THREE = 1.0 / _SQRT_THREE
_TWO_PI = 2.0 * math.pi
_PI_OVER_SIX = math.pi / 6.0
_TWO_PI_OVER_SQRT_TWENTY_SEVEN = _TWO_PI / math.sqrt(27.0)
_MIN_RC_PARAMETER = -(1.0 - math.sqrt(DBL_EPSILON))
_MAX_RC_PARAMETER = 2.0 / (DBL_EPSILON * DBL_EPSILON)

_PLAIN, _LOWER, _UPPER = 0, 1, 2
_RELATIVE_TOLERANCE = 1e-12
"""Largest error in ``s``, relative, that the result may carry beyond input rounding."""

_ROUNDING_ALLOWANCE = 64.0
"""Error in the normalized price, in units of its rounding, that a solution may leave."""

_BISECTION_LIMIT = 2_200


class ImpliedVolError(ValueError):
    """Raised by the implied vol functions with ``on_error="raise"``."""


# --------------------------------------------------------------------------------------
# Public functions
# --------------------------------------------------------------------------------------


def implied_vol_black76(
    price: ArrayLike,
    forward: ArrayLike,
    strike: ArrayLike,
    expiry: ArrayLike,
    *,
    discount: ArrayLike = 1.0,
    kind: OptionKind = "call",
    on_error: OnError = "nan",
    max_iterations: int = 2,
) -> FloatArray:
    r"""Black-76 implied volatility from discounted option prices.

    Inverts :math:`V = D\,[\theta F\Phi(\theta d_1) - \theta K\Phi(\theta d_2)]` for
    :math:`\sigma`, element by element, broadcasting over all arguments.

    Args:
        price: Discounted option prices.
        forward: Forward prices of the underlying for each expiry.
        strike: Strikes.
        expiry: Year fractions to expiry. Must be positive.
        discount: Discount factors to expiry, :math:`D = e^{-rT}`.
        kind: ``"call"`` or ``"put"``, or an array of them, or of ``+1`` and ``-1``.
        on_error: ``"nan"`` (default) returns NaN where a price has no implied
            volatility. ``"raise"`` raises :class:`ImpliedVolError` that says how
            many entries failed and why.
        max_iterations: Householder iterations after the rational guess. Jäckel shows
            two are enough; entries that have not settled are finished by bisection.

    Returns:
        Implied volatilities as a ``float64`` array of the broadcast shape (0-d for
        scalar inputs). A price equal to intrinsic value gives 0.

    Examples:
        >>> from vollum import black76_price, implied_vol_black76
        >>> price = black76_price(100.0, 110.0, 0.5, 0.25, discount=0.98)
        >>> float(implied_vol_black76(price, 100.0, 110.0, 0.5, discount=0.98))
        0.25
    """
    p, f, k, t, d, theta = np.broadcast_arrays(
        as_float_array(price),
        as_float_array(forward),
        as_float_array(strike),
        as_float_array(expiry),
        as_float_array(discount),
        option_sign(kind),
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        undiscounted = p / d
        intrinsic = np.maximum(theta * (f - k), 0.0)
        maximum = np.where(theta > 0.0, f, k)

        finite = np.isfinite(p) & np.isfinite(f) & np.isfinite(k) & np.isfinite(t) & np.isfinite(d)
        invalid = ~finite | (f <= 0.0) | (k <= 0.0) | (t <= 0.0) | (d <= 0.0) | (p < 0.0)
        # A price within a few roundings of intrinsic value has no measurable time
        # value: it gets zero volatility rather than a "below intrinsic" failure.
        at_intrinsic = np.abs(undiscounted - intrinsic) <= 4.0 * DBL_EPSILON * intrinsic
        undiscounted = np.where(at_intrinsic, intrinsic, undiscounted)
        below = ~invalid & (undiscounted < intrinsic)
        above = ~invalid & ~below & (undiscounted >= maximum)
        work = ~(invalid | below | above)

        out = np.full(p.shape, np.nan)
        otm_price = undiscounted[work] - intrinsic[work]
        fw, kw = f[work], k[work]
        x = -np.abs(np.log(fw / kw))
        beta = otm_price / np.sqrt(fw * kw)
        s = _solve_otm(beta, x, max_iterations)
        out[work] = s / np.sqrt(t[work])

    if on_error == "raise" and not np.all(work):
        raise ImpliedVolError(
            _failure_message(p, intrinsic * d, maximum * d, invalid, below, above)
        )
    if on_error not in ("nan", "raise"):
        raise ValueError(f"on_error must be 'nan' or 'raise', not {on_error!r}.")
    return out


def implied_vol_black_scholes(
    price: ArrayLike,
    spot: ArrayLike,
    strike: ArrayLike,
    expiry: ArrayLike,
    *,
    rate: ArrayLike = 0.0,
    dividend_yield: ArrayLike = 0.0,
    kind: OptionKind = "call",
    on_error: OnError = "nan",
    max_iterations: int = 2,
) -> FloatArray:
    r"""Black–Scholes implied volatility with a continuous dividend yield.

    Maps to Black-76 with :math:`F = S e^{(r-q)T}` and :math:`D = e^{-rT}`, then calls
    :func:`implied_vol_black76`. Arguments and return value are as there, with
    ``rate`` and ``dividend_yield`` continuously compounded per year.

    Examples:
        >>> from vollum import black_scholes_price, implied_vol_black_scholes
        >>> p = black_scholes_price(42.0, 40.0, 0.5, 0.2, rate=0.1)
        >>> round(float(implied_vol_black_scholes(p, 42.0, 40.0, 0.5, rate=0.1)), 12)
        0.2
    """
    s0, t, r, q = (as_float_array(v) for v in (spot, expiry, rate, dividend_yield))
    forward = s0 * np.exp((r - q) * t)
    discount = np.exp(-r * t)
    return implied_vol_black76(
        price,
        forward,
        strike,
        t,
        discount=discount,
        kind=kind,
        on_error=on_error,
        max_iterations=max_iterations,
    )


def normalized_implied_vol(
    beta: ArrayLike,
    x: ArrayLike,
    theta: ArrayLike = 1.0,
    *,
    max_iterations: int = 2,
) -> FloatArray:
    r"""Total implied volatility :math:`s = \sigma\sqrt{T}` from a normalized price.

    Solves :math:`b(\theta x, s) = \beta` where :math:`b` is
    :func:`vollum.black.normalized_black`, :math:`\beta = V/(D\sqrt{FK})` and
    :math:`x = \ln(F/K)`.

    Returns:
        :math:`s` for each entry; NaN where :math:`\beta` is below the normalized
        intrinsic value or at or above its maximum :math:`e^{\theta x/2}`.
    """
    b, x_arr, th = np.broadcast_arrays(as_float_array(beta), as_float_array(x), option_sign(theta))
    out = np.full(b.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        otm = b - normalized_intrinsic(x_arr, th)
        x_otm = -np.abs(x_arr)
        ok = np.isfinite(otm) & np.isfinite(x_arr) & (otm >= 0.0) & (otm < np.exp(0.5 * x_otm))
        out[ok] = _solve_otm(otm[ok], x_otm[ok], max_iterations)
    return out


# --------------------------------------------------------------------------------------
# A whole chain
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, repr=False)
class ImpliedVols:
    r"""Implied volatilities for the quotes of a chain, with what produced them.

    Made by :func:`implied_vol`. Every attribute is a one-dimensional array with one
    entry per quote, except ``valuation``.

    Attributes:
        valuation: When the quotes were taken.
        expiry: Expiry of each quote.
        strike: Strikes.
        kind: ``+1.0`` for a call, ``-1.0`` for a put.
        forward: Forward to each quote's expiry, from the :class:`ForwardCurve`.
        discount: Discount factor to each quote's expiry.
        vol: Implied volatility of the mid price. NaN where the mid has none, for
            example below intrinsic value.
        bid_vol: Implied volatility of the bid; NaN where it has none.
        ask_vol: Implied volatility of the ask; NaN where it has none.
        row: Each quote's row in the data the chain was built from.
    """

    valuation: np.datetime64
    expiry: DatetimeArray
    strike: FloatArray
    kind: FloatArray
    forward: FloatArray
    discount: FloatArray
    vol: FloatArray
    bid_vol: FloatArray
    ask_vol: FloatArray
    row: IntArray

    def __post_init__(self) -> None:
        for name in _VOL_FIELDS:
            object.__setattr__(self, name, read_only(np.asarray(getattr(self, name))))

    def __len__(self) -> int:
        return int(self.strike.size)

    @property
    def time(self) -> FloatArray:
        """Year fraction to each expiry, ACT/365 Fixed."""
        return year_fraction(self.valuation, self.expiry)

    @property
    def log_moneyness(self) -> FloatArray:
        r"""Log-moneyness :math:`k = \ln(K/F)`."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(np.log(self.strike / self.forward), dtype=np.float64)

    @property
    def total_variance(self) -> FloatArray:
        r"""Total implied variance :math:`w = \sigma^2 T`."""
        return self.vol * self.vol * self.time

    @property
    def expiries(self) -> DatetimeArray:
        """The distinct expiries, earliest first."""
        return np.unique(self.expiry)

    def select(self, expiry: DateLike) -> ImpliedVols:
        """The quotes for one expiry.

        Raises:
            ValueError: if no quote has that expiry.
        """
        when = as_datetime(expiry)
        mask = self.expiry == when
        if not np.any(mask):
            shown = ", ".join(iso(e) for e in self.expiries) or "none"
            raise ValueError(f"No quote expires on {iso(when)}. The expiries are {shown}.")
        return ImpliedVols(
            self.valuation,
            *(getattr(self, name)[mask] for name in _VOL_FIELDS),
        )

    def to_frame(self, backend: Backend = "pandas") -> Any:  # noqa: ANN401 (the backend's frame)
        """The vols as a pandas, Polars or PyArrow data frame.

        It has a column for each attribute, plus ``log_moneyness`` and ``time``.
        """
        data: dict[str, Any] = {name: getattr(self, name) for name in _VOL_FIELDS}
        data["expiry"] = self.expiry.astype("datetime64[us]")
        data["kind"] = np.where(self.kind > 0.0, "call", "put")
        data["time"] = self.time
        data["log_moneyness"] = self.log_moneyness
        return nw.from_dict(data, backend=backend).to_native()

    def __repr__(self) -> str:
        n = int(np.count_nonzero(np.isfinite(self.vol)))
        e = self.expiries.size
        return (
            f"ImpliedVols({len(self):,} quotes, {n:,} with a vol, "
            f"{e} {'expiry' if e == 1 else 'expiries'}, valuation {iso(self.valuation)})"
        )


_VOL_FIELDS = (
    "expiry",
    "strike",
    "kind",
    "forward",
    "discount",
    "vol",
    "bid_vol",
    "ask_vol",
    "row",
)

type Quotes = Literal["otm", "all"]


def implied_vol(chain: OptionChain, curve: ForwardCurve, *, quotes: Quotes = "otm") -> ImpliedVols:
    r"""Black-76 implied volatilities for a chain's bids, asks and mids.

    Each quote is inverted with :func:`implied_vol_black76` against the forward and
    discount factor of its expiry, three times: at the bid, the ask and the mid.

    Args:
        chain: The quotes, preferably cleaned.
        curve: Forwards and discount factors, usually from :func:`vollum.forwards`.
        quotes: ``"otm"`` (the default) keeps the out-of-the-money side of the chain,
            calls struck at or above the forward and puts below it, since those are
            the liquid quotes and an in-the-money price adds intrinsic value and
            little else. ``"all"`` keeps every quote.

    Returns:
        An :class:`ImpliedVols`, quotes in the chain's order. Quotes at an expiry the
        curve has no forward for are kept, with NaN vols.

    Examples:
        >>> import numpy as np
        >>> import vollum as vl
        >>> strikes = np.array([4700.0, 4850.0, 5000.0])
        >>> years = 91 / 365  # 2027-01-15 to 2027-04-16, ACT/365 Fixed
        >>> prices = vl.black76_price(4850.0, strikes, years, 0.18, discount=0.99, kind="put")
        >>> chain = vl.OptionChain.from_arrays(
        ...     valuation="2027-01-15",
        ...     expiry="2027-04-16",
        ...     strike=strikes,
        ...     kind="put",
        ...     bid=prices - 0.5,
        ...     ask=prices + 0.5,
        ... )
        >>> curve = vl.ForwardCurve(
        ...     chain.valuation,
        ...     chain.expiries,
        ...     np.array([4850.0]),
        ...     np.array([0.99]),
        ...     np.array([3]),
        ... )
        >>> vols = vl.implied_vol(chain, curve)
        >>> vols.strike, np.round(vols.vol, 12)
        (array([4700.]), array([0.18]))
    """
    if quotes not in ("otm", "all"):
        raise ValueError(f"quotes must be 'otm' or 'all', not {quotes!r}.")
    forward, discount = curve.at(chain.expiry)
    keep = np.ones(len(chain), dtype=bool)
    if quotes == "otm":
        with np.errstate(invalid="ignore"):
            keep = np.where(chain.kind > 0.0, chain.strike >= forward, chain.strike < forward)
        keep |= np.isnan(forward)
    k, t, kind = chain.strike[keep], chain.time[keep], chain.kind[keep]
    f, d = forward[keep], discount[keep]

    def invert(price: FloatArray) -> FloatArray:
        return implied_vol_black76(price, f, k, t, discount=d, kind=kind)

    return ImpliedVols(
        valuation=chain.valuation,
        expiry=chain.expiry[keep],
        strike=k,
        kind=kind,
        forward=f,
        discount=d,
        vol=invert(chain.mid[keep]),
        bid_vol=invert(chain.bid[keep]),
        ask_vol=invert(chain.ask[keep]),
        row=chain.row[keep],
    )


# --------------------------------------------------------------------------------------
# Let's Be Rational on arrays
# --------------------------------------------------------------------------------------


def _solve_otm(beta: FloatArray, x: FloatArray, max_iterations: int) -> FloatArray:
    """Solve ``b(x, s) = beta`` for out-of-the-money calls: ``x <= 0``, ``0 <= beta < e^{x/2}``."""
    s = np.zeros(beta.shape)
    live = beta > 0.0
    if not np.any(live):
        return s
    b, xl = beta[live], x[live]
    sl, left, right, mode = _rational_guess(b, xl)
    sl = _householder(b, xl, sl, left, right, mode, max_iterations)
    unsettled = ~_certified(b, xl, sl)
    if np.any(unsettled):
        sl[unsettled] = _bisect(b[unsettled], xl[unsettled])
    s[live] = sl
    return s


def _rational_guess(
    beta: FloatArray, x: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray, IntArray]:
    """Jäckel's initial guess from four rational cubic branches.

    Returns the guess, the initial bracket ``(left, right)`` and the objective each
    entry iterates on: plain, lower (``1/ln b``) or upper (``ln(b_max - b)``).
    """
    n = beta.shape
    s = np.empty(n)
    left = np.full(n, DBL_MIN)
    right = np.full(n, np.inf)
    mode = np.full(n, _PLAIN)

    b_max = np.exp(0.5 * x)
    s_c = np.sqrt(np.abs(2.0 * x))
    b_c = _normalized_black_otm(x, s_c)
    v_c = normalized_vega(x, s_c)

    low = beta < b_c
    s_l = np.where(low, s_c - b_c / v_c, 0.0)
    b_l = _normalized_black_otm(x, np.maximum(s_l, 0.0))
    lowest = low & (beta < b_l)
    lower_middle = low & ~lowest

    high = ~low
    s_h = np.where(v_c > DBL_MIN, s_c + (b_max - b_c) / v_c, s_c)
    s_h = np.where(high, s_h, s_c)
    b_h = _normalized_black_otm(x, s_h)
    upper_middle = high & (beta <= b_h)
    highest = high & ~upper_middle

    if np.any(lowest):
        i = lowest
        f_l, fp_l, fpp_l = _f_lower_map(x[i], s_l[i])
        zeros = np.zeros(fp_l.shape)
        ones = np.ones(fp_l.shape)
        r_ll = _convex_control_right(zeros, b_l[i], zeros, f_l, ones, fp_l, fpp_l, True)
        f = _rational_cubic(beta[i], zeros, b_l[i], zeros, f_l, ones, fp_l, r_ll)
        t = beta[i] / b_l[i]
        f = np.where(f > 0.0, f, (f_l * t + b_l[i] * (1.0 - t)) * t)
        s[i] = _inverse_f_lower_map(x[i], f)
        right[i] = s_l[i]
        mode[i] = _LOWER

    if np.any(lower_middle):
        i = lower_middle
        v_l = normalized_vega(x[i], s_l[i])
        zeros = np.zeros(v_l.shape)
        r_lm = _convex_control_right(
            b_l[i], b_c[i], s_l[i], s_c[i], 1.0 / v_l, 1.0 / v_c[i], zeros, False
        )
        s[i] = _rational_cubic(
            beta[i], b_l[i], b_c[i], s_l[i], s_c[i], 1.0 / v_l, 1.0 / v_c[i], r_lm
        )
        left[i] = s_l[i]
        right[i] = s_c[i]

    if np.any(upper_middle):
        i = upper_middle
        v_h = normalized_vega(x[i], s_h[i])
        zeros = np.zeros(v_h.shape)
        r_hm = _convex_control_left(
            b_c[i], b_h[i], s_c[i], s_h[i], 1.0 / v_c[i], 1.0 / v_h, zeros, False
        )
        s[i] = _rational_cubic(
            beta[i], b_c[i], b_h[i], s_c[i], s_h[i], 1.0 / v_c[i], 1.0 / v_h, r_hm
        )
        left[i] = s_c[i]
        right[i] = s_h[i]

    if np.any(highest):
        i = highest
        f_h, fp_h, fpp_h = _f_upper_map(x[i], s_h[i])
        zeros = np.zeros(f_h.shape)
        halves = np.full(f_h.shape, -0.5)
        finite = (fpp_h > -_SQRT_DBL_MAX) & (fpp_h < _SQRT_DBL_MAX)
        r_hh = _convex_control_left(b_h[i], b_max[i], f_h, zeros, fp_h, halves, fpp_h, True)
        f = np.where(
            finite,
            _rational_cubic(beta[i], b_h[i], b_max[i], f_h, zeros, fp_h, halves, r_hh),
            -DBL_MAX,
        )
        width = b_max[i] - b_h[i]
        t = (beta[i] - b_h[i]) / width
        f = np.where(f > 0.0, f, (f_h * (1.0 - t) + 0.5 * width * t) * (1.0 - t))
        s[i] = -2.0 * ndtri(f)
        left[i] = s_h[i]
        mode[i] = np.where(beta[i] > 0.5 * b_max[i], _UPPER, _PLAIN)

    return s, left, right, mode


def _householder(
    beta: FloatArray,
    x: FloatArray,
    s: FloatArray,
    left: FloatArray,
    right: FloatArray,
    mode: IntArray,
    max_iterations: int,
) -> FloatArray:
    """Third-order Householder iterations on Jäckel's transformed objectives."""
    s = s.copy()
    left = left.copy()
    right = right.copy()
    b_max = np.exp(0.5 * x)
    active = np.isfinite(s)
    ln_beta = np.log(beta)
    for iteration in range(max_iterations):
        if not np.any(active):
            break
        a = np.flatnonzero(active)
        sa, xa, ba = s[a], x[a], beta[a]
        la, ra = left[a], right[a]
        if iteration > 0:
            outside = ~((sa > la) & (sa < ra))
            sa = np.where(outside, _midpoint(la, ra), sa)

        b = _normalized_black_otm(xa, sa)
        bp = normalized_vega(xa, sa)
        ra = np.where((b > ba) & (sa < ra), sa, ra)
        la = np.where((b < ba) & (sa > la), sa, la)

        h = xa / sa
        b_halley = h * h / sa - 0.25 * sa
        b_hh3 = b_halley * b_halley - 3.0 * (h / sa) ** 2 - 0.25
        ma = mode[a]

        newton = (ba - b) / bp
        halley = b_halley.copy()
        hh3 = b_hh3.copy()

        lower = (ma == _LOWER) & (b > 0.0) & (b < 1.0)
        if np.any(lower):
            ln_b = np.log(b[lower])
            lb = ln_beta[a][lower]
            bpob = bp[lower] / b[lower]
            bh = b_halley[lower]
            newton[lower] = (lb - ln_b) * ln_b / lb / bpob
            halley[lower] = bh - bpob * (1.0 + 2.0 / ln_b)
            hh3[lower] = (
                b_hh3[lower]
                + 2.0 * bpob * bpob * (1.0 + 3.0 / ln_b * (1.0 + 1.0 / ln_b))
                - 3.0 * bh * bpob * (1.0 + 2.0 / ln_b)
            )

        upper = (ma == _UPPER) & (b < b_max[a])
        if np.any(upper):
            gap = b_max[a][upper] - b[upper]
            g = np.log((b_max[a][upper] - ba[upper]) / gap)
            gp = bp[upper] / gap
            bh = b_halley[upper]
            newton[upper] = -g / gp
            halley[upper] = bh + gp
            hh3[upper] = b_hh3[upper] + gp * (2.0 * gp + 3.0 * bh)

        factor = (1.0 + 0.5 * halley * newton) / (1.0 + newton * (halley + hh3 * newton / 6.0))
        ds = newton * factor
        degenerate = (b <= 0.0) | (bp <= 0.0) | ~np.isfinite(ds)
        ds = np.where(degenerate, _midpoint(la, ra) - sa, ds)
        ds = np.maximum(-0.5 * sa, ds)

        s[a] = sa + ds
        left[a], right[a] = la, ra
        active[a] = np.abs(ds) > DBL_EPSILON * s[a]
    return s


def _certified(beta: FloatArray, x: FloatArray, s: FloatArray) -> BoolArray:
    """True where ``s`` solves ``b(x, s) = beta`` as well as the input allows.

    The Newton correction ``(beta - b)/b'`` estimates the remaining error in ``s``. It
    must be below ``1e-12 s`` plus the error that rounding ``beta`` alone would cause.
    """
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        b = _normalized_black_otm(x, s)
        bp = normalized_vega(x, s)
        correction = np.abs(beta - b) / bp
        allowed = _RELATIVE_TOLERANCE * s + _ROUNDING_ALLOWANCE * DBL_EPSILON * beta / bp
        return np.isfinite(s) & (s > 0.0) & (correction <= allowed)


def _midpoint(left: FloatArray, right: FloatArray) -> FloatArray:
    return np.where(np.isfinite(right), 0.5 * (left + right), 2.0 * left)


def _bisect(beta: FloatArray, x: FloatArray) -> FloatArray:
    """Bisection on ``b(x, s) - beta``, which is increasing in ``s``: slow but certain."""
    lo = np.zeros(beta.shape)
    hi = np.ones(beta.shape)
    for _ in range(64):
        short = _normalized_black_otm(x, hi) < beta
        if not np.any(short):
            break
        lo = np.where(short, hi, lo)
        hi = np.where(short, 2.0 * hi, hi)
    active = np.ones(beta.shape, dtype=bool)
    for _ in range(_BISECTION_LIMIT):
        a = np.flatnonzero(active)
        if a.size == 0:
            break
        mid = 0.5 * (lo[a] + hi[a])
        under = _normalized_black_otm(x[a], mid) < beta[a]
        lo[a] = np.where(under, mid, lo[a])
        hi[a] = np.where(under, hi[a], mid)
        active[a] = (hi[a] - lo[a]) > 2.0 * DBL_EPSILON * hi[a]
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------------------
# Jäckel's transformation maps for the outer branches
# --------------------------------------------------------------------------------------


def _f_lower_map(x: FloatArray, s: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The lower map ``f(b)`` and its first two derivatives in ``b``, at ``s``."""
    ax = np.abs(x)
    z = _SQRT_ONE_OVER_THREE * ax / s
    y = z * z
    s2 = s * s
    phi_cdf = ndtr(-z)
    phi_pdf = ONE_OVER_SQRT_TWO_PI * np.exp(-0.5 * z * z)
    fpp = (
        _PI_OVER_SIX
        * y
        / (s2 * s)
        * phi_cdf
        * (8.0 * _SQRT_THREE * s * ax + (3.0 * s2 * (s2 - 8.0) - 8.0 * x * x) * phi_cdf / phi_pdf)
        * np.exp(2.0 * y + 0.25 * s2)
    )
    phi2 = phi_cdf * phi_cdf
    fp = np.where(s < DBL_MIN, 1.0, _TWO_PI * y * phi2 * np.exp(y + 0.125 * s2))
    f = np.where(
        (s < DBL_MIN) | (ax < DBL_MIN), 0.0, _TWO_PI_OVER_SQRT_TWENTY_SEVEN * ax * phi2 * phi_cdf
    )
    return np.asarray(f), np.asarray(fp), np.asarray(fpp)


def _inverse_f_lower_map(x: FloatArray, f: FloatArray) -> FloatArray:
    ratio = np.cbrt(f / (_TWO_PI_OVER_SQRT_TWENTY_SEVEN * np.abs(x)))
    return np.where(f < DBL_MIN, 0.0, np.abs(x / (_SQRT_THREE * ndtri(ratio))))


def _f_upper_map(x: FloatArray, s: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The upper map ``f(b) = Phi(-s/2)`` and its first two derivatives in ``b``."""
    f = ndtr(-0.5 * s)
    w = (x / s) ** 2
    fp = np.where(np.abs(x) < DBL_MIN, -0.5, -0.5 * np.exp(0.5 * w))
    fpp = np.where(np.abs(x) < DBL_MIN, 0.0, SQRT_PI_OVER_TWO * np.exp(w + 0.125 * s * s) * w / s)
    return np.asarray(f), np.asarray(fp), np.asarray(fpp)


# --------------------------------------------------------------------------------------
# Delbourgo–Gregory rational cubic interpolation
# --------------------------------------------------------------------------------------


def _rational_cubic(
    x: FloatArray,
    x_l: FloatArray,
    x_r: FloatArray,
    y_l: FloatArray,
    y_r: FloatArray,
    d_l: FloatArray,
    d_r: FloatArray,
    r: FloatArray,
) -> FloatArray:
    h = x_r - x_l
    t = (x - x_l) / h
    omt = 1.0 - t
    t2 = t * t
    omt2 = omt * omt
    cubic = (
        y_r * t2 * t
        + (r * y_r - h * d_r) * t2 * omt
        + (r * y_l + h * d_l) * t * omt2
        + y_l * omt2 * omt
    ) / (1.0 + (r - 3.0) * t * omt)
    linear = y_r * t + y_l * omt
    out = np.where(r >= _MAX_RC_PARAMETER, linear, cubic)
    return np.where(np.abs(h) <= 0.0, 0.5 * (y_l + y_r), out)


def _control_left(
    x_l: FloatArray,
    x_r: FloatArray,
    y_l: FloatArray,
    y_r: FloatArray,
    d_l: FloatArray,
    d_r: FloatArray,
    second_l: FloatArray,
) -> FloatArray:
    h = x_r - x_l
    numerator = 0.5 * h * second_l + (d_r - d_l)
    denominator = (y_r - y_l) / h - d_l
    return _control_ratio(numerator, denominator)


def _control_right(
    x_l: FloatArray,
    x_r: FloatArray,
    y_l: FloatArray,
    y_r: FloatArray,
    d_l: FloatArray,
    d_r: FloatArray,
    second_r: FloatArray,
) -> FloatArray:
    h = x_r - x_l
    numerator = 0.5 * h * second_r + (d_r - d_l)
    denominator = d_r - (y_r - y_l) / h
    return _control_ratio(numerator, denominator)


def _control_ratio(numerator: FloatArray, denominator: FloatArray) -> FloatArray:
    tiny_num = np.abs(numerator) < DBL_MIN
    tiny_den = np.abs(denominator) < DBL_MIN
    extreme = np.where(numerator > 0.0, _MAX_RC_PARAMETER, _MIN_RC_PARAMETER)
    ratio = np.where(tiny_den, extreme, numerator / np.where(tiny_den, 1.0, denominator))
    return np.where(tiny_num, 0.0, ratio)


def _minimum_control(
    d_l: FloatArray, d_r: FloatArray, slope: FloatArray, prefer_shape: bool
) -> FloatArray:
    monotonic = (d_l * slope >= 0.0) & (d_r * slope >= 0.0)
    convex = (d_l <= slope) & (slope <= d_r)
    concave = (d_l >= slope) & (slope >= d_r)
    shaped = convex | concave
    r1 = np.full(slope.shape, -DBL_MAX)
    zero_slope = np.abs(slope) < DBL_MIN
    safe_slope = np.where(zero_slope, 1.0, slope)
    r1 = np.where(monotonic & ~zero_slope, (d_r + d_l) / safe_slope, r1)
    if prefer_shape:
        r1 = np.where(monotonic & zero_slope, _MAX_RC_PARAMETER, r1)
    d_r_m_d_l = d_r - d_l
    d_r_m_s = d_r - slope
    s_m_d_l = slope - d_l
    degenerate = (np.abs(s_m_d_l) < DBL_MIN) | (np.abs(d_r_m_s) < DBL_MIN)
    safe_a = np.where(degenerate, 1.0, d_r_m_s)
    safe_b = np.where(degenerate, 1.0, s_m_d_l)
    r2_shape = np.maximum(np.abs(d_r_m_d_l / safe_a), np.abs(d_r_m_d_l / safe_b))
    r2 = np.full(slope.shape, -DBL_MAX)
    r2 = np.where(shaped & ~degenerate, r2_shape, r2)
    if prefer_shape:
        r2 = np.where(shaped & degenerate, _MAX_RC_PARAMETER, r2)
        r2 = np.where(~shaped & monotonic, _MAX_RC_PARAMETER, r2)
    best = np.maximum(_MIN_RC_PARAMETER, np.maximum(r1, r2))
    return np.where(~monotonic & ~shaped, _MIN_RC_PARAMETER, best)


def _convex_control_left(
    x_l: FloatArray,
    x_r: FloatArray,
    y_l: FloatArray,
    y_r: FloatArray,
    d_l: FloatArray,
    d_r: FloatArray,
    second_l: FloatArray,
    prefer_shape: bool,
) -> FloatArray:
    r = _control_left(x_l, x_r, y_l, y_r, d_l, d_r, second_l)
    r_min = _minimum_control(d_l, d_r, (y_r - y_l) / (x_r - x_l), prefer_shape)
    return np.maximum(r, r_min)


def _convex_control_right(
    x_l: FloatArray,
    x_r: FloatArray,
    y_l: FloatArray,
    y_r: FloatArray,
    d_l: FloatArray,
    d_r: FloatArray,
    second_r: FloatArray,
    prefer_shape: bool,
) -> FloatArray:
    r = _control_right(x_l, x_r, y_l, y_r, d_l, d_r, second_r)
    r_min = _minimum_control(d_l, d_r, (y_r - y_l) / (x_r - x_l), prefer_shape)
    return np.maximum(r, r_min)


# --------------------------------------------------------------------------------------
# Error reporting
# --------------------------------------------------------------------------------------


def _failure_message(
    price: FloatArray,
    intrinsic: FloatArray,
    maximum: FloatArray,
    invalid: BoolArray,
    below: BoolArray,
    above: BoolArray,
) -> str:
    total = price.size
    failed = int(np.count_nonzero(invalid | below | above))
    parts: list[str] = []
    if np.any(below):
        i = int(np.flatnonzero(below.ravel())[0])
        parts.append(
            f"{int(np.count_nonzero(below)):,} below intrinsic value "
            f"(first at index {i}: price {price.flat[i]:.6g}, intrinsic {intrinsic.flat[i]:.6g})"
        )
    if np.any(above):
        i = int(np.flatnonzero(above.ravel())[0])
        parts.append(
            f"{int(np.count_nonzero(above)):,} at or above the maximum price, the discounted "
            f"forward for a call or strike for a put "
            f"(first at index {i}: price {price.flat[i]:.6g}, maximum {maximum.flat[i]:.6g})"
        )
    if np.any(invalid):
        i = int(np.flatnonzero(invalid.ravel())[0])
        parts.append(
            f"{int(np.count_nonzero(invalid)):,} with an input that is missing, negative or zero "
            f"where it must be positive (first at index {i})"
        )
    return (
        f"{failed:,} of {total:,} prices have no implied volatility: "
        + "; ".join(parts)
        + ". Drop them, or pass on_error='nan' to get NaN in their place."
    )
