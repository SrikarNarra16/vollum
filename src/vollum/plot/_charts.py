"""Smile, density and term-structure charts in the house style.

Each chart draws on a Matplotlib ``Axes``, makes one if none is given, and returns it.
The title states what the chart shows in a sentence, worked out from the data; pass
``title=`` to say something else. Lines are labelled where they end, never in a legend
box. The model is oxblood, the market is ink, brass marks the forward, and signal red
appears only where there is arbitrage.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from vollum._dates import DateLike, as_datetime, as_datetime_array, iso, year_fraction
from vollum.arbitrage import check_calendar
from vollum.plot._style import SURFACE_CMAP, palette, style
from vollum.plot._tokens import SURFACE_RAMP
from vollum.ssvi import SSVISurface
from vollum.svi import RawSVI, SVISmile

if TYPE_CHECKING:
    from collections.abc import Sequence

    from matplotlib.axes import Axes
    from mpl_toolkits.mplot3d.axes3d import Axes3D  # type: ignore[import-untyped]

    from vollum._typing import ArrayLike, FloatArray
    from vollum.arbitrage import CalendarReport
    from vollum.density import Density
    from vollum.iv import ImpliedVols

try:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    from matplotlib.ticker import FuncFormatter
    from mpl_toolkits.mplot3d import Axes3D as _Axes3D  # type: ignore[import-untyped]
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        'vollum.plot needs Matplotlib. Install it with: pip install "vollum[plot]"'
    ) from exc

__all__ = ["density", "heatmap", "smile", "surface3d", "total_variance"]

_LABEL_SIZE = 10.5
_POINTS = 301


def _axes(ax: Axes | None) -> Axes:
    if ax is not None:
        return ax
    _, new = plt.subplots()
    return new


def _percent(value: float, _: object = None) -> str:
    return f"{100 * value:.0f}%"


def _thousands(value: float, _: object = None) -> str:
    return f"{value:,.0f}"


def _label_end(ax: Axes, x: float, y: float, text: str, color: str) -> None:
    """Label a line where it ends, just past its last point."""
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        color=color,
        fontsize=_LABEL_SIZE,
        annotation_clip=False,
    )


# --------------------------------------------------------------------------------------
# Smile
# --------------------------------------------------------------------------------------


def smile(
    model: SVISmile | SSVISurface,
    vols: ImpliedVols | None = None,
    *,
    expiry: DateLike | None = None,
    strikes: ArrayLike | None = None,
    ax: Axes | None = None,
    dark: bool = False,
    title: str | None = None,
) -> Axes:
    """Draw a fitted smile in implied volatility against strike, with the quotes.

    Args:
        model: A smile from :func:`vollum.fit_svi`, or a surface from
            :func:`vollum.fit_ssvi`.
        vols: The implied vols the model was fitted to. Their mids are drawn as points,
            with a bar from the bid's vol to the ask's.
        expiry: Which expiry to draw. Needed for a surface; for a smile it must be the
            smile's own, if given.
        strikes: Where to draw the model. By default, across the quotes for that
            expiry, or the middle 98% of the risk-neutral distribution without them.
        ax: Axes to draw on. By default, a new figure.
        dark: Use the night palette.
        title: The title. By default, a sentence on how close the fit comes to the
            quotes, or on the at-the-money volatility without them.

    Returns:
        The axes.

    Raises:
        ValueError: if a surface is given without an expiry, or a smile with another
            expiry than its own.
    """
    when, forward, years, params = _smile_at(model, expiry)
    c = palette(dark=dark)
    market = None if vols is None else vols.select(when)
    if strikes is not None:
        grid = np.asarray(strikes, dtype=np.float64)
    elif market is not None:
        lo, hi = float(market.strike.min()), float(market.strike.max())
        grid = np.linspace(lo, hi, _POINTS)
    else:
        q = _density_of(when, years, forward, params).quantile([0.01, 0.99])
        grid = np.linspace(float(q[0]), float(q[1]), _POINTS)
    vol = params.vol(np.log(grid / forward), years)

    with style(dark=dark):
        ax = _axes(ax)
        if market is not None:
            ok = np.isfinite(market.vol)
            k = market.strike[ok]
            mid, bid, ask = market.vol[ok], market.bid_vol[ok], market.ask_vol[ok]
            # A quote whose bid or ask has no vol, such as a zero bid, gets no bar that side.
            low = mid - np.where(np.isnan(bid), mid, bid)
            high = np.where(np.isnan(ask), mid, ask) - mid
            ax.errorbar(
                k,
                market.vol[ok],
                yerr=np.vstack([np.maximum(low, 0.0), np.maximum(high, 0.0)]),
                fmt="o",
                color=c["ink"],
                ecolor=c["muted"],
                elinewidth=1,
                markersize=4,
                linestyle="none",
                zorder=2,
            )
            first = int(np.argmin(k))
            ax.annotate(
                "Quotes: mid, bid to ask",
                xy=(k[first], market.vol[ok][first]),
                xytext=(12, 6),
                textcoords="offset points",
                va="bottom",
                color=c["ink"],
                fontsize=_LABEL_SIZE,
            )
        ax.plot(grid, vol, color=c["oxblood"], linestyle="-", zorder=3)
        name = "SSVI" if isinstance(model, SSVISurface) else "SVI"
        _label_end(ax, float(grid[-1]), float(vol[-1]), name, c["oxblood"])
        atm = float(params.vol(0.0, years))
        ax.plot([forward], [atm], "o", color=c["brass"], markersize=7, zorder=4)
        ax.annotate(
            f"Forward {forward:,.0f}",
            xy=(forward, atm),
            xytext=(8, 6),
            textcoords="offset points",
            va="bottom",
            color=c["brass_deep"],
            fontsize=_LABEL_SIZE,
        )
        ax.yaxis.set_major_formatter(FuncFormatter(_percent))
        ax.xaxis.set_major_formatter(FuncFormatter(_thousands))
        ax.set_xlabel(f"Strike, for expiry on {_day(when)}")
        ax.set_ylabel("Implied volatility")
        if title is None:
            if market is not None and np.any(np.isfinite(market.vol)):
                fitted = params.vol(np.log(market.strike / forward), years)
                worst = float(np.nanmax(np.abs(fitted - market.vol)))
                title = f"The fit is within {100 * worst:.2f} vol points of every quote"
            else:
                title = f"At-the-money volatility is {100 * atm:.1f}%"
        ax.set_title(title)
    return ax


def _smile_at(
    model: SVISmile | SSVISurface, expiry: DateLike | None
) -> tuple[np.datetime64, float, float, RawSVI]:
    if isinstance(model, SSVISurface):
        if expiry is None:
            raise ValueError("Say which expiry of the surface to draw: smile(surface, expiry=...).")
        when = as_datetime(expiry)
        f, _, _ = model.at(when)
        years = float(year_fraction(model.valuation, np.array([when]))[0])
        return when, float(f), years, model.smile(when)
    if not isinstance(model, SVISmile):
        raise TypeError("smile() draws an SVISmile or an SSVISurface.")
    if expiry is not None and as_datetime(expiry) != model.expiry:
        raise ValueError(f"This smile is for {iso(model.expiry)}, not {iso(as_datetime(expiry))}.")
    return model.expiry, model.forward, model.time, model.params


def _density_of(when: np.datetime64, years: float, forward: float, params: RawSVI) -> Density:
    fit = SVISmile(
        expiry=when,
        time=years,
        forward=forward,
        discount=1.0,
        params=params,
        n_quotes=0,
        rmse=math.nan,
        max_error=math.nan,
    )
    return fit.density()


def _day(when: np.datetime64) -> str:
    """A date as people write it: 19 March 2027."""
    d = when.astype("datetime64[D]").item()
    return f"{d.day} {d:%B %Y}"


# --------------------------------------------------------------------------------------
# Density
# --------------------------------------------------------------------------------------


def density(
    d: Density,
    *,
    ax: Axes | None = None,
    dark: bool = False,
    title: str | None = None,
) -> Axes:
    """Draw a risk-neutral density against strike.

    Where the density is negative, which only butterfly arbitrage allows, it is
    filled in signal red and labelled.

    Args:
        d: From :meth:`vollum.SVISmile.density` or :meth:`vollum.SSVISurface.density`.
        ax: Axes to draw on. By default, a new figure.
        dark: Use the night palette.
        title: The title. By default, the range that holds the middle 80% of outcomes,
            which is shaded, or where the density is negative.

    Returns:
        The axes.
    """
    c = palette(dark=dark)
    with style(dark=dark):
        ax = _axes(ax)
        ax.plot(d.strike, d.pdf, color=c["oxblood"], linestyle="-", zorder=3)
        negative = d.pdf < 0.0
        ax.fill_between(d.strike, d.pdf, 0.0, where=~negative, color=c["oxblood"], alpha=0.07)
        if np.any(negative):
            ax.fill_between(d.strike, d.pdf, 0.0, where=negative, color=c["signal"], alpha=0.9)
            i = int(np.argmin(d.pdf))
            ax.annotate(
                "Negative: butterfly arbitrage",
                xy=(d.strike[i], d.pdf[i]),
                xytext=(10, -4),
                textcoords="offset points",
                va="top",
                color=c["signal"],
                fontsize=_LABEL_SIZE,
            )
        ax.axhline(0.0, color=c["rule"], linewidth=0.8, zorder=1)
        at_forward = float(np.interp(d.forward, d.strike, d.pdf))
        ax.plot([d.forward], [at_forward], "o", color=c["brass"], markersize=7, zorder=4)
        ax.annotate(
            f"Forward {d.forward:,.0f}",
            xy=(d.forward, at_forward),
            xytext=(8, 6),
            textcoords="offset points",
            color=c["brass_deep"],
            fontsize=_LABEL_SIZE,
        )
        ax.xaxis.set_major_formatter(FuncFormatter(_thousands))
        ax.set_yticks([])
        ax.grid(visible=False)
        ax.set_xlabel(f"Underlying at expiry on {_day(d.expiry)}")
        ax.set_ylabel("Probability density")
        if title is None:
            if np.any(negative):
                lo, hi = d.strike[negative].min(), d.strike[negative].max()
                title = f"Negative from {lo:,.0f} to {hi:,.0f}: butterfly arbitrage"
            else:
                q = d.quantile([0.1, 0.9])
                middle = (d.strike >= q[0]) & (d.strike <= q[1])
                ax.fill_between(d.strike, d.pdf, 0.0, where=middle, color=c["oxblood"], alpha=0.16)
                title = f"Eight outcomes in ten end between {q[0]:,.0f} and {q[1]:,.0f}"
        ax.set_title(title)
    return ax


# --------------------------------------------------------------------------------------
# Total variance across expiries
# --------------------------------------------------------------------------------------


def total_variance(
    model: SSVISurface | Sequence[SVISmile],
    *,
    log_moneyness: ArrayLike | None = None,
    ax: Axes | None = None,
    dark: bool = False,
    title: str | None = None,
) -> Axes:
    r"""Draw total implied variance against log-moneyness, one line per expiry.

    Without calendar arbitrage the lines never cross: each expiry's line lies on or
    above the one before. Where a line dips below the previous expiry's, that stretch
    is drawn in signal red.

    Args:
        model: A surface from :func:`vollum.fit_ssvi`, or smiles from
            :func:`vollum.fit_svi` for several expiries.
        log_moneyness: Where to draw the lines, as :math:`\ln(K/F)`. By default, from
            four standard deviations below the forward to two and a half above, using
            the longest expiry's at-the-money total variance, and wider if that is
            what it takes to show where smiles cross.
        ax: Axes to draw on. By default, a new figure.
        dark: Use the night palette.
        title: The title. By default, whether total variance rises with the expiry at
            every strike, as :func:`vollum.check_calendar` finds.

    Returns:
        The axes.

    Raises:
        TypeError: if ``model`` is neither a surface nor a list of smiles.
        ValueError: if fewer than two smiles are given, or two share an expiry.
    """
    curves, report = _variance_curves(model)
    c = palette(dark=dark)
    width = math.sqrt(max(float(p.total_variance(0.0)) for _, p in curves))
    if log_moneyness is not None:
        k = np.asarray(log_moneyness, dtype=np.float64)
    else:
        left, right = -4.0 * width, 2.5 * width
        for pair in () if report is None else report.failures:
            for lo, hi in pair.intervals:
                right = max(right, (lo if math.isinf(hi) else hi) + width)
                left = min(left, (hi if math.isinf(lo) else lo) - width)
        k = np.linspace(left, right, _POINTS)
    colors = _fan_colors(len(curves), dark=dark)
    with style(dark=dark):
        ax = _axes(ax)
        ends: list[tuple[float, str, str]] = []
        previous: FloatArray | None = None
        for (when, params), color in zip(curves, colors, strict=True):
            w = params.total_variance(k)
            ax.plot(k, w, color=color, linestyle="-", linewidth=1.75, zorder=3)
            if previous is not None:
                below = w < previous
                if np.any(below):
                    ax.plot(k, np.where(below, w, np.nan), color=c["signal"], linewidth=3, zorder=4)
            previous = w
            ends.append((float(w[-1]), _short_day(when), color))
        ax.set_xlabel("Log-moneyness, ln(K / F)")
        ax.set_ylabel("Total implied variance")
        _label_ends(ax, float(k[-1]), ends)
        if title is None:
            n = len(curves) - 1
            if report is not None and not report.ok:
                bad = len(report.failures)
                title = f"Calendar arbitrage between {bad} of {n} pairs of expiries"
            else:
                title = "Total variance rises with the expiry at every strike"
        ax.set_title(title)
    return ax


def _variance_curves(
    model: SSVISurface | Sequence[SVISmile],
) -> tuple[list[tuple[np.datetime64, RawSVI]], CalendarReport | None]:
    if isinstance(model, SSVISurface):
        curves = [
            (e, model.params.smile(float(t)))
            for e, t in zip(model.expiry, model.theta, strict=True)
        ]
        return curves, model.check_arbitrage().calendar
    if not all(isinstance(s, SVISmile) for s in model):
        raise TypeError("total_variance() draws an SSVISurface or a list of SVISmile fits.")
    report = check_calendar(model)
    smiles = sorted(model, key=lambda s: s.expiry)
    return [(s.expiry, s.params) for s in smiles], report


def _fan_colors(n: int, *, dark: bool) -> list[str]:
    """Colors from the surface ramp, one per expiry, with more contrast the longer the expiry.

    By day that runs from tan to deep oxblood; by night, from oxblood to porcelain. The
    ramp's palest steps vanish on the page by day, and its darkest by night.
    """
    ramp = LinearSegmentedColormap.from_list("fan", list(SURFACE_RAMP))
    stops = np.linspace(0.55, 0.0, n) if dark else np.linspace(0.35, 1.0, n)
    return [to_hex(ramp(x)) for x in stops]


def _label_ends(ax: Axes, x: float, ends: list[tuple[float, str, str]]) -> None:
    """Label lines where they end, nudged apart so that no two labels overlap."""
    ax.autoscale_view()
    to_points = 72.0 / ax.figure.dpi
    heights = [ax.transData.transform((x, y))[1] * to_points for y, _, _ in ends]
    order = np.argsort(heights)
    gap = 1.25 * _LABEL_SIZE
    placed: list[float] = []
    for i in order:
        y = heights[i] if not placed else max(heights[i], placed[-1] + gap)
        placed.append(y)
    # Centre the stack on the lines it labels, so that the nudges go both ways.
    shift = float(np.mean([placed[j] - heights[i] for j, i in enumerate(order)]))
    for j, i in enumerate(order):
        value, text, color = ends[i]
        ax.annotate(
            text,
            xy=(x, value),
            xytext=(6, placed[j] - shift - heights[i]),
            textcoords="offset points",
            va="center",
            ha="left",
            color=color,
            fontsize=_LABEL_SIZE,
            annotation_clip=False,
        )


def _short_day(when: np.datetime64) -> str:
    d = when.astype("datetime64[D]").item()
    return f"{d:%b} {d.year}"


# --------------------------------------------------------------------------------------
# Surface heatmap and 3D plot
# --------------------------------------------------------------------------------------


def _resolve_expiries(surface: SSVISurface, expiries: ArrayLike | None) -> FloatArray:
    """Resolve optional date or year-fraction expiries into strictly positive year fractions."""
    if expiries is None:
        t0, t1 = float(surface.time[0]), float(surface.time[-1])
        return np.linspace(t0, t1, 31) if t1 > t0 else np.array([t0], dtype=np.float64)
    raw = np.asarray(expiries)
    if raw.size == 0:
        raise ValueError("expiries must not be empty.")
    if raw.ndim > 1:
        raise ValueError("expiries must be one-dimensional.")
    if raw.dtype.kind == "b":
        raise TypeError("expiries must be dates or year fractions, not booleans.")
    if raw.dtype.kind in {"i", "u", "f"}:
        t = np.asarray(raw, dtype=np.float64)
    else:
        when = as_datetime_array(expiries)
        if np.any(np.isnat(when)):
            raise ValueError("expiries must not contain missing dates (NaT).")
        t = year_fraction(surface.valuation, when)
    if not np.all(np.isfinite(t)) or np.any(t <= 0.0):
        raise ValueError("Every expiry must be after the valuation time.")
    return t


def _surface_grid(
    surface: SSVISurface,
    moneyness: ArrayLike | None,
    expiries: ArrayLike | None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Resolve and validate ``(k, t, vol)`` grids over an :class:`~vollum.SSVISurface`."""
    if not isinstance(surface, SSVISurface):
        raise TypeError("heatmap() and surface3d() expect an SSVISurface.")

    if moneyness is None:
        width = math.sqrt(float(surface.theta.max()))
        k = np.linspace(-3.0 * width, 2.0 * width, 41)
    else:
        k = np.asarray(moneyness, dtype=np.float64)
        if k.ndim != 1 or k.size == 0 or not np.all(np.isfinite(k)):
            raise ValueError("moneyness must be a non-empty 1D array of finite floats.")

    t = _resolve_expiries(surface, expiries)
    _, _, theta = surface._at_time(t)
    w = surface.params.total_variance(k[None, :], theta[:, None])
    with np.errstate(invalid="ignore", divide="ignore"):
        vol = np.asarray(np.sqrt(w / t[:, None]), dtype=np.float64)
    if not np.all(np.isfinite(vol)):
        raise ValueError("Surface implied volatility is undefined on the requested grid.")
    return k, t, vol


def _surface_title(vol: FloatArray, k: FloatArray, t: FloatArray) -> str:
    lo_pct = 100.0 * float(vol.min())
    hi_pct = 100.0 * float(vol.max())
    i_max, j_max = np.unravel_index(int(np.argmax(vol)), vol.shape)
    return (
        f"Implied volatility ranges from {lo_pct:.1f}% to {hi_pct:.1f}%, "
        f"peaking at k = {float(k[j_max]):+.2f} and {float(t[i_max]):.2f}y"
    )


def heatmap(
    surface: SSVISurface,
    *,
    moneyness: ArrayLike | None = None,
    expiries: ArrayLike | None = None,
    ax: Axes | None = None,
    dark: bool = False,
    title: str | None = None,
) -> Axes:
    r"""Draw a heatmap of implied volatility over log-moneyness and expiry.

    Args:
        surface: Fitted volatility surface from :func:`vollum.fit_ssvi`.
        moneyness: One-dimensional log-moneyness grid :math:`k = \ln(K/F)`,
            dimensionless. Defaults to ``[-3*sigma_max*sqrt(T), 2*sigma_max*sqrt(T)]``.
        expiries: Expiries as dates or ACT/365 Fixed year fractions (in years,
            strictly positive). Defaults from the first to the last fitted expiry.
        ax: Matplotlib axes to draw on. Defaults to a new figure.
        dark: Use the night palette.
        title: Chart title. Defaults to a sentence summarizing the range and peak of the
            plotted surface.

    Returns:
        The axes containing the heatmap.

    Raises:
        TypeError: if ``surface`` is not an :class:`~vollum.SSVISurface`.
        ValueError: if ``moneyness`` or ``expiries`` is empty, or if any expiry is at or
            before the valuation time.
    """
    k, t, vol = _surface_grid(surface, moneyness, expiries)
    c = palette(dark=dark)
    with style(dark=dark):
        ax = _axes(ax)
        mesh = ax.pcolormesh(k, t, vol, cmap=SURFACE_CMAP, shading="nearest")
        ax.invert_yaxis()
        cbar = ax.figure.colorbar(mesh, ax=ax, pad=0.03)
        cbar.ax.yaxis.set_major_formatter(FuncFormatter(_percent))
        cbar.set_label("Implied volatility", color=c["muted"])
        cbar.outline.set_edgecolor(c["rule"])
        cbar.ax.tick_params(colors=c["muted"])
        ax.grid(visible=False)
        ax.set_xlabel("Log-moneyness, ln(K / F)")
        ax.set_ylabel("Years to expiry")
        ax.set_title(_surface_title(vol, k, t) if title is None else title, loc="left")
    return ax


def surface3d(
    surface: SSVISurface,
    *,
    moneyness: ArrayLike | None = None,
    expiries: ArrayLike | None = None,
    ax: Axes3D | None = None,
    dark: bool = False,
    title: str | None = None,
) -> Axes3D:
    r"""Draw a 3D implied volatility surface over log-moneyness and expiry.

    Args:
        surface: Fitted volatility surface from :func:`vollum.fit_ssvi`.
        moneyness: One-dimensional log-moneyness grid :math:`k = \ln(K/F)`,
            dimensionless (at least two points).
        expiries: Expiries as dates or ACT/365 Fixed year fractions (in years,
            strictly positive; at least two points). Defaults from the first to the last
            fitted expiry.
        ax: Matplotlib 3D axes (``projection="3d"``) to draw on. Defaults to a new figure.
        dark: Use the night palette.
        title: Chart title. Defaults to a sentence summarizing the range and peak of the
            plotted surface.

    Returns:
        The 3D axes containing the surface plot.

    Raises:
        TypeError: if ``surface`` is not an :class:`~vollum.SSVISurface`.
        ValueError: if a grid is empty or has fewer than two points along either axis,
            any expiry is at or before the valuation time, or ``ax`` is not 3D axes.
    """
    k, t, vol = _surface_grid(surface, moneyness, expiries)
    if k.size < 2 or t.size < 2:
        raise ValueError(
            "surface3d() requires at least 2 points along both moneyness and expiries."
        )
    if ax is not None and not isinstance(ax, _Axes3D):
        raise ValueError("surface3d() requires 3D axes created with projection='3d'.")

    c = palette(dark=dark)
    k_grid, t_grid = np.meshgrid(k, t)
    with style(dark=dark):
        if ax is None:
            _, created = plt.subplots(subplot_kw={"projection": "3d"})
            if not isinstance(created, _Axes3D):  # pragma: no cover - defensive
                raise TypeError("Expected 3D axes.")
            ax3d: Axes3D = created
        else:
            ax3d = ax
        surf = ax3d.plot_surface(
            k_grid,
            t_grid,
            vol,
            cmap=SURFACE_CMAP,
            edgecolor=c["rule"],
            linewidth=0.35,
            antialiased=True,
        )
        cbar = ax3d.figure.colorbar(surf, ax=ax3d, pad=0.08, shrink=0.72)
        cbar.ax.yaxis.set_major_formatter(FuncFormatter(_percent))
        cbar.set_label("Implied volatility", color=c["muted"])
        cbar.outline.set_edgecolor(c["rule"])
        cbar.ax.tick_params(colors=c["muted"])

        for axis in (ax3d.xaxis, ax3d.yaxis, ax3d.zaxis):
            axis.pane.set_facecolor(c["paper"])
            axis.pane.set_edgecolor(c["rule"])
        ax3d.zaxis.set_major_formatter(FuncFormatter(_percent))
        ax3d.set_xlabel("Log-moneyness, ln(K / F)")
        ax3d.set_ylabel("Years to expiry")
        ax3d.set_zlabel("Implied volatility")
        ax3d.view_init(elev=26, azim=-128)
        ax3d.set_title(_surface_title(vol, k, t) if title is None else title, loc="left")
    return ax3d
