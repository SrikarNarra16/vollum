"""The smile, total variance and density charts draw what they claim, by day and by night."""

from __future__ import annotations

import datetime as dt
import io
from typing import TYPE_CHECKING

import numpy as np
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402

import vollum as vl  # noqa: E402
import vollum.plot as vp  # noqa: E402
from vollum import data  # noqa: E402

from .test_arbitrage import VOGT  # noqa: E402
from .test_density import _smile  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Iterator

    from matplotlib.axes import Axes

EXPIRY = "2027-03-19"


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def vols() -> vl.ImpliedVols:
    chain = data.sample_chain().clean(max_age=dt.timedelta(minutes=15))
    return vl.implied_vol(chain, vl.forwards(chain))


@pytest.fixture(scope="module")
def surface(vols: vl.ImpliedVols) -> vl.SSVISurface:
    return vl.fit_ssvi(vols)


@pytest.fixture(scope="module")
def smiles(vols: vl.ImpliedVols) -> list[vl.SVISmile]:
    return [vl.fit_svi(vols, expiry=e) for e in vols.expiries]


def _hex(name: str, *, dark: bool = False) -> str:
    return vp.palette(dark=dark)[name].lower()


def _title(ax: Axes) -> str:
    return ax.get_title(loc="left")


def _renders(ax: Axes) -> None:
    buffer = io.BytesIO()
    ax.figure.savefig(buffer, format="png", dpi=40)
    assert buffer.getvalue().startswith(b"\x89PNG")


def _line_colors(ax: Axes) -> set[str]:
    return {to_hex(line.get_color()) for line in ax.get_lines()}


def _annotations(ax: Axes) -> list[str]:
    return [child.get_text() for child in ax.texts]


@pytest.mark.parametrize("dark", [False, True])
def test_smile_of_a_surface(surface: vl.SSVISurface, vols: vl.ImpliedVols, *, dark: bool) -> None:
    ax = vp.smile(surface, vols, expiry=EXPIRY, dark=dark)
    assert _title(ax) == "The fit is within 0.36 vol points of every quote"
    assert ax.get_xlabel() == "Strike, for expiry on 19 March 2027"
    assert ax.get_legend() is None
    assert _hex("oxblood", dark=dark) in _line_colors(ax)
    assert {"SSVI", "Quotes: mid, bid to ask", "Forward 4,833"} <= set(_annotations(ax))
    assert to_hex(ax.figure.get_facecolor()) == _hex("paper", dark=dark)
    _renders(ax)


def test_smile_title_matches_the_worst_quote(surface: vl.SSVISurface, vols: vl.ImpliedVols) -> None:
    market = vols.select(EXPIRY)
    params = surface.smile(EXPIRY)
    forward = float(surface.at(EXPIRY)[0])
    time = float(np.unique(market.time)[0])
    model = params.vol(np.log(market.strike / forward), time)
    worst = float(np.nanmax(np.abs(model - market.vol)))
    assert f"{100 * worst:.2f}" == "0.36"


def test_smile_of_an_svi_fit_without_quotes(smiles: list[vl.SVISmile]) -> None:
    fit = smiles[0]
    ax = vp.smile(fit)
    atm = float(fit.params.vol(0.0, fit.time))
    assert _title(ax) == f"At-the-money volatility is {100 * atm:.1f}%"
    assert "SVI" in _annotations(ax)
    low, high = ax.get_lines()[-2].get_xdata()[[0, -1]]
    q = fit.density().quantile([0.01, 0.99])
    np.testing.assert_allclose([low, high], q, rtol=1e-9)
    _renders(ax)


def test_smile_on_given_axes_and_strikes(smiles: list[vl.SVISmile]) -> None:
    fig, ax = plt.subplots()
    fit = smiles[1]
    out = vp.smile(fit, expiry=fit.expiry, strikes=[4500.0, 4800.0, 5100.0], ax=ax, title="Mine")
    assert out is ax
    assert _title(ax) == "Mine"
    line = ax.get_lines()[0]
    np.testing.assert_array_equal(line.get_xdata(), [4500.0, 4800.0, 5100.0])
    np.testing.assert_allclose(line.get_ydata(), fit.vol([4500.0, 4800.0, 5100.0]), rtol=1e-12)
    assert fig.axes == [ax]


def test_smile_input_checks(surface: vl.SSVISurface, smiles: list[vl.SVISmile]) -> None:
    with pytest.raises(ValueError, match="Say which expiry"):
        vp.smile(surface)
    with pytest.raises(ValueError, match="This smile is for 2027-02-19, not 2027-03-19"):
        vp.smile(smiles[0], expiry=EXPIRY)
    with pytest.raises(TypeError, match="SVISmile or an SSVISurface"):
        vp.smile(VOGT)  # type: ignore[arg-type]


@pytest.mark.parametrize("dark", [False, True])
def test_total_variance_of_a_surface(surface: vl.SSVISurface, *, dark: bool) -> None:
    ax = vp.total_variance(surface, dark=dark)
    assert _title(ax) == "Total variance rises with the expiry at every strike"
    assert _hex("signal", dark=dark) not in _line_colors(ax)
    assert _annotations(ax) == [
        "Feb 2027",
        "Mar 2027",
        "Apr 2027",
        "Jun 2027",
        "Sep 2027",
        "Dec 2027",
    ]
    assert len(ax.get_lines()) == 6
    assert ax.get_legend() is None
    _renders(ax)


@pytest.mark.parametrize("dark", [False, True])
def test_total_variance_shows_calendar_arbitrage(smiles: list[vl.SVISmile], *, dark: bool) -> None:
    report = vl.check_calendar(smiles)
    assert not report.ok
    ax = vp.total_variance(list(reversed(smiles)), dark=dark)
    assert _title(ax) == f"Calendar arbitrage between {len(report.failures)} of 5 pairs of expiries"
    assert _hex("signal", dark=dark) in _line_colors(ax)
    # The default range reaches past where each failing pair starts to cross.
    right = float(ax.get_lines()[0].get_xdata()[-1])
    starts = [lo for pair in report.failures for lo, _ in pair.intervals]
    assert right > max(starts)
    _renders(ax)


def test_total_variance_on_given_moneyness(surface: vl.SSVISurface) -> None:
    k = np.linspace(-0.3, 0.3, 7)
    ax = vp.total_variance(surface, log_moneyness=k, title="Mine")
    assert _title(ax) == "Mine"
    last = ax.get_lines()[-1]
    np.testing.assert_allclose(
        last.get_ydata(), surface.params.total_variance(k, surface.theta[-1]), rtol=1e-12
    )


def test_end_labels_do_not_overlap(surface: vl.SSVISurface) -> None:
    ax = vp.total_variance(surface)
    ax.figure.canvas.draw()
    boxes = [text.get_window_extent() for text in ax.texts]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert not a.overlaps(b)


def test_total_variance_input_checks(smiles: list[vl.SVISmile]) -> None:
    with pytest.raises(TypeError, match="SSVISurface or a list of SVISmile"):
        vp.total_variance([VOGT])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="at least two"):
        vp.total_variance(smiles[:1])


@pytest.mark.parametrize("dark", [False, True])
def test_density_shades_the_middle_eighty_percent(surface: vl.SSVISurface, *, dark: bool) -> None:
    d = surface.density(EXPIRY)
    ax = vp.density(d, dark=dark)
    q = d.quantile([0.1, 0.9])
    assert _title(ax) == f"Eight outcomes in ten end between {q[0]:,.0f} and {q[1]:,.0f}"
    assert _title(ax) == "Eight outcomes in ten end between 4,315 and 5,257"
    assert ax.get_xlabel() == "Underlying at expiry on 19 March 2027"
    assert "Forward 4,833" in _annotations(ax)
    assert len(ax.collections) == 2
    _renders(ax)


def test_density_marks_negative_density() -> None:
    d = _smile(VOGT).density(np.linspace(150.0, 400.0, 251))
    assert np.any(d.pdf < 0.0)
    ax = vp.density(d)
    negative = d.strike[d.pdf < 0.0]
    assert _title(ax) == (
        f"Negative from {negative.min():,.0f} to {negative.max():,.0f}: butterfly arbitrage"
    )
    assert "Negative: butterfly arbitrage" in _annotations(ax)
    fills = [to_hex(c.get_facecolor()[0], keep_alpha=False) for c in ax.collections]
    assert _hex("signal") in fills
    _renders(ax)


@pytest.mark.parametrize("dark", [False, True])
def test_heatmap_matches_surface_vol_and_style(surface: vl.SSVISurface, *, dark: bool) -> None:
    k = np.linspace(-0.35, 0.25, 9)
    expiries = surface.expiry[:4]
    ax = vp.heatmap(surface, moneyness=k, expiries=expiries, dark=dark)

    mesh = ax.collections[0]
    assert mesh.get_cmap().name == "vollum_surface"
    # Evaluate SSVISurface.vol on the same grid for exact parity.
    f = surface.at(expiries)[0]
    want_vol = np.array([surface.vol(f[i] * np.exp(k), expiries[i]) for i in range(expiries.size)])
    np.testing.assert_allclose(mesh.get_array(), want_vol, rtol=1e-14)

    assert ax.get_legend() is None
    assert to_hex(ax.figure.get_facecolor()) == _hex("paper", dark=dark)
    cbar_ax = ax.figure.axes[-1]
    ax.figure.canvas.draw()
    labels = [tick.get_text() for tick in cbar_ax.get_yticklabels() if tick.get_text()]
    assert labels
    assert all(lbl.endswith("%") for lbl in labels)
    assert _title(ax).startswith("Implied volatility ranges from")
    _renders(ax)


@pytest.mark.parametrize("dark", [False, True])
def test_surface3d_matches_surface_vol_and_style(surface: vl.SSVISurface, *, dark: bool) -> None:
    k = np.linspace(-0.35, 0.25, 7)
    expiries = surface.expiry[:4]
    ax = vp.surface3d(surface, moneyness=k, expiries=expiries, dark=dark)

    surf = ax.collections[0]
    assert surf.get_cmap().name == "vollum_surface"
    f = surface.at(expiries)[0]
    want_vol = np.array([surface.vol(f[i] * np.exp(k), expiries[i]) for i in range(expiries.size)])
    face_means = (
        0.25
        * (want_vol[:-1, :-1] + want_vol[:-1, 1:] + want_vol[1:, :-1] + want_vol[1:, 1:]).ravel()
    )
    np.testing.assert_allclose(surf.get_array(), face_means, rtol=1e-13)

    assert ax.get_legend() is None
    assert to_hex(ax.figure.get_facecolor()) == _hex("paper", dark=dark)
    assert to_hex(ax.xaxis.pane.get_facecolor()[:3]) == _hex("paper", dark=dark)
    assert to_hex(ax.title.get_color()) == _hex("ink", dark=dark)
    _renders(ax)


def test_heatmap_and_surface3d_titles_axes_and_validation(surface: vl.SSVISurface) -> None:
    raised_theta = surface.theta * 1.4
    higher = vl.SSVISurface(
        valuation=surface.valuation,
        expiry=surface.expiry,
        forward=surface.forward,
        discount=surface.discount,
        theta=raised_theta,
        params=surface.params,
    )
    ax1 = vp.heatmap(surface)
    ax2 = vp.heatmap(higher)
    assert _title(ax1) != _title(ax2)

    _fig_hm, given_hm = plt.subplots()
    assert vp.heatmap(surface, ax=given_hm, title="Custom map") is given_hm
    assert _title(given_hm) == "Custom map"

    _fig_3d, given_3d = plt.subplots(subplot_kw={"projection": "3d"})
    assert vp.surface3d(surface, ax=given_3d, title="Custom 3D") is given_3d
    assert _title(given_3d) == "Custom 3D"

    with pytest.raises(ValueError, match="moneyness must be a non-empty"):
        vp.heatmap(surface, moneyness=[])
    with pytest.raises(ValueError, match="expiries must not be empty"):
        vp.surface3d(surface, expiries=[])
    with pytest.raises(ValueError, match="after the valuation time"):
        vp.heatmap(surface, expiries=[surface.valuation])
    with pytest.raises(ValueError, match="after the valuation time"):
        vp.surface3d(surface, expiries=[0.0, 0.25])
    with pytest.raises(ValueError, match="3D axes"):
        vp.surface3d(surface, ax=given_hm)  # type: ignore[arg-type]
