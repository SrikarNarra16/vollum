"""Draw a chart twice, by day and by night, for the docs pages.

Code cells in the docs show the call a reader would make, such as
``vollum.plot.smile(surface, vols, expiry="2027-03-19")``. A hidden cell then calls
:func:`show` with the same drawing, so the page gets both editions of the chart and
shows the one that matches the reader's theme.

The charts are inline SVG with their text left as text, so the browser sets it in the
site's own hinted fonts. Matplotlib lays the text out with the same fonts, which this
module loads from the theme's font folder.
"""

from __future__ import annotations

import html
import io
import re
import tempfile
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from fontTools.ttLib import TTFont
from IPython.display import HTML
from matplotlib import font_manager

import vollum.plot

if TYPE_CHECKING:
    from collections.abc import Callable

    from matplotlib.axes import Axes

FONTS = Path(__file__).resolve().parents[1] / "_theme" / "vollum" / "static" / "fonts"


@cache
def _load_fonts() -> None:
    """Give Matplotlib the site's fonts, so text is measured as the browser draws it."""
    folder = Path(tempfile.mkdtemp(prefix="vollum-fonts-"))
    for woff2 in sorted(FONTS.glob("*.woff2")):
        font = TTFont(woff2)
        font.flavor = None
        suffix = ".otf" if "CFF " in font else ".ttf"
        path = folder / (woff2.stem + suffix)
        font.save(path)
        font_manager.fontManager.addfont(str(path))


def _svg(draw: Callable[[bool], Axes], *, dark: bool) -> str:
    _load_fonts()
    with vollum.plot.style(dark=dark), mpl.rc_context({"svg.fonttype": "none"}):
        ax = draw(dark)
        fig = ax.figure
        title = ax.get_title()
        buffer = io.StringIO()
        fig.savefig(buffer, format="svg")
        plt.close(fig)  # type: ignore[arg-type]
    svg = buffer.getvalue()
    svg = svg[svg.index("<svg") :]
    # Scale with the column, keep the drawn aspect ratio, and name the chart for
    # screen readers by its title, which states what it shows.
    svg = re.sub(r'(<svg[^>]*?) width="[^"]*" height="[^"]*"', r"\1", svg, count=1)
    label = html.escape(title, quote=True)
    return svg.replace("<svg ", f'<svg role="img" aria-label="{label}" ', 1)


def show(draw: Callable[[bool], Axes]) -> HTML:
    """Both editions of a chart, for the page to pick from by theme.

    Args:
        draw: Draws the chart and returns its axes; called with ``dark=False``, then
            ``dark=True``.
    """
    light = _svg(draw, dark=False)
    night = _svg(draw, dark=True)
    return HTML(
        '<figure class="vl-chart">'
        f'<div class="vl-only-light">{light}</div>'
        f'<div class="vl-only-dark">{night}</div>'
        "</figure>"
    )
