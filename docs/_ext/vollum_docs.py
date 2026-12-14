"""Sphinx extension for Vollum's docs: the code colors and the home page's picture."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from markupsafe import Markup
from pygments.style import Style
from pygments.token import Token, _TokenType
from sphinx.util.nodes import make_refnode

from vollum.data import SAMPLE_EXPIRIES, SAMPLE_SSVI, SAMPLE_VALUATION, sample_atm_vol

if TYPE_CHECKING:
    from docutils import nodes
    from sphinx.addnodes import pending_xref
    from sphinx.application import Sphinx
    from sphinx.environment import BuildEnvironment


class PlainStyle(Style):
    """No colors of its own: the theme's style sheet colors code with the house tokens.

    Keywords are oxblood, strings Prussian, numbers deep brass and comments muted
    italic, by day and by night, which one Pygments style could not do.
    """

    background_color = ""
    highlight_color = ""
    styles: ClassVar[dict[_TokenType, str]] = {Token: ""}


def cover_svg() -> str:
    """The home page's picture: the sample surface's six smiles, gilt on oxblood.

    Each smile is drawn from the SSVI parameters the sample chain was priced from, in
    implied volatility against log-moneyness, the shortest expiry brightest. One brass
    point marks the at-the-money volatility of the shortest expiry.
    """
    width, height, pad = 520.0, 360.0, 24.0
    k = np.linspace(-0.32, 0.18, 120)
    valuation = np.datetime64(SAMPLE_VALUATION, "s")
    years = np.array(
        [
            (np.datetime64(e, "s") - valuation) / np.timedelta64(365 * 86400, "s")
            for e in SAMPLE_EXPIRIES
        ]
    )
    theta = sample_atm_vol(years) ** 2 * years
    vols = [
        np.sqrt(SAMPLE_SSVI.total_variance(k, th) / t) for th, t in zip(theta, years, strict=True)
    ]
    low, high = 0.14, max(float(v.max()) for v in vols) + 0.01

    def x(value: float) -> float:
        return pad + (value - k[0]) / (k[-1] - k[0]) * (width - 2 * pad)

    def y(value: float) -> float:
        return height - pad - (value - low) / (high - low) * (height - 2 * pad)

    lines = []
    for i, v in enumerate(vols):
        points = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in zip(k, v, strict=True))
        opacity = 1.0 - 0.13 * i
        lines.append(
            f'<polyline points="{points}" fill="none" stroke="#E2C48F" '
            f'stroke-width="{2.0 if i == 0 else 1.5}" stroke-opacity="{opacity:.2f}"/>'
        )
    atm = float(np.sqrt(theta[0] / years[0]))
    grid = "".join(
        f'<line x1="{pad}" x2="{width - pad}" y1="{y(level):.1f}" y2="{y(level):.1f}" '
        f'stroke="#E2C48F" stroke-opacity="0.18" stroke-width="1"/>'
        for level in (0.15, 0.20, 0.25, 0.30)
        if low <= level <= high
    )
    return Markup(
        f'<svg viewBox="0 0 {width:.0f} {height:.0f}" role="img" '
        "aria-label=\"Six implied volatility smiles from Vollum's sample surface, one per "
        'expiry, each skewed down to the right, the shortest expiry steepest.">'
        f"{grid}{''.join(lines)}"
        f'<line x1="{x(0.0):.1f}" x2="{x(0.0):.1f}" y1="{pad}" y2="{height - pad}" '
        'stroke="#E2C48F" stroke-opacity="0.45" stroke-dasharray="4 4"/>'
        f'<circle cx="{x(0.0):.1f}" cy="{y(atm):.1f}" r="6" '
        'fill="#B89155" stroke="#4A0F1D" stroke-width="2"/>'
        "</svg>"
    )


def _context(
    app: Sphinx,
    pagename: str,
    templatename: str,
    context: dict[str, Any],
    doctree: nodes.document | None,
) -> None:
    if pagename == app.config.root_doc:
        context["cover_svg"] = cover_svg()


def _resolve_vollum(
    app: Sphinx, env: BuildEnvironment, node: pending_xref, contnode: nodes.TextElement
) -> nodes.reference | None:
    """Resolve a reference to a Vollum object by the name users import it under.

    The API is documented where users import it, ``vollum.fit_ssvi`` rather than
    ``vollum.ssvi.fit_ssvi``, but docstrings also name objects by their module path or
    by a bare name from inside their module. A reference Sphinx could not resolve is
    tried again by each shorter dotted suffix of its target, and kept only when exactly
    one documented Vollum object matches.
    """
    if node.get("refdomain") != "py":
        return None
    target: str = node["reftarget"]
    context = node.get("py:module") or ""
    if not (target.startswith("vollum") or context.startswith("vollum")):
        return None
    objects = env.get_domain("py").objects  # type: ignore[attr-defined]
    parts = target.split(".")
    owner = node.get("py:class")
    if owner and len(parts) == 1:
        # A bare attribute or method name, written inside its own class's docstring.
        parts = [*owner.split(".")[-1:], *parts]
    for start in range(len(parts)):
        suffix = ".".join(parts[start:])
        matches = [name for name in objects if name == f"vollum.{suffix}"]
        if not matches:
            matches = [
                name
                for name in objects
                if name.startswith("vollum") and name.endswith(f".{suffix}")
            ]
        if len(matches) == 1:
            entry = objects[matches[0]]
            return make_refnode(
                app.builder, node["refdoc"], entry.docname, entry.node_id, contnode, matches[0]
            )
    return None


def setup(app: Sphinx) -> dict[str, Any]:
    """Register the page context hook and the reference resolver."""
    app.connect("html-page-context", _context)
    app.connect("missing-reference", _resolve_vollum)
    return {"parallel_read_safe": True, "parallel_write_safe": True, "version": "1"}
