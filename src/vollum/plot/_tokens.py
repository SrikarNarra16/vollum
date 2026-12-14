"""Design tokens for charts, copied from ``docs/design/tokens.css``.

``tests/test_plot_style.py`` reads the CSS file and fails if these values drift from it.
"""

from __future__ import annotations

from typing import Final

LIGHT: Final[dict[str, str]] = {
    "paper": "#F7F5F1",
    "panel": "#EFEBE4",
    "ink": "#16131A",
    "muted": "#4E4B52",
    "rule": "#D3CBBD",
    "oxblood": "#4A0F1D",
    "brass": "#B89155",
    "gilt": "#E2C48F",
    "brass_deep": "#7A5C2C",
    "prussian": "#1E3A5F",
    "signal": "#B8301A",
}
"""Colors on porcelain, the default page."""

DARK: Final[dict[str, str]] = {
    "paper": "#120B0E",
    "panel": "#1C1216",
    "ink": "#EFE9E1",
    "muted": "#ADA5AB",
    "rule": "#3F2F35",
    # Oxblood itself disappears on the night page; charts use its text tint.
    "oxblood": "#E3A6AE",
    "brass": "#CDA66A",
    "gilt": "#E2C48F",
    "brass_deep": "#CDA66A",
    "prussian": "#8EAFD4",
    "signal": "#F06A4A",
}
"""Colors on the night page."""

SURFACE_RAMP: Final[tuple[str, ...]] = (
    "#F3E9DC",
    "#E4CFA9",
    "#CFA46E",
    "#A86A4B",
    "#7E3437",
    "#5B1726",
    "#3B0B18",
)
"""Sequential ramp for implied volatility, from pale porcelain (low) to deep oxblood (high)."""

VIOLATION_RAMP: Final[tuple[str, ...]] = (
    "#1E3A5F",
    "#5C7895",
    "#B5C2CF",
    "#F3EEE6",
    "#E9B5A4",
    "#D9775C",
    "#B8301A",
)
"""Diverging ramp for arbitrage margins.

From Prussian (safe) through porcelain (zero) to signal (fails).
"""

SERIF: Final[tuple[str, ...]] = (
    "Source Serif 4",
    "Source Serif Pro",
    "Charter",
    "Georgia",
    "DejaVu Serif",
)
UI: Final[tuple[str, ...]] = ("IBM Plex Sans", "Helvetica Neue", "Arial", "DejaVu Sans")
MONO: Final[tuple[str, ...]] = ("IBM Plex Mono", "Menlo", "Consolas", "DejaVu Sans Mono")
