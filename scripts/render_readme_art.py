"""Draw the animated artwork in the README, in light and night editions.

Every picture is an SVG with its lettering converted to outlines, so it looks the
same on any machine without loading a font, and every animation is CSS that runs
once (apart from one slow pulse) and stops for readers who ask for reduced motion.
The accuracy and calendar charts are computed by Vollum itself each time this
script runs.

Fonts: put the static instances listed in ``assets/fonts/README.md`` in
``assets/fonts/`` first. Then, from the repository root:

    uv run --group art python scripts/render_readme_art.py

It writes ``assets/readme/*.svg``. Commit those files; the fonts stay local.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import uharfbuzz as hb
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

import vollum
from vollum.data import sample_chain

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "assets" / "fonts"
OUT = ROOT / "assets" / "readme"


def latest_release() -> str:
    """Major and minor of the newest release in the changelog, such as ``0.2``.

    The banner names the edition people can install. Between releases the package's
    own version is a development one (``0.3.0.dev0``), and the PyPI page and the
    release notes load the banner from ``main``, so the changelog's newest released
    heading is the edition to show.
    """
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    found = re.search(r"^## (\d+)\.(\d+)\.\d+\s*$", changelog, re.MULTILINE)
    if found is None:
        raise SystemExit("CHANGELOG.md has no released version heading such as '## 0.2.0'.")
    return f"{found[1]}.{found[2]}"


EDITION = latest_release()

SERIF = FONTS / "SourceSerif4-Semibold.ttf"
SERIF_TEXT = FONTS / "SourceSerif4-Regular.ttf"
SANS = FONTS / "IBMPlexSans-Regular.ttf"
SANS_MEDIUM = FONTS / "IBMPlexSans-Medium.ttf"
MONO = FONTS / "IBMPlexMono-Regular.ttf"

# From docs/design/tokens.css. "field" is the oxblood block; "line" is the model.
PALETTES = {
    "light": {
        "page": "#F7F5F1",
        "panel": "#EFEBE4",
        "ink": "#16131A",
        "muted": "#4E4B52",
        "rule": "#D3CBBD",
        "field": "#4A0F1D",
        "on_field": "#F7F5F1",
        "gilt": "#E2C48F",
        "brass": "#B89155",
        "brass_text": "#7A5C2C",
        "model": "#4A0F1D",
        "signal": "#B8301A",
    },
    "dark": {
        "page": "#120B0E",
        "panel": "#1C1216",
        "ink": "#EFE9E1",
        "muted": "#ADA5AB",
        "rule": "#3F2F35",
        "field": "#2B0A13",
        "on_field": "#EFE9E1",
        "gilt": "#E2C48F",
        "brass": "#CDA66A",
        "brass_text": "#CDA66A",
        "model": "#E3A6AE",
        "signal": "#F06A4A",
    },
}

# The surface ramp from docs/design/tokens.css, pale porcelain to deep oxblood.
SURFACE_RAMP = ("#F3E9DC", "#E4CFA9", "#CFA46E", "#A86A4B", "#7E3437", "#5B1726", "#3B0B18")

MOTION = """
@keyframes draw { from { stroke-dashoffset: var(--l); } to { stroke-dashoffset: 0; } }
@keyframes rise { from { opacity: 0; transform: translateY(14px); } }
@keyframes fade { from { opacity: 0; } }
@keyframes grow { from { transform: scaleX(0); } }
@keyframes ring { 0% { opacity: .9; transform: scale(1); } 70%, 100% { opacity: 0; transform: scale(3.2); } }
.draw { stroke-dasharray: var(--l); animation: draw 1.8s cubic-bezier(.25,.7,.2,1) both; }
.rise { animation: rise 1.1s cubic-bezier(.2,.7,.2,1) both; }
.fade { animation: fade 1.2s ease-out both; }
.grow { transform-box: fill-box; transform-origin: center; animation: grow 1.4s cubic-bezier(.2,.7,.2,1) both; }
.ring { transform-box: fill-box; transform-origin: center; animation: ring 3.2s ease-out 3.6s infinite; opacity: 0; }
@media (prefers-reduced-motion: reduce) {
  * { animation: none !important; }
  .ring { display: none; }
}
"""


# --- lettering -------------------------------------------------------------------------


@dataclass(frozen=True)
class Shaped:
    """A line of text converted to one SVG path."""

    d: str
    width: float


@cache
def _font(path: Path) -> tuple[TTFont, hb.Font, int]:
    if not path.exists():
        msg = f"Missing {path.relative_to(ROOT)}; see assets/fonts/README.md"
        raise SystemExit(msg)
    tt = TTFont(path)
    face = hb.Face(hb.Blob.from_file_path(str(path)))
    return tt, hb.Font(face), face.upem


def shape(text: str, path: Path, size: float, x: float, y: float, tracking: float = 0.0) -> Shaped:
    """Lay out ``text`` with kerning and tabular lining figures, baseline at ``y``."""
    tt, font, upem = _font(path)
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(font, buf, {"kern": True, "liga": True, "tnum": True, "lnum": True})
    glyphs = tt.getGlyphSet()
    order = tt.getGlyphOrder()
    scale = size / upem
    pen = SVGPathPen(glyphs, ntos=lambda v: f"{v:.1f}".removesuffix(".0"))
    cursor = 0.0
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions, strict=True):
        gx = x + (cursor + pos.x_offset) * scale
        gy = y - pos.y_offset * scale
        glyphs[order[info.codepoint]].draw(TransformPen(pen, (scale, 0, 0, -scale, gx, gy)))
        cursor += pos.x_advance + tracking * upem
    return Shaped(pen.getCommands(), cursor * scale)


def text(
    s: str,
    font: Path,
    size: float,
    x: float,
    y: float,
    fill: str,
    *,
    anchor: str = "start",
    cls: str = "",
    delay: float = 0.0,
    tracking: float = 0.0,
) -> str:
    """Return an SVG path element for a line of text."""
    width = shape(s, font, size, 0, 0, tracking).width
    x0 = {"start": x, "middle": x - width / 2, "end": x - width}[anchor]
    d = shape(s, font, size, x0, y, tracking).d
    return _el("path", d=d, fill=fill, cls=cls, delay=delay)


def _el(
    tag: str, *, cls: str = "", delay: float = 0.0, length: float = 0.0, **attrs: object
) -> str:
    parts = [f"<{tag}"]
    for key, value in attrs.items():
        parts.append(f' {key.replace("_", "-")}="{value}"')
    if cls:
        parts.append(f' class="{cls}"')
    style = []
    if length:
        # Drawn lines dash by their own length; where CSS variables fail they stay solid.
        style.append(f"--l:{length:.1f}")
    if delay:
        style.append(f"animation-delay:{delay:.2f}s")
    if style:
        parts.append(f' style="{";".join(style)}"')
    parts.append("/>")
    return "".join(parts)


def _length(xs: np.ndarray, ys: np.ndarray) -> float:
    return float(np.hypot(np.diff(xs), np.diff(ys)).sum()) + 1.0


def _poly(xs: np.ndarray, ys: np.ndarray) -> str:
    return "M" + " L".join(f"{a:.1f} {b:.1f}" for a, b in zip(xs, ys, strict=True))


def _svg(width: int, height: int, title: str, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{title}">\n'
        f"<title>{title}</title>\n<style>{MOTION}</style>\n" + "\n".join(body) + "\n</svg>\n"
    )


# --- the surface -----------------------------------------------------------------------

# SSVI (Gatheral and Jacquier 2014) with a power-law phi; eta * (1 + |rho|) = 1.92 <= 2,
# their sufficient condition for no butterfly arbitrage.
RHO, ETA, GAMMA, ATM_VOL = -0.6, 1.2, 0.5, 0.2
EXPIRIES = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)


def ssvi_vol(k: np.ndarray, t: float) -> np.ndarray:
    """Implied volatility from the SSVI total variance at maturity ``t``."""
    theta = ATM_VOL**2 * t
    phi = ETA * theta**-GAMMA * (1 + theta) ** (GAMMA - 1)
    w = 0.5 * theta * (1 + RHO * phi * k + np.sqrt((phi * k + RHO) ** 2 + 1 - RHO**2))
    return np.sqrt(w / t)


# --- pictures --------------------------------------------------------------------------


def hero(edition: str) -> str:
    """Oxblood field, wordmark, and nine smiles drawing themselves in."""
    c = PALETTES[edition]
    w, h = 1280, 440
    body = [_el("rect", width=w, height=h, fill=c["field"])]

    # Masthead line, as on the cover of a research note.
    body.append(_el("rect", x=64, y=56, width=1152, height=1, fill=c["brass"], cls="grow"))
    body.append(
        text(
            "Quantitative finance in Python",
            SANS_MEDIUM,
            13,
            64,
            42,
            c["gilt"],
            cls="fade",
            delay=0.2,
            tracking=0.04,
        )
    )
    body.append(
        text(
            f"BSD 3-Clause · Pre-release · Edition {EDITION}",
            SANS,
            13,
            1216,
            42,
            c["gilt"],
            anchor="end",
            cls="fade",
            delay=0.3,
        )
    )

    body.append(text("Vollum", SERIF, 124, 60, 236, c["on_field"], cls="rise", delay=0.15))
    body.append(
        text(
            "Arbitrage-free volatility surfaces,",
            SERIF_TEXT,
            30,
            64,
            298,
            c["on_field"],
            cls="rise",
            delay=0.45,
        )
    )
    body.append(
        text(
            "in a few lines of Python.",
            SERIF_TEXT,
            30,
            64,
            338,
            c["on_field"],
            cls="rise",
            delay=0.55,
        )
    )

    # Ridgeline of smiles: back to front, each masked by the field below it.
    k = np.linspace(-0.32, 0.3, 160)
    x0, x1, y_front, step, amp = 640, 1216, 352, 26, 520
    xs = x0 + (k - k[0]) / (k[-1] - k[0]) * (x1 - x0)
    n = len(EXPIRIES)
    for i in reversed(range(n)):
        ys = y_front - i * step - amp * (ssvi_vol(k, EXPIRIES[i]) - ATM_VOL)
        front = i == 0
        area = _poly(xs, ys) + f" L{x1:.1f} {h} L{x0:.1f} {h} Z"
        body.append(_el("path", d=area, fill=c["field"]))
        body.append(
            _el(
                "path",
                d=_poly(xs, ys),
                fill="none",
                stroke=c["gilt"] if front else c["brass"],
                stroke_width=2.2 if front else 1.1,
                stroke_opacity=1 if front else round(0.45 + 0.05 * (n - i), 2),
                stroke_linecap="round",
                cls="draw",
                length=_length(xs, ys),
                delay=0.5 + 0.16 * (n - 1 - i),
            )
        )
    # One brass mark: the at-the-money point of the front smile.
    atm_x = x0 + (0 - k[0]) / (k[-1] - k[0]) * (x1 - x0)
    atm_y = y_front - amp * (float(ssvi_vol(np.array([0.0]), EXPIRIES[0])[0]) - ATM_VOL)
    body.append(
        _el("circle", cx=f"{atm_x:.1f}", cy=f"{atm_y:.1f}", r=5, fill=c["gilt"], cls="ring")
    )
    body.append(
        _el(
            "circle",
            cx=f"{atm_x:.1f}",
            cy=f"{atm_y:.1f}",
            r=5,
            fill=c["gilt"],
            cls="fade",
            delay=2.6,
        )
    )
    body.append(
        text(
            "At the money",
            SANS,
            13,
            atm_x,
            atm_y + 28,
            c["gilt"],
            anchor="middle",
            cls="fade",
            delay=2.8,
        )
    )
    body.append(
        text(
            "Nine SSVI smiles, three months to three years, free of butterfly arbitrage",
            SANS,
            13,
            1216,
            416,
            c["gilt"],
            anchor="end",
            cls="fade",
            delay=2.4,
        )
    )
    svg = _svg(w, h, "Vollum: arbitrage-free volatility surfaces in a few lines of Python", body)
    # The lettering is outlines, so record the edition where tests/test_readme.py can read it.
    return svg.replace("<svg ", f'<svg data-edition="{EDITION}" ', 1)


STEPS = (
    ("Quotes", "chain in"),
    ("Clean", "drop bad quotes"),
    ("Forwards", "put–call parity"),
    ("Implied vol", "Let’s Be Rational"),
    ("Fit", "SVI and SSVI"),
    ("Check", "butterfly, calendar"),
    ("Use", "density, charts"),
)
DONE = {"Quotes", "Clean", "Forwards", "Implied vol", "Fit", "Check", "Use"}
STARTED: set[str] = set()


def pipeline(edition: str) -> str:
    """The seven steps of the library: built in solid brass, under way in outline."""
    c = PALETTES[edition]
    w, h = 1280, 300
    body = [_el("rect", width=w, height=h, fill=c["page"])]
    body.append(
        text("Seven steps from quotes to a surface", SERIF, 34, 64, 70, c["ink"], cls="rise")
    )
    body.append(
        text(
            "Solid brass is built and tested. All seven work today.",
            SANS,
            15,
            64,
            102,
            c["muted"],
            cls="fade",
            delay=0.3,
        )
    )
    y, left, right = 180, 112, 1168
    gap = (right - left) / (len(STEPS) - 1)
    body.append(
        _el(
            "path",
            d=f"M{left} {y} L{right} {y}",
            stroke=c["rule"],
            stroke_width=2,
            fill="none",
            cls="draw",
            length=right - left + 1,
            delay=0.4,
        )
    )
    for i, (name, note) in enumerate(STEPS):
        x = left + i * gap
        delay = 0.6 + 0.18 * i
        done = name in DONE
        started = name in STARTED
        if done:
            body.append(_el("circle", cx=f"{x:.1f}", cy=y, r=9, fill=c["brass"], cls="ring"))
        body.append(
            _el(
                "circle",
                cx=f"{x:.1f}",
                cy=y,
                r=9,
                fill=c["brass"] if done else c["page"],
                stroke=c["brass"] if done or started else c["ink"],
                stroke_width=2,
                cls="fade",
                delay=delay,
            )
        )
        body.append(
            text(
                f"{i + 1}",
                MONO,
                13,
                x,
                y - 24,
                c["brass_text"] if done or started else c["muted"],
                anchor="middle",
                cls="fade",
                delay=delay,
            )
        )
        body.append(
            text(name, SERIF, 21, x, y + 44, c["ink"], anchor="middle", cls="rise", delay=delay)
        )
        body.append(
            text(
                note,
                SANS,
                14,
                x,
                y + 68,
                c["muted"],
                anchor="middle",
                cls="fade",
                delay=delay + 0.1,
            )
        )
    return _svg(
        w,
        h,
        "Seven steps from quotes to a surface, all built and tested: quotes, cleaning, "
        "forwards, implied volatility, the SVI and SSVI fits, the arbitrage checks, and "
        "density and charts",
        body,
    )


def accuracy_data(n: int = 1200) -> tuple[np.ndarray, np.ndarray]:
    """Price random options, recover their volatility, and return the relative errors."""
    rng = np.random.default_rng(20261221)
    z = rng.uniform(-4.0, 4.0, n)
    vol = np.exp(rng.uniform(math.log(0.05), math.log(1.5), n))
    expiry = np.exp(rng.uniform(math.log(1 / 365), math.log(10.0), n))
    k = z * vol * np.sqrt(expiry)
    strike = np.exp(k)
    kind = np.where(k > 0, "call", "put")
    price = vollum.black76_price(1.0, strike, expiry, vol, kind=kind)
    recovered = vollum.implied_vol_black76(price, 1.0, strike, expiry, kind=kind)
    return z, np.abs(recovered - vol) / vol


def accuracy(edition: str) -> str:
    """Scatter of round-trip errors against the 1e-12 tolerance the tests enforce."""
    c = PALETTES[edition]
    z, err = accuracy_data()
    w, h = 1280, 520
    left, right, top, bottom = 136, 1216, 150, 430
    lo, hi = -17.0, -11.0  # log10 of relative error

    def ypos(v: float) -> float:
        return bottom - (v - lo) / (hi - lo) * (bottom - top)

    def xpos(v: float) -> float:
        return left + (v + 4.0) / 8.0 * (right - left)

    worst = float(err.max())
    body = [_el("rect", width=w, height=h, fill=c["page"])]
    body.append(
        text(
            "Every recovered volatility is within a trillionth of the truth",
            SERIF,
            34,
            64,
            70,
            c["ink"],
            cls="rise",
        )
    )
    body.append(
        text(
            f"{len(z):,} random options priced, then inverted by Vollum. "
            f"Worst relative error: {worst:.1e}. The tests fail above 1e-12.",
            SANS,
            15,
            64,
            104,
            c["muted"],
            cls="fade",
            delay=0.3,
        )
    )
    # Hairline grid on y only, labelled in Plex.
    for v in range(-16, -10, 2):
        y = ypos(v)
        body.append(_el("rect", x=left, y=f"{y:.1f}", width=right - left, height=1, fill=c["rule"]))
        body.append(text(f"1e{v}", MONO, 14, left - 16, y + 5, c["muted"], anchor="end"))
    body.append(text("exact", MONO, 14, left - 16, ypos(-17) + 5, c["muted"], anchor="end"))
    body.append(
        _el("rect", x=left, y=f"{ypos(-17):.1f}", width=right - left, height=1, fill=c["ink"])
    )
    for v in range(-4, 5, 2):
        body.append(
            text(
                f"{v:+d}".replace("+0", "0").replace("-", "−"),
                MONO,
                14,
                xpos(v),
                bottom + 32,
                c["muted"],
                anchor="middle",
            )
        )
    body.append(
        text(
            "Distance of the strike from the forward, in standard deviations",
            SANS,
            14,
            (left + right) / 2,
            bottom + 64,
            c["muted"],
            anchor="middle",
        )
    )
    # The tolerance, in brass: the one thing that matters on this chart.
    ty = ypos(-12)
    body.append(
        _el(
            "path",
            d=f"M{left} {ty:.1f} L{right} {ty:.1f}",
            stroke=c["brass"],
            stroke_width=2,
            fill="none",
            cls="draw",
            length=right - left + 1,
            delay=0.5,
        )
    )
    body.append(
        text(
            "Test tolerance",
            SANS_MEDIUM,
            14,
            right,
            ty - 12,
            c["brass_text"],
            anchor="end",
            cls="fade",
            delay=1.2,
        )
    )
    # Points arrive in eight waves, so the CSS stays short.
    rng = np.random.default_rng(7)
    wave = rng.integers(0, 8, len(z))
    jitter = rng.uniform(-6, 6, len(z))
    for g in range(8):
        dots = []
        for zi, ei, ji in zip(z[wave == g], err[wave == g], jitter[wave == g], strict=True):
            ly = math.log10(ei) if ei > 0 else lo
            cy = ypos(max(ly, lo)) + (ji if ei == 0 else 0)
            dots.append(f"M{xpos(zi):.1f} {cy:.1f}h0")
        body.append(
            _el(
                "path",
                d="".join(dots),
                stroke=c["model"],
                stroke_width=4.5,
                stroke_linecap="round",
                stroke_opacity=0.55,
                fill="none",
                cls="fade",
                delay=0.9 + 0.22 * g,
            )
        )
    return _svg(w, h, f"Round-trip implied volatility errors; worst {worst:.1e}", body)


# --- calendar: per-expiry SVI against SSVI on the sample chain ---------------------------


def _ramp(stops: tuple[str, ...], x: float) -> str:
    """A color a fraction x of the way along a ramp of hex stops."""
    rgb = np.array([[int(h[i : i + 2], 16) for i in (1, 3, 5)] for h in stops], dtype=float)
    pos = x * (len(stops) - 1)
    i = min(int(pos), len(stops) - 2)
    mix = rgb[i] + (pos - i) * (rgb[i + 1] - rgb[i])
    return "#" + "".join(f"{round(v):02X}" for v in mix)


def calendar_data() -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, int]:
    """Total variance by expiry on the sample chain, from SVI per expiry and from SSVI."""
    chain = sample_chain().clean(max_age=dt.timedelta(minutes=15))
    vols = vollum.implied_vol(chain, vollum.forwards(chain))
    smiles = [vollum.fit_svi(vols, expiry=e) for e in vols.expiries]
    surface = vollum.fit_ssvi(vols)
    k = np.linspace(-0.4, 1.5, 191)
    svi = np.array([s.params.total_variance(k) for s in smiles])
    ssvi = np.array([surface.params.total_variance(k, t) for t in surface.theta])
    names = [f"{e.astype('datetime64[D]').item():%b %Y}" for e in vols.expiries]
    crossed = len(vollum.check_calendar(smiles).failures)
    return names, k, svi, ssvi, crossed


def calendar(edition: str) -> str:
    """Side by side: SVI fitted one expiry at a time crosses itself; SSVI cannot."""
    c = PALETTES[edition]
    names, k, svi, ssvi, crossed = calendar_data()
    w, h = 1280, 600
    top, bottom = 196, 500
    lo, hi = 0.0, 0.05
    panels = ((64, 560), (690, 1186))
    stops = tuple(SURFACE_RAMP)
    shades = (
        np.linspace(0.55, 0.0, len(names))
        if edition == "dark"
        else np.linspace(0.35, 1.0, len(names))
    )
    colors = [_ramp(stops, x) for x in shades]

    def ypos(v: np.ndarray | float) -> np.ndarray | float:
        return bottom - (np.asarray(v) - lo) / (hi - lo) * (bottom - top)

    body = [_el("rect", width=w, height=h, fill=c["page"])]
    body.append(
        text(
            "Fitted one by one, the smiles cross. Fitted together, they cannot.",
            SERIF,
            34,
            64,
            70,
            c["ink"],
            cls="rise",
        )
    )
    body.append(
        text(
            "Total variance on Vollum’s sample chain, one line per expiry, longest at the top. "
            "Red marks calendar arbitrage.",
            SANS,
            15,
            64,
            104,
            c["muted"],
            cls="fade",
            delay=0.3,
        )
    )
    headings = (
        f"SVI, one expiry at a time: {crossed} of {len(names) - 1} pairs cross",
        "SSVI, all expiries at once: none cross",
    )
    for p, ((left, right), curves, heading) in enumerate(
        zip(panels, (svi, ssvi), headings, strict=True)
    ):

        def xpos(
            v: np.ndarray | float, left: float = left, right: float = right
        ) -> np.ndarray | float:
            return left + (np.asarray(v) - k[0]) / (k[-1] - k[0]) * (right - left)

        body.append(text(heading, SANS_MEDIUM, 17, left, top - 34, c["ink"], cls="fade", delay=0.4))
        for v in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05):
            y = float(ypos(v))
            fill = c["ink"] if v == 0.0 else c["rule"]
            body.append(_el("rect", x=left, y=f"{y:.1f}", width=right - left, height=1, fill=fill))
            if p == 0:
                body.append(text(f"{v:.2f}", MONO, 14, left - 12, y + 5, c["muted"], anchor="end"))
        for v in (0.0, 0.5, 1.0, 1.5):
            body.append(
                text(f"{v:g}", MONO, 14, float(xpos(v)), bottom + 30, c["muted"], anchor="middle")
            )
        body.append(
            text(
                "Log-moneyness, ln(K / F)",
                SANS,
                14,
                (left + right) / 2,
                bottom + 60,
                c["muted"],
                anchor="middle",
            )
        )
        clip = f"clip-{edition}-{p}"
        body.append(
            f'<clipPath id="{clip}"><rect x="{left}" y="{top - 8}" '
            f'width="{right - left}" height="{bottom - top + 8}"/></clipPath>'
        )
        ends = []
        for i, (wv, color) in enumerate(zip(curves, colors, strict=True)):
            xs, ys = xpos(k), ypos(wv)
            body.append(
                _el(
                    "path",
                    d=_poly(xs, ys),
                    stroke=color,
                    stroke_width=2.5,
                    fill="none",
                    clip_path=f"url(#{clip})",
                    cls="draw",
                    length=_length(xs, ys),
                    delay=0.6 + 0.15 * i,
                )
            )
            if i > 0:
                below = wv < curves[i - 1]
                runs = np.flatnonzero(np.diff(np.concatenate([[0], below.astype(int), [0]])))
                for start, stop in zip(runs[::2], runs[1::2], strict=True):
                    seg = slice(start, stop)
                    body.append(
                        _el(
                            "path",
                            d=_poly(xs[seg], ys[seg]),
                            stroke=c["signal"],
                            stroke_width=5,
                            stroke_linecap="round",
                            fill="none",
                            clip_path=f"url(#{clip})",
                            cls="fade",
                            delay=2.4,
                        )
                    )
            ends.append(float(ys[-1]))
        # Label each line where it ends, nudged apart so that none overlap.
        order = np.argsort(ends)[::-1]
        placed: list[float] = []
        for i in order:
            y = ends[i] if not placed else min(ends[i], placed[-1] - 18)
            placed.append(y)
        shift = float(np.mean([placed[j] - ends[i] for j, i in enumerate(order)]))
        for j, i in enumerate(order):
            body.append(
                text(
                    names[i],
                    SANS,
                    14,
                    right + 10,
                    placed[j] - shift + 5,
                    colors[i],
                    cls="fade",
                    delay=1.6,
                )
            )
    return _svg(
        w,
        h,
        f"Total variance by expiry on the sample chain. Fitted one expiry at a time, "
        f"{crossed} of {len(names) - 1} pairs of smiles cross, which is calendar arbitrage; "
        "the SSVI surface fitted to all expiries at once has no crossings.",
        body,
    )


def divider(edition: str) -> str:
    """A brass hairline with an oxblood lozenge, opening from the center."""
    c = PALETTES[edition]
    w, h = 1280, 32
    mid = w / 2
    lozenge = c["model"] if edition == "dark" else c["field"]
    body = [
        _el("rect", x=64, y=15.5, width=w - 128, height=1, fill=c["brass"], cls="grow"),
        _el(
            "path",
            d=f"M{mid} 8 L{mid + 8} 16 L{mid} 24 L{mid - 8} 16 Z",
            fill=lozenge,
            cls="fade",
            delay=0.6,
        ),
    ]
    return _svg(w, h, "", body).replace(' role="img" aria-label=""', ' aria-hidden="true"')


def main() -> None:
    """Write every picture in both editions."""
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draw in (
        ("hero", hero),
        ("pipeline", pipeline),
        ("accuracy", accuracy),
        ("calendar", calendar),
        ("divider", divider),
    ):
        for edition in PALETTES:
            path = OUT / f"{name}-{edition}.svg"
            path.write_text(draw(edition), encoding="utf-8")
            print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
