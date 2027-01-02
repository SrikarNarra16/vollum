"""The website's numbers come from the library, and the Pages build keeps old links working.

The charts on the website are drawn in the browser from numbers written into
``site/vollum-math.js``: the SSVI fit to the sample chain, with its forwards and
at-the-money vols, and the mid vols of the quotes it was fitted to. These tests refit
the sample chain and check that every one of those numbers is still what Vollum gives.
They are skipped where ``site/`` is absent, as in an sdist.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pytest

import vollum as vl
from vollum.data import SAMPLE_SSVI, sample_chain

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"

pytestmark = pytest.mark.skipif(not SITE.joinpath("index.html").exists(), reason="no site here")


@pytest.fixture(scope="module")
def fitted() -> tuple[vl.ImpliedVols, vl.SSVISurface]:
    chain = sample_chain().clean(max_age=dt.timedelta(minutes=15))
    vols = vl.implied_vol(chain, vl.forwards(chain))
    return vols, vl.fit_ssvi(vols)


@pytest.fixture(scope="module")
def page_numbers() -> dict[str, object]:
    text = (SITE / "vollum-math.js").read_text(encoding="utf-8")
    quotes = re.search(r"const QUOTES = (\{.*?\});", text)
    fit = re.search(r"rho: (-?[\d.]+), eta: ([\d.]+), gamma: ([\d.]+), quotes: (\d+)", text)
    rows = re.findall(r'\["(\d{4}-\d\d-\d\d)", ([\d.]+), ([\d.]+)\]', text)
    assert quotes is not None
    assert fit is not None
    assert len(rows) == 6
    return {
        "quotes": json.loads(quotes[1]),
        "rho": float(fit[1]),
        "eta": float(fit[2]),
        "gamma": float(fit[3]),
        "n": int(fit[4]),
        "rows": [(e, float(f), float(a)) for e, f, a in rows],
    }


def test_site_fit_is_the_library_fit(
    fitted: tuple[vl.ImpliedVols, vl.SSVISurface], page_numbers: dict[str, object]
) -> None:
    _, surface = fitted
    phi = surface.params.phi
    assert isinstance(phi, vl.PowerLawPhi)
    assert surface.params.rho == pytest.approx(page_numbers["rho"], abs=5e-5)
    assert phi.eta == pytest.approx(page_numbers["eta"], abs=5e-4)
    assert phi.gamma == pytest.approx(page_numbers["gamma"], abs=5e-5)
    assert surface.n_quotes == page_numbers["n"]
    expiries = np.datetime_as_string(surface.expiry, unit="D").tolist()
    rows = page_numbers["rows"]
    assert isinstance(rows, list)
    assert expiries == [e for e, _, _ in rows]
    np.testing.assert_allclose(surface.forward, [f for _, f, _ in rows], atol=0.006)
    np.testing.assert_allclose(surface.atm_vol, [a for _, _, a in rows], atol=6e-5)


def test_site_quotes_are_the_quotes_the_fit_used(
    fitted: tuple[vl.ImpliedVols, vl.SSVISurface], page_numbers: dict[str, object]
) -> None:
    vols, surface = fitted
    quotes = page_numbers["quotes"]
    assert isinstance(quotes, dict)
    used = np.isfinite(vols.vol)
    total = 0
    for expiry in surface.expiry:
        key = np.datetime_as_string(expiry, unit="D")
        here = used & (vols.expiry == expiry)
        order = np.argsort(vols.strike[here])
        page = sorted(quotes[key])
        assert [k for k, _ in page] == vols.strike[here][order].tolist(), key
        np.testing.assert_allclose([v for _, v in page], vols.vol[here][order], atol=2e-4)
        total += len(page)
    assert total == surface.n_quotes


def test_cover_shader_draws_the_sample_surface() -> None:
    """The cover's shader hard-codes the surface the sample chain was priced from."""
    shader = (SITE / "fx.js").read_text(encoding="utf-8")
    phi = SAMPLE_SSVI.phi
    assert isinstance(phi, vl.PowerLawPhi)
    rho, eta, gamma = SAMPLE_SSVI.rho, phi.eta, phi.gamma
    assert "0.21 - 0.035 * exp(-t / 0.35)" in shader  # sample_atm_vol
    assert f"{eta} * pow(th, -{gamma}) * pow(1.0 + th, {gamma - 1:.1f})" in shader
    assert f"phi * k - {abs(rho)}" in shader
    assert f"sqrt(x * x + {1 - rho * rho:.2f})" in shader


def _build_site_module() -> object:
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "scripts" / "build_site.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pages_build_keeps_old_docs_addresses(tmp_path: Path) -> None:
    docs = tmp_path / "html"
    for page in ("index.html", "guide/surface-from-scratch.html", "search.html", "_static/a.html"):
        (docs / page).parent.mkdir(parents=True, exist_ok=True)
        (docs / page).write_text(f"<p>{page}</p>", encoding="utf-8")
    out = tmp_path / "site"
    moved = _build_site_module().build(docs, out)  # type: ignore[attr-defined]

    assert "Volatility surfaces you can trust" in (out / "index.html").read_text(encoding="utf-8")
    assert (out / "docs" / "index.html").read_text(encoding="utf-8") == "<p>index.html</p>"
    assert moved == ["guide/surface-from-scratch.html", "search.html"]
    essay = (out / "guide" / "surface-from-scratch.html").read_text(encoding="utf-8")
    assert 'url=../docs/guide/surface-from-scratch.html"' in essay
    assert "location.hash" in essay
    assert not (out / "_static").exists()
    assets = ("fonts/SourceSerif4-Regular.woff2", "art/calendar-dark.svg", "favicon.svg")
    for asset in assets:
        assert (out / "assets" / asset).is_file(), asset


def test_site_links_stay_inside_the_site() -> None:
    """Links to the docs are relative, so the site works wherever Pages serves it."""
    html = (SITE / "index.html").read_text(encoding="utf-8")
    assert "srikarnarra16.github.io/vollum/docs" not in html
    for target in re.findall(r'href="docs/([^"#]+)"', html):
        source = ROOT / "docs" / Path(target).with_suffix(".md")
        notebook = source.with_suffix(".ipynb")
        assert target == "index.html" or source.exists() or notebook.exists(), target
