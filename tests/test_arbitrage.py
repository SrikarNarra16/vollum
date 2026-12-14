"""Butterfly arbitrage: Durrleman's condition and the SVI scan."""

from __future__ import annotations

import json
import math

import mpmath as mp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import vollum as vl

VOGT = vl.RawSVI(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
"""Gatheral and Jacquier (2014), example 3.1: arbitrage, though variance and wings are fine."""


def test_g_is_one_for_a_flat_smile() -> None:
    k = np.array([-1.0, 0.0, 2.0])
    np.testing.assert_array_equal(vl.durrleman_g(k, 0.04, 0.0, 0.0), [1.0, 1.0, 1.0])


def test_g_is_nan_without_positive_variance() -> None:
    g = vl.durrleman_g([0.0, 0.0], [0.0, -0.1], 0.0, 0.0)
    assert np.isnan(g).all()


def test_g_matches_the_formula() -> None:
    k, w, dw, d2w = 0.2, 0.05, 0.1, 0.4
    want = (1 - k * dw / (2 * w)) ** 2 - dw**2 / 4 * (1 / w + 0.25) + d2w / 2
    assert float(vl.durrleman_g(k, w, dw, d2w)) == pytest.approx(want, rel=1e-15)


@pytest.mark.parametrize(
    "smile",
    [
        vl.RawSVI(a=0.02, b=0.15, rho=-0.6, m=0.03, sigma=0.12),
        vl.RawSVI(a=0.04, b=0.4, rho=0.3, m=-0.1, sigma=0.05),
        VOGT,
    ],
)
def test_g_is_the_density_of_the_smile(smile: vl.RawSVI) -> None:
    """Breeden–Litzenberger: d2C/dK2 = g(k) phi(d-) / (K sqrt(w)), forward 1."""

    def w(k: mp.mpf) -> mp.mpf:
        x = k - smile.m
        return smile.a + smile.b * (smile.rho * x + mp.sqrt(x * x + smile.sigma**2))

    def call(strike: mp.mpf) -> mp.mpf:
        k = mp.log(strike)
        s = mp.sqrt(w(k))
        return mp.ncdf(-k / s + s / 2) - strike * mp.ncdf(-k / s - s / 2)

    for k in (-0.5, -0.1, 0.0, 0.4, 0.9, 1.2):
        strike = math.exp(k)
        total = float(w(mp.mpf(k)))
        d_minus = -k / math.sqrt(total) - math.sqrt(total) / 2
        g = float(smile.durrleman_g(k))
        density = g * math.exp(-0.5 * d_minus**2) / (math.sqrt(2 * math.pi * total) * strike)
        assert density == pytest.approx(float(mp.diff(call, strike, 2)), rel=1e-10, abs=1e-14)


def test_vogts_smile_has_arbitrage_where_g_is_negative() -> None:
    report = VOGT.check_arbitrage(forward=100.0)
    assert not report.ok
    assert report.variance_ok
    assert report.wings_ok
    assert not report.density_ok
    ((lo, hi),) = report.intervals

    # Independent check: the roots of g and its minimum, in 50-digit arithmetic.
    def g(k: mp.mpf) -> mp.mpf:
        x = k - VOGT.m
        root = mp.sqrt(x * x + VOGT.sigma**2)
        w = VOGT.a + VOGT.b * (VOGT.rho * x + root)
        dw = VOGT.b * (VOGT.rho + x / root)
        d2w = VOGT.b * VOGT.sigma**2 / root**3
        return (1 - k * dw / (2 * w)) ** 2 - dw**2 / 4 * (1 / w + mp.mpf(1) / 4) + d2w / 2

    assert lo == pytest.approx(float(mp.findroot(g, 0.64)), abs=1e-9)
    assert hi == pytest.approx(float(mp.findroot(g, 1.26)), abs=1e-9)
    k_min = mp.findroot(lambda k: mp.diff(g, k), 0.88)
    assert report.argmin == pytest.approx(float(k_min), abs=1e-6)
    assert report.min_g == pytest.approx(float(g(k_min)), rel=1e-9)
    assert report.min_g < -0.03
    ((k_lo, k_hi),) = report.strike_intervals
    assert k_lo == pytest.approx(100.0 * math.exp(lo))
    assert k_hi == pytest.approx(100.0 * math.exp(hi))
    text = str(report)
    assert text.startswith("Butterfly arbitrage.")
    assert "strikes 190.11 to 351.46" in text
    assert report.to_dict()["intervals"] == [[lo, hi]]


def _ssvi(theta: float, phi: float, rho: float) -> vl.RawSVI:
    """One slice of an SSVI surface, as raw SVI (Gatheral and Jacquier 2014, lemma 3.2)."""
    return vl.RawSVI(
        a=0.5 * theta * (1 - rho * rho),
        b=0.5 * theta * phi,
        rho=rho,
        m=-rho / phi,
        sigma=math.sqrt(1 - rho * rho) / phi,
    )


@settings(max_examples=200)
@given(
    theta=st.floats(1e-3, 2.0),
    rho=st.floats(-0.99, 0.99),
    share=st.floats(0.01, 0.999),
)
def test_ssvi_slices_inside_theorem_4_2_are_free_of_arbitrage(
    theta: float, rho: float, share: float
) -> None:
    """θφ(1+|ρ|) < 4 and θφ²(1+|ρ|) ≤ 4 rule out butterfly arbitrage."""
    bound = 4.0 / (theta * (1 + abs(rho)))
    phi = share * min(bound, math.sqrt(bound))
    report = _ssvi(theta, phi, rho).check_arbitrage()
    assert report.ok, str(report)
    assert report.min_g >= -report.tolerance


@given(theta=st.floats(0.1, 2.0), rho=st.floats(-0.99, 0.99), excess=st.floats(1.001, 3.0))
def test_steep_wings_are_arbitrage(theta: float, rho: float, excess: float) -> None:
    phi = excess * 4.0 / (theta * (1 + abs(rho)))
    report = _ssvi(theta, phi, rho).check_arbitrage()
    assert not report.ok
    assert not report.wings_ok
    lo, hi = report.intervals[0 if rho < 0 else -1]
    assert (lo == -math.inf) if rho < 0 else (hi == math.inf)
    assert "both must be below 2" in str(report)


def test_negative_variance_is_reported() -> None:
    report = vl.RawSVI(a=-0.05, b=0.1, rho=0.0, m=0.0, sigma=0.1).check_arbitrage()
    assert not report.ok
    assert not report.variance_ok
    assert report.min_total_variance == pytest.approx(-0.04)
    assert "Total variance falls to -0.04" in str(report)


def test_clean_report_reads_well() -> None:
    report = vl.RawSVI(a=0.02, b=0.15, rho=-0.6, m=0.03, sigma=0.12).check_arbitrage()
    assert report.ok
    assert report.intervals == ()
    assert str(report).startswith("No butterfly arbitrage: g stays at or above")
    assert repr(report).startswith("ButterflyReport(ok=True, min_g=")
    with pytest.raises(ValueError, match="no forward"):
        _ = report.strike_intervals
    with pytest.raises(ValueError, match="tolerance"):
        VOGT.check_arbitrage(tolerance=-1.0)


def test_tolerance_absorbs_rounding_only() -> None:
    assert not VOGT.check_arbitrage(tolerance=0.03).ok
    assert VOGT.check_arbitrage(tolerance=0.04).density_ok


def test_report_survives_json() -> None:
    steep = _ssvi(1.0, 5.0, 0.5).check_arbitrage(forward=50.0)
    data = json.loads(json.dumps(steep.to_dict()))
    assert data["intervals"][-1][1] == math.inf
    assert data["forward"] == 50.0
    assert np.isfinite(np.array(data["wing_slopes"])).all()
