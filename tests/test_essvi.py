"""Tests for extended SSVI: slices, the surface between them, and the slice-by-slice fit."""

from __future__ import annotations

import datetime as dt
import json
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import vollum as vl
from vollum.data import sample_chain

from .conftest import VALUATION, synthetic_chain

EXPIRIES = np.array(["2027-02-19", "2027-04-16", "2027-09-17", "2028-01-14"], dtype="datetime64[s]")
DAYS = np.array([35, 91, 245, 364])
YEARS = DAYS / 365.0
FORWARDS = np.array([4830.0, 4850.0, 4890.0, 4930.0])
DISCOUNTS = np.array([0.996, 0.99, 0.975, 0.962])
SLICES = (
    vl.ESSVISlice(theta=0.0034, rho=-0.75, psi=0.055),
    vl.ESSVISlice(theta=0.0088, rho=-0.7, psi=0.09),
    vl.ESSVISlice(theta=0.0245, rho=-0.62, psi=0.15),
    vl.ESSVISlice(theta=0.0380, rho=-0.55, psi=0.19),
)


def _surface(slices: tuple[vl.ESSVISlice, ...] = SLICES) -> vl.ESSVISurface:
    return vl.ESSVISurface(
        valuation=VALUATION, expiry=EXPIRIES, forward=FORWARDS, discount=DISCOUNTS, slices=slices
    )


# --- One slice --------------------------------------------------------------------------


def test_slice_parameters_are_checked() -> None:
    with pytest.raises(ValueError, match="theta must be positive"):
        vl.ESSVISlice(theta=0.0, rho=0.0, psi=0.1)
    with pytest.raises(ValueError, match="rho must be strictly between"):
        vl.ESSVISlice(theta=0.04, rho=1.0, psi=0.1)
    with pytest.raises(ValueError, match="psi must be positive"):
        vl.ESSVISlice(theta=0.04, rho=0.0, psi=-0.1)
    with pytest.raises(ValueError, match="must be finite"):
        vl.ESSVISlice(theta=math.nan, rho=0.0, psi=0.1)
    assert vl.ESSVISlice.from_dict(SLICES[1].to_dict()) == SLICES[1]


@pytest.mark.parametrize("piece", SLICES)
def test_slice_smile_is_the_same_total_variance(piece: vl.ESSVISlice) -> None:
    k = np.linspace(-2.5, 1.5, 401)
    np.testing.assert_allclose(piece.smile().total_variance(k), piece.total_variance(k), rtol=1e-13)
    _, dw, d2w = piece.derivatives(k)
    _, rdw, rd2w = piece.smile().derivatives(k)
    np.testing.assert_allclose(dw, rdw, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(d2w, rd2w, rtol=1e-12)
    assert float(piece.total_variance(0.0)) == pytest.approx(piece.theta, rel=1e-15)
    assert float(piece.derivatives(0.0)[1]) == pytest.approx(piece.rho * piece.psi, rel=1e-14)


def test_butterfly_bounds() -> None:
    assert vl.ESSVISlice(theta=0.04, rho=-0.5, psi=0.32).free_of_butterfly_arbitrage
    # psi <= 2 sqrt(theta / (1 + |rho|)) = 0.3266 fails just above it.
    assert not vl.ESSVISlice(theta=0.04, rho=-0.5, psi=0.33).free_of_butterfly_arbitrage
    # psi < 4 / (1 + |rho|) binds for a large theta.
    assert vl.ESSVISlice(theta=10.0, rho=0.0, psi=3.99).free_of_butterfly_arbitrage
    assert not vl.ESSVISlice(theta=10.0, rho=0.0, psi=4.01).free_of_butterfly_arbitrage


def test_calendar_conditions() -> None:
    a = vl.ESSVISlice(theta=0.01, rho=-0.6, psi=0.1)
    assert a.free_of_calendar_arbitrage_before(vl.ESSVISlice(theta=0.02, rho=-0.5, psi=0.13))
    # Smaller theta, smaller psi, or a wing that gets flatter each fail.
    assert not a.free_of_calendar_arbitrage_before(vl.ESSVISlice(theta=0.009, rho=-0.6, psi=0.1))
    assert not a.free_of_calendar_arbitrage_before(vl.ESSVISlice(theta=0.02, rho=-0.6, psi=0.09))
    assert not a.free_of_calendar_arbitrage_before(vl.ESSVISlice(theta=0.02, rho=0.2, psi=0.11))


def test_wing_slopes_alone_do_not_stop_a_crossing() -> None:
    # Both wing slopes hold (the left ones are equal) and theta rises, yet psi/theta
    # rises and the second alternative fails, and the slices do cross in the left wing.
    a = vl.ESSVISlice(theta=0.03125, rho=0.0, psi=0.1767766952966369)
    b = vl.ESSVISlice(theta=0.046875, rho=0.5, psi=0.3535533905932738)
    assert b.psi * (1.0 - b.rho) == pytest.approx(a.psi * (1.0 - a.rho), rel=1e-15)
    assert not a.free_of_calendar_arbitrage_before(b)
    e = np.array(["2027-02-01", "2027-03-03"], dtype="datetime64[s]")
    pair = vl.arbitrage.calendar_pair(a.smile(), b.smile(), expiries=(e[0], e[1]), tolerance=1e-10)
    assert not pair.ok


def test_the_second_calendar_alternative_is_accepted() -> None:
    # psi/theta rises, but (rho1 - c rho2)^2 <= (p - 1)(c^2 / p - 1) holds.
    a = vl.ESSVISlice(theta=0.01, rho=-0.3, psi=0.05)
    b = vl.ESSVISlice(theta=0.03, rho=-0.3, psi=0.2)
    p, c = b.theta / a.theta, b.psi / a.psi
    assert b.psi / b.theta > a.psi / a.theta
    assert (a.rho - c * b.rho) ** 2 <= (p - 1.0) * (c * c / p - 1.0)
    assert a.free_of_calendar_arbitrage_before(b)
    e = np.array(["2027-02-01", "2027-03-03"], dtype="datetime64[s]")
    assert vl.arbitrage.calendar_pair(
        a.smile(), b.smile(), expiries=(e[0], e[1]), tolerance=1e-10
    ).ok


# --- The surface --------------------------------------------------------------------------


def test_reduces_to_ssvi_with_one_skew() -> None:
    phi = vl.PowerLawPhi(eta=1.2, gamma=0.35)
    theta = np.array([0.0034, 0.0088, 0.0245, 0.0380])
    ssvi = vl.SSVISurface(VALUATION, EXPIRIES, FORWARDS, DISCOUNTS, theta, vl.SSVI(-0.65, phi))
    slices = tuple(vl.ESSVISlice(theta=t, rho=-0.65, psi=t * float(phi(t))) for t in theta.tolist())
    essvi = _surface(slices)
    strikes = np.linspace(3000.0, 7000.0, 81)[:, None]
    np.testing.assert_allclose(
        essvi.total_variance(strikes, EXPIRIES), ssvi.total_variance(strikes, EXPIRIES), rtol=1e-13
    )
    k = np.linspace(-1.5, 1.0, 51)
    for e in EXPIRIES:
        np.testing.assert_allclose(
            essvi.smile(e).total_variance(k), ssvi.smile(e).total_variance(k), rtol=1e-13
        )


def test_term_structure_between_and_beyond_the_slices() -> None:
    surface = _surface()
    np.testing.assert_allclose(surface.time, YEARS, rtol=1e-15)
    f, d, theta, rho, psi = surface.at(EXPIRIES)
    np.testing.assert_allclose(f, FORWARDS, rtol=1e-15)
    np.testing.assert_allclose(d, DISCOUNTS, rtol=1e-15)
    np.testing.assert_allclose(theta, surface.theta, rtol=1e-15)
    np.testing.assert_allclose(rho, surface.rho, rtol=1e-14)
    np.testing.assert_allclose(psi, surface.psi, rtol=1e-15)

    # Halfway in time between two slices: theta, psi and rho * psi halfway (Corbetta et al.).
    mid = "2027-03-19"  # 63 days, halfway between 35 and 91
    f, d, theta, rho, psi = (float(v) for v in surface.at(mid))
    a, b = SLICES[0], SLICES[1]
    assert theta == pytest.approx(0.5 * (a.theta + b.theta), rel=1e-14)
    assert psi == pytest.approx(0.5 * (a.psi + b.psi), rel=1e-14)
    assert rho * psi == pytest.approx(0.5 * (a.rho * a.psi + b.rho * b.psi), rel=1e-14)
    assert f == pytest.approx(math.sqrt(FORWARDS[0] * FORWARDS[1]), rel=1e-14)
    assert d == pytest.approx(math.sqrt(DISCOUNTS[0] * DISCOUNTS[1]), rel=1e-14)

    # Before the first slice, theta and psi shrink with time and rho is held; the
    # at-the-money vol stays that of the first slice.
    early = surface.slice("2027-01-22")
    share = 7 / 35
    assert early.theta == pytest.approx(a.theta * share, rel=1e-14)
    assert early.psi == pytest.approx(a.psi * share, rel=1e-14)
    assert early.rho == pytest.approx(a.rho, rel=1e-14)
    assert math.sqrt(early.theta / (7 / 365)) == pytest.approx(surface.atm_vol[0], rel=1e-14)

    # After the last, the at-the-money vol, rho and psi are held.
    late = surface.slice("2029-01-15")
    last = SLICES[-1]
    assert math.sqrt(late.theta / (731 / 365)) == pytest.approx(surface.atm_vol[-1], rel=1e-14)
    assert (late.rho, late.psi) == pytest.approx((last.rho, last.psi), rel=1e-14)

    # Nothing at or before the valuation time.
    assert np.isnan(surface.at("2027-01-15")).all()
    assert np.isnan(surface.vol(4800.0, "2027-01-10"))
    with pytest.raises(ValueError, match="not after valuation"):
        surface.smile("2027-01-10")


def test_vol_broadcasts_strikes_against_expiries() -> None:
    surface = _surface()
    strikes = np.array([4000.0, 4850.0, 5600.0])[:, None]
    vol = surface.vol(strikes, EXPIRIES)
    assert vol.shape == (3, 4)
    for j in range(EXPIRIES.size):
        k = np.log(strikes[:, 0] / FORWARDS[j])
        np.testing.assert_allclose(
            vol[:, j] ** 2 * YEARS[j], SLICES[j].total_variance(k), rtol=1e-13
        )


def test_density_integrates_to_one_with_the_forward_as_mean() -> None:
    surface = _surface()
    for e in ["2027-03-19", EXPIRIES[2], "2028-06-15"]:
        density = surface.density(e)
        assert np.all(density.pdf >= 0.0)
        assert float(density.cdf[-1] - density.cdf[0]) == pytest.approx(1.0, abs=5e-4)
    strikes = np.linspace(4000.0, 5600.0, 9)
    assert surface.density(EXPIRIES[1], strikes).strike.tolist() == strikes.tolist()


def test_surface_is_validated() -> None:
    with pytest.raises(ValueError, match="one entry per expiry"):
        vl.ESSVISurface(VALUATION, EXPIRIES, FORWARDS, DISCOUNTS, SLICES[:3])
    with pytest.raises(TypeError, match="ESSVISlice"):
        vl.ESSVISurface(VALUATION, EXPIRIES[:1], FORWARDS[:1], DISCOUNTS[:1], ({"theta": 1},))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strictly increasing"):
        vl.ESSVISurface(VALUATION, EXPIRIES[::-1], FORWARDS, DISCOUNTS, SLICES)
    with pytest.raises(ValueError, match="after the valuation"):
        vl.ESSVISurface("2027-03-01", EXPIRIES, FORWARDS, DISCOUNTS, SLICES)
    with pytest.raises(ValueError, match="forward must be positive"):
        vl.ESSVISurface(VALUATION, EXPIRIES, -FORWARDS, DISCOUNTS, SLICES)
    with pytest.raises(ValueError, match="tolerance"):
        _surface().check_arbitrage(tolerance=-1.0)


def test_round_trips_through_dict_and_json() -> None:
    surface = _surface()
    again = vl.ESSVISurface.from_dict(json.loads(json.dumps(surface.to_dict())))
    assert again.expiry.tolist() == surface.expiry.tolist()
    assert again.slices == surface.slices
    np.testing.assert_array_equal(again.forward, surface.forward)
    np.testing.assert_array_equal(again.discount, surface.discount)
    assert repr(surface).startswith("ESSVISurface(4 expiries, 2027-02-19 to 2028-01-14;")
    assert "2027-09-17" in str(surface)


# --- No arbitrage -------------------------------------------------------------------------


@st.composite
def _slices(draw: st.DrawFn) -> tuple[vl.ESSVISlice, ...]:
    """Slices inside the butterfly bounds and the calendar conditions with psi/theta falling."""
    n = draw(st.integers(1, 5))
    rho = draw(st.floats(-0.95, 0.95))
    theta = draw(st.floats(1e-4, 0.05))
    s = 1.0 + abs(rho)
    top = min(4.0 / s, 2.0 * math.sqrt(theta / s))
    psi = top * draw(st.floats(0.05, 0.999))
    out = [vl.ESSVISlice(theta=theta, rho=rho, psi=psi)]
    for _ in range(n - 1):
        prev = out[-1]
        lever = prev.rho * prev.psi
        rho = draw(st.floats(-0.95, 0.95))
        floor = max((prev.psi + lever) / (1.0 + rho), (prev.psi - lever) / (1.0 - rho))
        s = 1.0 + abs(rho)
        if floor * s >= 4.0 * (1.0 - 1e-9):
            rho = prev.rho
            floor, s = prev.psi, 1.0 + abs(rho)
        least = max(prev.theta, 0.25 * floor * floor * s, prev.theta * floor / prev.psi)
        theta = least + draw(st.floats(0.0, 0.1))
        top = min(4.0 * (1.0 - 1e-9) / s, 2.0 * math.sqrt(theta / s), prev.psi * theta / prev.theta)
        psi = floor + (top - floor) * draw(st.floats(0.0, 1.0))
        out.append(vl.ESSVISlice(theta=theta, rho=rho, psi=max(psi, floor)))
    return tuple(out)


@settings(max_examples=60)
@given(slices=_slices())
def test_essvi_inside_the_conditions_has_no_static_arbitrage(
    slices: tuple[vl.ESSVISlice, ...],
) -> None:
    """Hendriks and Martini's conditions: none at the slices, none in between or beyond."""
    n = len(slices)
    surface = vl.ESSVISurface(
        valuation=VALUATION,
        expiry=np.datetime64("2027-02-01", "s") + np.arange(n) * np.timedelta64(30, "D"),
        forward=np.full(n, 100.0),
        discount=np.ones(n),
        slices=slices,
    )
    report = surface.check_arbitrage()
    assert report.ok, str(report)
    assert report.conditions_ok

    # Interpolated and extrapolated expiries: before the first, between each pair, after.
    days = np.arange(3, 30 * n + 60, 9)
    when = np.datetime64(VALUATION, "s") + days * np.timedelta64(1, "D")
    pieces = [surface.slice(e) for e in when]
    smiles = [p.smile() for p in pieces]
    for p, s in zip(pieces, smiles, strict=True):
        assert p.free_of_butterfly_arbitrage
        assert s.check_arbitrage(forward=100.0).ok
    for i in range(len(smiles) - 1):
        assert pieces[i].free_of_calendar_arbitrage_before(pieces[i + 1])
        pair = vl.arbitrage.calendar_pair(
            smiles[i], smiles[i + 1], expiries=(when[i], when[i + 1]), tolerance=1e-10
        )
        assert pair.ok, (pieces[i], pieces[i + 1])


def test_a_flattening_wing_is_calendar_arbitrage() -> None:
    slices = (SLICES[0], vl.ESSVISlice(theta=0.0088, rho=0.2, psi=0.056), *SLICES[2:])
    report = _surface(slices).check_arbitrage()
    assert not report.conditions_ok
    assert not report.calendar_ok


# --- The fit --------------------------------------------------------------------------------


def _chain_from(slices: tuple[vl.ESSVISlice, ...]) -> vl.ImpliedVols:
    chain = synthetic_chain(
        {
            str(e)[:10]: (float(f), float(d), s.smile())
            for e, f, d, s in zip(EXPIRIES, FORWARDS, DISCOUNTS, slices, strict=True)
        },
        np.exp(np.linspace(-0.5, 0.35, 30)),
    ).clean()
    return vl.implied_vol(chain, vl.forwards(chain))


def test_fit_essvi_recovers_the_slices_behind_a_chain() -> None:
    vols = _chain_from(SLICES)
    fitted = vl.fit_essvi(vols)
    assert fitted.n_quotes == int(np.count_nonzero(np.isfinite(vols.vol)))
    assert fitted.rmse < 1e-9
    for got, true in zip(fitted.slices, SLICES, strict=True):
        for name in ("theta", "rho", "psi"):
            assert getattr(got, name) == pytest.approx(getattr(true, name), rel=1e-6, abs=1e-9)
    np.testing.assert_allclose(fitted.forward, FORWARDS, rtol=1e-10)
    np.testing.assert_allclose(fitted.discount, DISCOUNTS, rtol=1e-10)
    report = fitted.check_arbitrage()
    assert report.ok
    assert report.conditions_ok


def test_fit_essvi_on_the_sample_chain_beats_ssvi() -> None:
    chain = sample_chain().clean(max_age=dt.timedelta(minutes=15))
    vols = vl.implied_vol(chain, vl.forwards(chain))
    essvi = vl.fit_essvi(vols)
    ssvi = vl.fit_ssvi(vols)
    assert essvi.n_quotes == ssvi.n_quotes
    assert essvi.rmse <= ssvi.rmse
    report = essvi.check_arbitrage()
    assert report.ok
    assert report.conditions_ok
    # The skew is the expiry's own.
    assert np.ptp(essvi.rho) > 0.0


def test_fit_essvi_options() -> None:
    vols = _chain_from(SLICES)
    two = vl.fit_essvi(vols, expiries=[EXPIRIES[1], EXPIRIES[3]])
    assert two.expiry.tolist() == [EXPIRIES[1], EXPIRIES[3]]
    assert two.rmse < 1e-8
    assert vl.fit_essvi(vols, weights="vega").rmse < 1e-8
    assert vl.fit_essvi(vols, weights=np.ones(len(vols))).rmse < 1e-9
    with pytest.raises(ValueError, match="one entry per quote"):
        vl.fit_essvi(vols, weights=np.ones(3))
    with pytest.raises(ValueError, match="must not be negative"):
        vl.fit_essvi(vols, weights=-np.ones(len(vols)))
    with pytest.raises(ValueError, match="No quote expires on 2027-05-21"):
        vl.fit_essvi(vols, expiries=["2027-05-21"])
    sparse = np.where(vols.expiry == EXPIRIES[0], 0.0, 1.0)
    sparse[np.flatnonzero(vols.expiry == EXPIRIES[0])[:2]] = 1.0
    with pytest.raises(ValueError, match="2027-02-19 has fewer"):
        vl.fit_essvi(vols, weights=sparse)
    late = vl.ImpliedVols(
        np.datetime64("2027-03-01", "s"), vols.expiry, vols.strike, vols.kind, vols.forward,
        vols.discount, vols.vol, vols.bid_vol, vols.ask_vol, vols.row,
    )  # fmt: skip
    with pytest.raises(ValueError, match="not after the valuation time: 2027-02-19"):
        vl.fit_essvi(late)
