"""SSVI: the formula, Gatheral and Jacquier's conditions, the surface and the fit."""

from __future__ import annotations

import json
import math

import mpmath as mp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import vollum as vl

from .conftest import VALUATION, synthetic_chain

POWER = vl.SSVI(rho=-0.7, phi=vl.PowerLawPhi(eta=1.1, gamma=0.4))
HESTON = vl.SSVI(rho=-0.6, phi=vl.HestonLikePhi(lam=0.9))
EXPIRIES = ["2027-02-19", "2027-04-16", "2027-09-17", "2027-12-17"]
FORWARDS = [4830.0, 4850.0, 4900.0, 4930.0]
DISCOUNTS = [0.996, 0.99, 0.975, 0.965]
ATM_VOLS = [0.18, 0.19, 0.20, 0.205]
YEARS = np.array([35.0, 91.0, 245.0, 336.0]) / 365.0
THETAS = np.array(ATM_VOLS) ** 2 * YEARS


def _surface(params: vl.SSVI = POWER, theta: np.ndarray = THETAS) -> vl.SSVISurface:
    return vl.SSVISurface(
        valuation=VALUATION,
        expiry=EXPIRIES,
        forward=FORWARDS,
        discount=DISCOUNTS,
        theta=theta,
        params=params,
    )


def _mp_phi(phi: vl.PowerLawPhi | vl.HestonLikePhi, theta: mp.mpf) -> mp.mpf:
    if isinstance(phi, vl.PowerLawPhi):
        return phi.eta * theta**-phi.gamma * (1 + theta) ** (phi.gamma - 1)
    x = phi.lam * theta
    return (1 - (1 - mp.e**-x) / x) / x


def _mp_w(params: vl.SSVI, k: mp.mpf, theta: mp.mpf) -> mp.mpf:
    phi = _mp_phi(params.phi, theta)
    rho = mp.mpf(params.rho)
    return theta / 2 * (1 + rho * phi * k + mp.sqrt((phi * k + rho) ** 2 + 1 - rho * rho))


# --- Curvature functions -----------------------------------------------------------------


def test_curvature_parameters_are_checked() -> None:
    with pytest.raises(ValueError, match="eta must be positive"):
        vl.PowerLawPhi(eta=0.0, gamma=0.3)
    with pytest.raises(ValueError, match=r"gamma must be in \[0, 1\)"):
        vl.PowerLawPhi(eta=1.0, gamma=1.0)
    with pytest.raises(ValueError, match="must be finite"):
        vl.PowerLawPhi(eta=math.nan, gamma=0.3)
    with pytest.raises(ValueError, match="lam must be positive and finite"):
        vl.HestonLikePhi(lam=-1.0)
    with pytest.raises(ValueError, match="rho must be strictly between"):
        vl.SSVI(rho=1.0, phi=vl.PowerLawPhi(eta=1.0, gamma=0.3))
    with pytest.raises(TypeError, match="PowerLawPhi or a HestonLikePhi"):
        vl.SSVI(rho=0.0, phi=0.5)  # type: ignore[arg-type]


@pytest.mark.parametrize("phi", [POWER.phi, HESTON.phi, vl.HestonLikePhi(lam=40.0)])
def test_curvature_and_its_slope_match_high_precision(
    phi: vl.PowerLawPhi | vl.HestonLikePhi,
) -> None:
    # The Heston-like function switches from a series to the closed form at λθ = 1/2.
    thetas = [1e-9, 1e-4, 0.0123, 0.4999 / 40, 0.5001 / 40, 0.3, 2.0, 25.0]
    for theta in thetas:
        want = _mp_phi(phi, mp.mpf(theta))
        slope = mp.diff(lambda t: _mp_phi(phi, t), mp.mpf(theta))
        assert float(phi(theta)) == pytest.approx(float(want), rel=1e-14)
        assert float(phi.derivative(theta)) == pytest.approx(float(slope), rel=1e-12)


def test_heston_curvature_starts_at_one_half() -> None:
    phi = vl.HestonLikePhi(lam=2.0)
    assert float(phi(1e-300)) == 0.5
    assert float(phi.derivative(1e-300)) == pytest.approx(-2.0 / 6.0, rel=1e-15)


def test_conditions_on_the_curvature() -> None:
    assert vl.PowerLawPhi(eta=2.0 / 1.5, gamma=0.5).free_of_arbitrage(0.5)
    assert not vl.PowerLawPhi(eta=2.0 / 1.5 * 1.001, gamma=0.5).free_of_arbitrage(0.5)
    assert not vl.PowerLawPhi(eta=0.5, gamma=0.6).free_of_arbitrage(0.0)
    assert vl.HestonLikePhi(lam=0.4).free_of_arbitrage(-0.6)
    assert not vl.HestonLikePhi(lam=0.399).free_of_arbitrage(-0.6)


@settings(max_examples=100)
@given(
    rho=st.floats(-0.99, 0.99),
    share=st.floats(0.01, 1.0),
    gamma=st.floats(0.0, 0.5),
    heston=st.booleans(),
)
def test_curvature_inside_the_bounds_meets_theorems_4_1_and_4_2(
    rho: float, share: float, gamma: float, heston: bool
) -> None:
    """Check Gatheral and Jacquier's conditions directly, on a grid of θ."""
    phi: vl.PowerLawPhi | vl.HestonLikePhi
    if heston:
        phi = vl.HestonLikePhi(lam=(1.0 + abs(rho)) / 4.0 / share)
    else:
        phi = vl.PowerLawPhi(eta=2.0 * share / (1.0 + abs(rho)), gamma=gamma)
    params = vl.SSVI(rho=rho, phi=phi)
    assert params.free_of_static_arbitrage
    theta = np.geomspace(1e-6, 50.0, 400)
    f = phi(theta)
    slope = f + theta * phi.derivative(theta)  # d(θφ)/dθ
    slack = 1e-12
    assert np.all(slope >= -slack)  # theorem 4.1
    if rho * rho > 0.0:  # with no skew there is no upper bound
        bound = (1.0 + math.sqrt(1.0 - rho * rho)) / (rho * rho) * f
        assert np.all(slope <= bound * (1 + slack))
    assert np.all(theta * f * (1.0 + abs(rho)) < 4.0)  # theorem 4.2
    assert np.all(theta * f * f * (1.0 + abs(rho)) <= 4.0 * (1 + slack))


# --- The formula ------------------------------------------------------------------------


@pytest.mark.parametrize("params", [POWER, HESTON])
def test_total_variance_and_derivatives_match_high_precision(params: vl.SSVI) -> None:
    for theta in (0.003, 0.04, 0.9):
        assert float(params.total_variance(0.0, theta)) == pytest.approx(theta, rel=1e-15)
        for k in (-1.2, -0.2, 0.0, 0.15, 2.0):
            got = params.derivatives(k, theta)
            t = mp.mpf(theta)
            want = [
                float(mp.diff(lambda x, t=t: _mp_w(params, x, t), mp.mpf(k), n)) for n in (0, 1, 2)
            ]
            np.testing.assert_allclose(got, want, rtol=1e-13)


def test_formula_broadcasts() -> None:
    k = np.linspace(-0.5, 0.5, 7)[:, None]
    theta = THETAS[None, :]
    assert POWER.total_variance(k, theta).shape == (7, 4)


@pytest.mark.parametrize("params", [POWER, HESTON])
def test_each_expiry_is_a_raw_svi_smile(params: vl.SSVI) -> None:
    k = np.linspace(-1.5, 1.0, 51)
    for theta in THETAS:
        smile = params.smile(theta)
        np.testing.assert_allclose(
            smile.total_variance(k), params.total_variance(k, theta), rtol=1e-14
        )
        assert smile.rho == params.rho
    with pytest.raises(ValueError, match="theta must be positive"):
        params.smile(0.0)


def test_parameters_round_trip() -> None:
    for params in (POWER, HESTON):
        data = json.loads(json.dumps(params.to_dict()))
        assert vl.SSVI.from_dict(data) == params
    with pytest.raises(ValueError, match="Unknown curvature function 'sabr'"):
        vl.SSVI.from_dict({"rho": 0.0, "phi": {"kind": "sabr"}})


# --- No arbitrage -------------------------------------------------------------------------


@settings(max_examples=60)
@given(
    rho=st.floats(-0.95, 0.95),
    share=st.floats(0.05, 1.0),
    gamma=st.floats(0.0, 0.5),
    heston=st.booleans(),
    first=st.floats(1e-4, 0.05),
    steps=st.lists(st.floats(0.0, 0.1), min_size=1, max_size=5),
)
def test_ssvi_inside_the_conditions_has_no_static_arbitrage(
    rho: float,
    share: float,
    gamma: float,
    heston: bool,
    first: float,
    steps: list[float],
) -> None:
    """Theorem 4.1 and 4.2: no butterflies at any expiry, no calendars between them."""
    phi: vl.PowerLawPhi | vl.HestonLikePhi
    if heston:
        phi = vl.HestonLikePhi(lam=(1.0 + abs(rho)) / 4.0 / share)
    else:
        phi = vl.PowerLawPhi(eta=2.0 * share / (1.0 + abs(rho)), gamma=gamma)
    theta = first + np.cumsum([0.0, *steps])
    n = theta.size
    surface = vl.SSVISurface(
        valuation=VALUATION,
        expiry=np.datetime64("2027-02-01", "s") + np.arange(n) * np.timedelta64(30, "D"),
        forward=np.full(n, 100.0),
        discount=np.ones(n),
        theta=theta,
        params=vl.SSVI(rho=rho, phi=phi),
    )
    report = surface.check_arbitrage()
    assert report.ok, str(report)
    assert report.conditions_ok


def test_falling_theta_is_calendar_arbitrage() -> None:
    theta = THETAS.copy()
    theta[2] = 0.5 * theta[1]
    report = _surface(theta=theta).check_arbitrage()
    assert not report.ok
    assert report.butterfly_ok
    assert not report.calendar_ok
    assert not report.conditions_ok
    (pair,) = report.calendar.failures
    assert (str(pair.earlier)[:10], str(pair.later)[:10]) == ("2027-04-16", "2027-09-17")
    # Below θ at the money, so the gap is negative there and every pair of slices
    # with θ falling crosses nowhere: the later smile is below at every strike.
    assert pair.intervals == ((-math.inf, math.inf),)
    text = str(report)
    assert text.startswith("Static arbitrage.")
    assert "2027-04-16 to 2027-09-17: total variance falls" in text
    assert "do not meet Gatheral and Jacquier's conditions" in text
    assert repr(report) == (
        "SurfaceReport(ok=False, butterfly_ok=True, calendar_ok=False, conditions_ok=False)"
    )
    assert json.loads(json.dumps(report.to_dict()))["calendar"]["ok"] is False


def test_steep_curvature_is_butterfly_arbitrage() -> None:
    steep = vl.SSVI(rho=-0.9, phi=vl.PowerLawPhi(eta=4.0, gamma=0.5))
    assert not steep.free_of_static_arbitrage
    report = _surface(steep).check_arbitrage()
    assert not report.ok
    assert not report.butterfly_ok
    assert not report.conditions_ok
    assert "2027-02-19: Butterfly arbitrage." in str(report)


def test_clean_surface_report_reads_well() -> None:
    report = _surface().check_arbitrage()
    assert report.ok
    assert report.conditions_ok
    assert len(report.butterfly) == 4
    assert len(report.calendar.pairs) == 3
    assert str(report).splitlines() == [
        (
            "No static arbitrage at the 4 fitted expiries: every smile passes Durrleman's "
            "condition, and total variance rises with the expiry at every strike."
        ),
        (
            "The parameters meet Gatheral and Jacquier's conditions, so expiries in "
            "between are free of static arbitrage too."
        ),
    ]
    with pytest.raises(ValueError, match="tolerance must not be negative"):
        _surface().check_arbitrage(tolerance=-1.0)


# --- The surface ----------------------------------------------------------------------------


def test_surface_is_checked() -> None:
    with pytest.raises(ValueError, match="one entry per expiry"):
        vl.SSVISurface(VALUATION, EXPIRIES, FORWARDS[:2], DISCOUNTS, THETAS, POWER)
    with pytest.raises(ValueError, match="strictly increasing"):
        vl.SSVISurface(VALUATION, EXPIRIES[::-1], FORWARDS, DISCOUNTS, THETAS, POWER)
    with pytest.raises(ValueError, match="after the valuation time"):
        vl.SSVISurface("2027-03-01", EXPIRIES, FORWARDS, DISCOUNTS, THETAS, POWER)
    with pytest.raises(ValueError, match="theta must be positive and finite"):
        vl.SSVISurface(VALUATION, EXPIRIES, FORWARDS, DISCOUNTS, -THETAS, POWER)


def test_term_structure_between_and_beyond_the_expiries() -> None:
    surface = _surface()
    np.testing.assert_allclose(surface.time, YEARS, rtol=1e-15)
    np.testing.assert_allclose(surface.atm_vol, ATM_VOLS, rtol=1e-15)
    f, d, theta = surface.at(EXPIRIES)
    np.testing.assert_allclose(f, FORWARDS, rtol=1e-15)
    np.testing.assert_allclose(d, DISCOUNTS, rtol=1e-15)
    np.testing.assert_allclose(theta, THETAS, rtol=1e-15)

    # Halfway in time between two expiries: θ halfway, log forward and discount halfway.
    mid = "2027-03-19"  # 63 days, halfway between 35 and 91
    f, d, theta = surface.at(mid)
    assert float(theta) == pytest.approx(0.5 * (THETAS[0] + THETAS[1]), rel=1e-14)
    assert float(f) == pytest.approx(math.sqrt(FORWARDS[0] * FORWARDS[1]), rel=1e-14)
    assert float(d) == pytest.approx(math.sqrt(DISCOUNTS[0] * DISCOUNTS[1]), rel=1e-14)

    # Before the first expiry and after the last, at-the-money vol and rates are held.
    early, late = surface.at(["2027-01-22", "2029-01-15"])[2]
    assert math.sqrt(early / (7 / 365)) == pytest.approx(ATM_VOLS[0], rel=1e-14)
    assert math.sqrt(late / (731 / 365)) == pytest.approx(ATM_VOLS[-1], rel=1e-14)
    d_early = float(surface.at("2027-01-22")[1])
    rate_first = -math.log(DISCOUNTS[0]) / YEARS[0]
    assert -math.log(d_early) / (7 / 365) == pytest.approx(rate_first, rel=1e-12)

    # Nothing at or before the valuation time.
    assert np.isnan(surface.at("2027-01-15")).all()
    assert np.isnan(surface.vol(4800.0, "2027-01-10"))


def test_one_expiry_holds_its_rates() -> None:
    one = vl.SSVISurface(VALUATION, ["2027-04-16"], [4850.0], [0.99], [THETAS[1]], POWER)
    f, d, theta = one.at("2027-07-16")
    assert float(f) == pytest.approx(4850.0, rel=1e-15)
    assert -math.log(float(d)) / (182 / 365) == pytest.approx(-math.log(0.99) / YEARS[1])
    assert float(theta) == pytest.approx(THETAS[1] * 182 / 91, rel=1e-14)
    assert repr(one).startswith("SSVISurface(1 expiry, 2027-04-16;")


def test_vol_broadcasts_strikes_against_expiries() -> None:
    surface = _surface()
    strikes = np.array([4000.0, 4850.0, 5600.0])[:, None]
    vol = surface.vol(strikes, np.array(EXPIRIES)[None, :])
    assert vol.shape == (3, 4)
    for j, (forward, theta, years) in enumerate(zip(FORWARDS, THETAS, YEARS, strict=True)):
        k = np.log(strikes[:, 0] / forward)
        np.testing.assert_allclose(
            vol[:, j], np.sqrt(POWER.total_variance(k, theta) / years), rtol=1e-14
        )
    smile = surface.smile("2027-04-16")
    assert smile == POWER.smile(float(THETAS[1]))
    with pytest.raises(ValueError, match="not after valuation"):
        surface.smile("2027-01-01")


def test_density_at_a_fitted_expiry_matches_its_smile() -> None:
    surface = _surface()
    density = surface.density("2027-04-16")
    smile = vl.SVISmile(
        expiry=np.datetime64("2027-04-16", "s"),
        time=float(YEARS[1]),
        forward=FORWARDS[1],
        discount=DISCOUNTS[1],
        params=POWER.smile(float(THETAS[1])),
        n_quotes=0,
        rmse=0.0,
        max_error=0.0,
    )
    other = smile.density(density.strike)
    np.testing.assert_allclose(density.pdf, other.pdf, rtol=1e-12)
    np.testing.assert_allclose(density.cdf, other.cdf, rtol=1e-12)
    assert density.ok
    assert density.cdf[0] == pytest.approx(1e-4, rel=0.05)
    assert 1.0 - density.cdf[-1] == pytest.approx(1e-4, rel=0.05)
    between = surface.density("2027-06-18", strikes=[4500.0, 4900.0])
    assert between.strike.tolist() == [4500.0, 4900.0]
    with pytest.raises(ValueError, match="not after the valuation time"):
        surface.density("2027-01-01")


def test_surface_round_trips_and_reads_well() -> None:
    surface = _surface()
    again = vl.SSVISurface.from_dict(json.loads(json.dumps(surface.to_dict())))
    assert again.params == surface.params
    np.testing.assert_array_equal(again.theta, surface.theta)
    np.testing.assert_array_equal(again.expiry, surface.expiry)
    assert repr(surface) == (
        "SSVISurface(4 expiries, 2027-02-19 to 2027-12-17; rho=-0.7, eta=1.1, gamma=0.4; "
        "0 quotes, rmse nan)"
    )
    text = str(_surface(HESTON))
    assert text.startswith("SSVI surface, Heston-like curvature: rho=-0.6, lambda=0.9.")
    assert "2027-04-16   0.249     4850.00   19.00%" in text


# --- The fit --------------------------------------------------------------------------------


def _chain(params: vl.SSVI, strikes: np.ndarray) -> vl.OptionChain:
    smiles = {
        e: (f, d, params.smile(float(theta)))
        for e, f, d, theta in zip(EXPIRIES, FORWARDS, DISCOUNTS, THETAS, strict=True)
    }
    return synthetic_chain(smiles, strikes, half_spread=1e-9, min_half_spread=1e-9)


@pytest.mark.parametrize(
    ("params", "phi"),
    [
        (POWER, "power_law"),
        (HESTON, "heston"),
        (vl.SSVI(rho=0.4, phi=vl.PowerLawPhi(eta=0.5, gamma=0.1)), "power_law"),
        (vl.SSVI(rho=-0.3, phi=vl.HestonLikePhi(lam=5.0)), "heston"),
    ],
)
def test_fit_recovers_the_surface_behind_a_chain(params: vl.SSVI, phi: str) -> None:
    chain = _chain(params, np.exp(np.linspace(-0.2, 0.15, 15)))
    vols = vl.implied_vol(chain, vl.forwards(chain))
    surface = vl.fit_ssvi(vols, phi=phi)  # type: ignore[arg-type]
    assert surface.rmse < 1e-12
    assert surface.max_error < 1e-11
    assert surface.n_quotes == 60
    assert surface.params.rho == pytest.approx(params.rho, abs=1e-9)
    for name in ("eta", "gamma", "lam"):
        if hasattr(params.phi, name):
            got, want = getattr(surface.params.phi, name), getattr(params.phi, name)
            assert got == pytest.approx(want, rel=1e-8)
    np.testing.assert_allclose(surface.theta, THETAS, rtol=1e-10)
    np.testing.assert_allclose(surface.forward, FORWARDS, rtol=1e-12)
    np.testing.assert_allclose(surface.discount, DISCOUNTS, rtol=1e-12)
    assert surface.check_arbitrage().ok


def _vols_from(params: vl.SSVI, theta: np.ndarray, k: np.ndarray) -> vl.ImpliedVols:
    """Implied vols straight from the formula, with no prices in between."""
    n = theta.size
    expiry = np.repeat(
        np.datetime64("2027-02-12", "s") + np.arange(n) * np.timedelta64(91, "D"), k.size
    )
    years = (expiry - np.datetime64(VALUATION, "s")) / np.timedelta64(365 * 86_400, "s")
    kk = np.tile(k, n)
    vol = np.sqrt(params.total_variance(kk, np.repeat(theta, k.size)) / years)
    forward = np.full(kk.size, 100.0)
    return vl.ImpliedVols(
        np.datetime64(VALUATION, "s"),
        expiry,
        forward * np.exp(kk),
        np.where(kk >= 0.0, 1.0, -1.0),
        forward,
        np.ones(kk.size),
        vol,
        vol,
        vol,
        np.arange(kk.size),
    )


@settings(max_examples=40)
@given(
    rho=st.floats(-0.9, 0.9),
    share=st.floats(0.1, 1.0),
    gamma=st.floats(0.0, 0.5),
    atm=st.lists(st.floats(0.1, 0.5), min_size=2, max_size=5),
)
def test_fit_reproduces_any_surface_it_could_have_made(
    rho: float, share: float, gamma: float, atm: list[float]
) -> None:
    params = vl.SSVI(rho=rho, phi=vl.PowerLawPhi(eta=2.0 * share / (1.0 + abs(rho)), gamma=gamma))
    years = (28.0 + 91.0 * np.arange(len(atm))) / 365.0
    theta = np.maximum.accumulate(np.array(atm) ** 2 * years)
    vols = _vols_from(params, theta, np.linspace(-0.3, 0.2, 11))
    surface = vl.fit_ssvi(vols)
    # Most draws fit to about 1e-9. With parameters on their bounds, such as the
    # curvature at its no-arbitrage limit and a flat term structure, the solver stops
    # nearer 1e-8, about a millionth of a vol point.
    assert surface.rmse < 1e-7
    assert surface.check_arbitrage().ok


def test_noisy_fit_stays_close() -> None:
    rng = np.random.default_rng(11)
    clean = _vols_from(POWER, THETAS, np.linspace(-0.3, 0.2, 21))
    noise = 0.0015 * rng.standard_normal(len(clean))
    vols = vl.ImpliedVols(
        clean.valuation,
        clean.expiry,
        clean.strike,
        clean.kind,
        clean.forward,
        clean.discount,
        clean.vol + noise,
        clean.bid_vol,
        clean.ask_vol,
        clean.row,
    )
    surface = vl.fit_ssvi(vols)
    assert surface.rmse < 0.0015
    assert surface.params.rho == pytest.approx(POWER.rho, abs=0.05)
    np.testing.assert_allclose(surface.theta, THETAS, rtol=0.03)
    report = surface.check_arbitrage()
    assert report.ok
    assert report.conditions_ok


def test_fit_options() -> None:
    vols = _vols_from(POWER, THETAS, np.linspace(-0.3, 0.2, 11))
    first_two = vl.fit_ssvi(vols, expiries=["2027-05-14", "2027-02-12"])
    assert [str(e)[:10] for e in first_two.expiry] == ["2027-02-12", "2027-05-14"]
    assert first_two.n_quotes == 22
    weights = np.ones(len(vols))
    assert vl.fit_ssvi(vols, weights=weights).rmse < 1e-9
    with pytest.raises(ValueError, match="one entry per quote"):
        vl.fit_ssvi(vols, weights=np.ones(3))
    with pytest.raises(ValueError, match="must not be negative"):
        vl.fit_ssvi(vols, weights=-weights)
    with pytest.raises(ValueError, match="phi must be 'power_law' or 'heston'"):
        vl.fit_ssvi(vols, phi="sabr")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="No quote expires on 2030-01-01"):
        vl.fit_ssvi(vols, expiries=["2030-01-01"])


def test_fit_needs_three_quotes_at_each_expiry() -> None:
    vols = _vols_from(POWER, THETAS, np.linspace(-0.3, 0.2, 11))
    weights = np.ones(len(vols))
    weights[11:20] = 0.0  # leaves two quotes at the second expiry
    with pytest.raises(ValueError, match=r"2027-05-14 has fewer\. Pass expiries="):
        vl.fit_ssvi(vols, weights=weights)


def test_fit_refuses_an_expired_expiry() -> None:
    vols = _vols_from(POWER, THETAS[:2], np.linspace(-0.3, 0.2, 11))
    late = vl.ImpliedVols(
        np.datetime64("2027-03-01", "s"),
        vols.expiry,
        vols.strike,
        vols.kind,
        vols.forward,
        vols.discount,
        vols.vol,
        vols.bid_vol,
        vols.ask_vol,
        vols.row,
    )
    with pytest.raises(ValueError, match="not after the valuation time: 2027-02-12"):
        vl.fit_ssvi(late)
