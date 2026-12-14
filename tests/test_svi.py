"""Raw SVI: the formula, the fit, and fitting a chain end to end."""

from __future__ import annotations

import math

import mpmath as mp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import vollum as vl

from .conftest import synthetic_chain

TRUE = vl.RawSVI(a=0.02, b=0.15, rho=-0.6, m=0.03, sigma=0.12)
K = np.linspace(-0.6, 0.4, 25)


# --- The formula -----------------------------------------------------------------------


def test_parameters_are_checked() -> None:
    with pytest.raises(ValueError, match="b must not be negative"):
        vl.RawSVI(a=0.0, b=-0.1, rho=0.0, m=0.0, sigma=0.1)
    with pytest.raises(ValueError, match="rho must be strictly between"):
        vl.RawSVI(a=0.0, b=0.1, rho=1.0, m=0.0, sigma=0.1)
    with pytest.raises(ValueError, match="sigma must be positive"):
        vl.RawSVI(a=0.0, b=0.1, rho=0.0, m=0.0, sigma=0.0)
    with pytest.raises(ValueError, match="must be finite"):
        vl.RawSVI(a=math.nan, b=0.1, rho=0.0, m=0.0, sigma=0.1)


def test_total_variance_matches_the_formula() -> None:
    k = np.array([-1.0, 0.0, 0.03, 2.0])
    x = k - TRUE.m
    want = TRUE.a + TRUE.b * (TRUE.rho * x + np.sqrt(x * x + TRUE.sigma**2))
    np.testing.assert_allclose(TRUE.total_variance(k), want, rtol=1e-15)
    np.testing.assert_allclose(TRUE.vol(k, 0.5), np.sqrt(want / 0.5), rtol=1e-15)


def test_derivatives_match_high_precision_differences() -> None:
    def w(k: mp.mpf) -> mp.mpf:
        x = k - TRUE.m
        return TRUE.a + TRUE.b * (TRUE.rho * x + mp.sqrt(x * x + TRUE.sigma**2))

    for k in (-0.8, -0.1, 0.03, 0.25, 1.5):
        got = TRUE.derivatives(k)
        want = [float(mp.diff(w, k, n)) for n in (0, 1, 2)]
        np.testing.assert_allclose(got, want, rtol=1e-13)


def test_minimum_and_wing_slopes() -> None:
    grid = np.linspace(-1.0, 1.0, 200_001)
    assert TRUE.min_total_variance == pytest.approx(TRUE.total_variance(grid).min(), rel=1e-9)
    left, right = TRUE.wing_slopes
    assert left == pytest.approx(0.24)
    assert right == pytest.approx(0.06)
    far = TRUE.derivatives(np.array([-1e6, 1e6]))[1]
    np.testing.assert_allclose(far, [-left, right], rtol=1e-9)


def test_round_trips_through_a_dict() -> None:
    assert vl.RawSVI.from_dict(TRUE.to_dict()) == TRUE


# --- The fit ---------------------------------------------------------------------------


@settings(max_examples=60)
@given(
    b=st.floats(0.02, 0.6),
    rho=st.floats(-0.9, 0.9),
    m=st.floats(-0.3, 0.2),
    sigma=st.floats(0.03, 0.5),
    min_variance=st.floats(0.003, 0.1),
)
def test_fit_reproduces_any_smile_it_could_have_made(
    b: float, rho: float, m: float, sigma: float, min_variance: float
) -> None:
    b = min(b, 1.99 / (1.0 + abs(rho)))  # wings the fit is allowed to reach
    a = min_variance - b * sigma * math.sqrt(1.0 - rho * rho)
    true = vl.RawSVI(a=a, b=b, rho=rho, m=m, sigma=sigma)
    w = true.total_variance(K)
    fitted = vl.RawSVI.fit(K, w)
    np.testing.assert_allclose(fitted.total_variance(K), w, rtol=0, atol=1e-11 * w.max())


def test_fit_recovers_the_parameters() -> None:
    fitted = vl.RawSVI.fit(K, TRUE.total_variance(K))
    for name in ("a", "b", "rho", "m", "sigma"):
        assert getattr(fitted, name) == pytest.approx(getattr(TRUE, name), abs=1e-10)


def test_noisy_fit_stays_close() -> None:
    rng = np.random.default_rng(7)
    vol = TRUE.vol(K, 0.5) * (1.0 + 0.002 * rng.standard_normal(K.size))
    fitted = vl.RawSVI.fit(K, vol**2 * 0.5)
    error = fitted.vol(K, 0.5) - vol
    assert np.sqrt(np.mean(error**2)) < 0.002 * vol.mean()


def test_weights_decide_which_quotes_win() -> None:
    w = TRUE.total_variance(K)
    bumped = w.copy()
    bumped[3] *= 1.5
    heavy = np.ones(K.size)
    heavy[3] = 1e6
    near_bump = vl.RawSVI.fit(K, bumped, weights=heavy)
    ignore_bump = vl.RawSVI.fit(K, bumped, weights=np.where(np.arange(K.size) == 3, 0.0, 1.0))
    assert abs(near_bump.total_variance(K[3]) - bumped[3]) < 1e-3 * bumped[3]
    np.testing.assert_allclose(ignore_bump.total_variance(K), w, rtol=1e-9)


def test_fit_keeps_the_wings_below_two() -> None:
    steep = vl.RawSVI(a=-0.5, b=1.6, rho=0.6, m=0.0, sigma=0.4)  # right wing 2.56
    k = np.linspace(-0.5, 1.5, 30)
    fitted = vl.RawSVI.fit(k, steep.total_variance(k))
    assert max(fitted.wing_slopes) < 2.0
    assert fitted.check_arbitrage().wings_ok


def test_fit_needs_five_distinct_strikes() -> None:
    with pytest.raises(ValueError, match="at least 5"):
        vl.RawSVI.fit([0.0, 0.0, 0.1, 0.2, 0.3], [0.04] * 5)
    with pytest.raises(ValueError, match="4 are usable"):
        vl.RawSVI.fit([-0.2, -0.1, 0.0, 0.1, 0.2], [0.04, 0.04, -1.0, 0.04, 0.04])
    with pytest.raises(ValueError, match="same length"):
        vl.RawSVI.fit([0.0, 0.1], [0.04])
    with pytest.raises(ValueError, match="weights must have shape"):
        vl.RawSVI.fit(K, TRUE.total_variance(K), weights=[1.0])
    with pytest.raises(ValueError, match="must not be negative"):
        vl.RawSVI.fit(K, TRUE.total_variance(K), weights=-np.ones(K.size))


# --- A chain, end to end ---------------------------------------------------------------


def _vols() -> vl.ImpliedVols:
    chain = synthetic_chain(
        {
            "2027-03-19": (4850.0, 0.9965, TRUE),
            "2027-06-18": (4900.0, 0.985, vl.RawSVI(a=0.03, b=0.2, rho=-0.5, m=0.05, sigma=0.2)),
        },
        np.exp(np.linspace(-0.5, 0.35, 30)),
    ).clean()
    return vl.implied_vol(chain, vl.forwards(chain))


def test_fit_svi_recovers_the_smile_behind_a_chain() -> None:
    smile = vl.fit_svi(_vols(), "2027-03-19")
    assert smile.forward == pytest.approx(4850.0, rel=1e-12)
    assert smile.discount == pytest.approx(0.9965, rel=1e-12)
    assert smile.rmse < 1e-9
    assert smile.max_error < 1e-8
    assert smile.n_quotes == 30
    for name in ("a", "b", "rho", "m", "sigma"):
        assert getattr(smile.params, name) == pytest.approx(getattr(TRUE, name), abs=1e-7)
    strikes = np.array([4000.0, 4850.0, 5500.0])
    np.testing.assert_allclose(
        smile.total_variance(strikes), smile.vol(strikes) ** 2 * smile.time, rtol=1e-14
    )
    np.testing.assert_allclose(
        smile.vol(strikes), TRUE.vol(np.log(strikes / 4850.0), smile.time), rtol=1e-8
    )
    report = smile.check_arbitrage()
    assert report.ok
    assert report.forward == smile.forward
    assert smile.to_dict()["params"] == smile.params.to_dict()
    assert repr(smile).startswith("SVISmile(2027-03-19, a=0.02,")


def test_fit_svi_weights_line_up_with_the_vols() -> None:
    vols = _vols()
    weights = np.ones(len(vols))
    assert vl.fit_svi(vols, "2027-06-18", weights=weights).rmse < 1e-9
    with pytest.raises(ValueError, match="one entry per quote"):
        vl.fit_svi(vols, "2027-06-18", weights=np.ones(3))


def test_fit_svi_needs_to_know_the_expiry() -> None:
    vols = _vols()
    with pytest.raises(ValueError, match="2027-03-19, 2027-06-18"):
        vl.fit_svi(vols)
    with pytest.raises(ValueError, match="No quote expires on 2027-09-17"):
        vl.fit_svi(vols, "2027-09-17")
    one = vl.fit_svi(vols.select("2027-06-18"))
    assert one.expiry == np.datetime64("2027-06-18", "s")


def test_fit_svi_refuses_an_expired_smile() -> None:
    chain = synthetic_chain({"2027-03-19": (100.0, 1.0, TRUE)}, np.exp(np.linspace(-0.3, 0.3, 9)))
    vols = vl.implied_vol(chain, vl.forwards(chain))
    late = vl.ImpliedVols(
        np.datetime64("2027-03-19", "s"),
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
    with pytest.raises(ValueError, match="not after the valuation"):
        vl.fit_svi(late)
