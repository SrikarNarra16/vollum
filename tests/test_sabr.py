"""Tests for Hagan et al. (2002) SABR implied volatility."""

from __future__ import annotations

import math

import mpmath as mp
import numpy as np
import pytest

import vollum as vl
from tests.conftest import synthetic_chain
from vollum.sabr import alpha_from_atm


def _mp_sabr_vol(
    forward: float,
    strike: float,
    expiry: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> float:
    """60-digit mpmath implementation of Hagan et al. (2002) equation (2.17a)."""
    with mp.workdps(60):
        f = mp.mpf(repr(forward))
        k = mp.mpf(repr(strike))
        t = mp.mpf(repr(expiry))
        a = mp.mpf(repr(alpha))
        b = mp.mpf(repr(beta))
        r = mp.mpf(repr(rho))
        v = mp.mpf(repr(nu))
        one_m_b = 1 - b

        if f == k:
            f_pow = f**one_m_b
            time_adj = (
                1
                + (
                    (one_m_b**2 * a**2) / (24 * f_pow**2)
                    + (r * b * v * a) / (4 * f_pow)
                    + ((2 - 3 * r**2) * v**2) / 24
                )
                * t
            )
            return float((a / f_pow) * time_adj)

        fk = f * k
        fk_half = fk ** (one_m_b / 2)
        fk_full = fk**one_m_b
        log_fk = mp.log(f / k)
        denom = fk_half * (1 + (one_m_b**2 / 24) * log_fk**2 + (one_m_b**4 / 1920) * log_fk**4)
        z = (v / a) * fk_half * log_fk
        if z == 0:
            zx = mp.mpf(1)
        else:
            xz = mp.log((mp.sqrt(1 - 2 * r * z + z**2) + z - r) / (1 - r))
            zx = z / xz
        time_adj = (
            1
            + (
                (one_m_b**2 * a**2) / (24 * fk_full)
                + (r * b * v * a) / (4 * fk_half)
                + ((2 - 3 * r**2) * v**2) / 24
            )
            * t
        )
        return float((a / denom) * zx * time_adj)


def test_parameters_are_checked() -> None:
    with pytest.raises(ValueError, match="alpha must be positive"):
        vl.SABR(alpha=0.0, beta=0.5, rho=0.0, nu=0.2)
    with pytest.raises(ValueError, match="beta must be between 0 and 1"):
        vl.SABR(alpha=0.2, beta=1.1, rho=0.0, nu=0.2)
    with pytest.raises(ValueError, match="beta must be between 0 and 1"):
        vl.SABR(alpha=0.2, beta=-0.1, rho=0.0, nu=0.2)
    with pytest.raises(ValueError, match="rho must be strictly between -1 and 1"):
        vl.SABR(alpha=0.2, beta=0.5, rho=-1.0, nu=0.2)
    with pytest.raises(ValueError, match="rho must be strictly between -1 and 1"):
        vl.SABR(alpha=0.2, beta=0.5, rho=1.0, nu=0.2)
    with pytest.raises(ValueError, match="nu must not be negative"):
        vl.SABR(alpha=0.2, beta=0.5, rho=0.0, nu=-0.1)
    with pytest.raises(ValueError, match="must be finite"):
        vl.SABR(alpha=math.nan, beta=0.5, rho=0.0, nu=0.2)


def test_round_trips_through_dict() -> None:
    model = vl.SABR(alpha=0.25, beta=0.7, rho=-0.35, nu=0.45)
    assert vl.SABR.from_dict(model.to_dict()) == model


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_matches_60_digit_mpmath_across_strikes(beta: float) -> None:
    forward = 100.0
    expiry = 1.5
    alpha = 0.25 if beta == 1.0 else (2.5 if beta == 0.5 else 25.0)
    model = vl.SABR(alpha=alpha, beta=beta, rho=-0.4, nu=0.5)

    strikes = np.array(
        [
            40.0,
            60.0,
            80.0,
            95.0,
            forward * (1.0 - 1e-10),
            forward * (1.0 - 1e-13),
            forward,
            forward * (1.0 + 1e-13),
            forward * (1.0 + 1e-10),
            105.0,
            125.0,
            160.0,
            220.0,
        ]
    )
    got = model.vol(forward, strikes, expiry)
    want = np.array(
        [_mp_sabr_vol(forward, float(k), expiry, alpha, beta, -0.4, 0.5) for k in strikes]
    )
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=0.0)


def test_atm_matches_separate_atm_formula() -> None:
    forward = 85.0
    expiry = 2.25
    alpha, beta, rho, nu = 0.42, 0.65, -0.25, 0.6
    model = vl.SABR(alpha=alpha, beta=beta, rho=rho, nu=nu)

    one_m_b = 1.0 - beta
    f_pow = forward**one_m_b
    want_atm = (alpha / f_pow) * (
        1.0
        + (
            (one_m_b**2 * alpha**2) / (24.0 * f_pow**2)
            + (rho * beta * nu * alpha) / (4.0 * f_pow)
            + ((2.0 - 3.0 * rho**2) * nu**2) / 24.0
        )
        * expiry
    )
    got = model.vol(forward, forward, expiry)
    np.testing.assert_allclose(got, want_atm, rtol=1e-14, atol=0.0)


def test_nu_zero_limits() -> None:
    strikes = np.array([50.0, 80.0, 100.0, 120.0, 175.0])
    forward = 100.0
    expiry = 2.0

    # beta = 1, nu = 0 gives constant vol = alpha everywhere.
    lognormal = vl.SABR(alpha=0.22, beta=1.0, rho=-0.5, nu=0.0)
    np.testing.assert_allclose(
        lognormal.vol(forward, strikes, expiry), np.full_like(strikes, 0.22), rtol=1e-15
    )

    # beta < 1, nu = 0 gives z/x(z) = 1 exactly.
    alpha, beta = 1.8, 0.5
    cev = vl.SABR(alpha=alpha, beta=beta, rho=0.3, nu=0.0)
    one_m_b = 1.0 - beta
    fk_half = (forward * strikes) ** (0.5 * one_m_b)
    log_fk = np.log(forward / strikes)
    denom = fk_half * (1.0 + (one_m_b**2 / 24.0) * log_fk**2 + (one_m_b**4 / 1920.0) * log_fk**4)
    want_cev = (alpha / denom) * (1.0 + ((one_m_b**2 * alpha**2) / (24.0 * fk_half**2)) * expiry)
    np.testing.assert_allclose(cev.vol(forward, strikes, expiry), want_cev, rtol=1e-15)


def test_continuity_across_atm_and_series_threshold() -> None:
    forward = 100.0
    expiry = 1.0
    model = vl.SABR(alpha=0.3, beta=0.7, rho=-0.45, nu=0.55)

    # Sweep tightly around K = F and around the series threshold |z| = 1e-3.
    offsets_atm = np.linspace(-1e-8, 1e-8, 201)
    vols_atm = model.vol(forward, forward * (1.0 + offsets_atm), expiry)
    assert np.max(np.abs(np.diff(vols_atm))) < 1e-8

    # Exact crossover location: |z| ~= 1e-3 -> |ln(F/K)| ~= 1e-3 * alpha / (nu * F^(1-beta)).
    delta_thresh = 1e-3 * model.alpha / (model.nu * (forward ** (1.0 - model.beta)))
    offsets_thresh = np.linspace(delta_thresh - 1e-8, delta_thresh + 1e-8, 21)
    vols_pos = model.vol(forward, forward * np.exp(-offsets_thresh), expiry)
    vols_neg = model.vol(forward, forward * np.exp(offsets_thresh), expiry)
    assert np.max(np.abs(np.diff(vols_pos))) < 1e-7
    assert np.max(np.abs(np.diff(vols_neg))) < 1e-7


def test_broadcasting_and_invalid_domain() -> None:
    model = vl.SABR(alpha=0.2, beta=1.0, rho=-0.2, nu=0.4)
    forwards = np.array([[95.0], [100.0]])
    strikes = np.array([90.0, 100.0, 110.0])
    out = model.vol(forwards, strikes, np.array([0.5, 1.0, 2.0]))
    assert out.shape == (2, 3)

    bad = model.vol(
        np.array([0.0, 100.0, 100.0]), np.array([100.0, -5.0, 100.0]), np.array([1.0, 1.0, -0.1])
    )
    assert np.all(np.isnan(bad))


# --- Calibration with beta fixed -------------------------------------------------------

FIT_VALUATION = np.datetime64("2027-01-04", "s")
FIT_EXPIRY = np.datetime64("2028-07-04", "s")


def _vols_from(model: vl.SABR, forward: float, strikes: np.ndarray) -> vl.ImpliedVols:
    """ImpliedVols holding Hagan vols of ``model`` at ``strikes`` for one expiry."""
    n = strikes.size
    t = float((FIT_EXPIRY - FIT_VALUATION) / np.timedelta64(365 * 86_400, "s"))
    vol = model.vol(forward, strikes, t)
    return vl.ImpliedVols(
        FIT_VALUATION,
        np.full(n, FIT_EXPIRY),
        strikes,
        np.where(strikes >= forward, 1.0, -1.0),
        np.full(n, forward),
        np.full(n, 0.97),
        vol,
        vol - 0.001,
        vol + 0.001,
        np.arange(n),
    )


ROUND_TRIP = [
    (0.0, 25.0, -0.35, 0.45),
    (0.0, 18.0, 0.25, 0.9),
    (0.5, 2.2, -0.6, 0.35),
    (0.5, 1.6, 0.1, 1.2),
    (1.0, 0.22, -0.3, 0.6),
    (1.0, 0.35, 0.45, 0.25),
]


@pytest.mark.parametrize(("beta", "alpha", "rho", "nu"), ROUND_TRIP)
def test_fit_sabr_recovers_the_parameters(beta: float, alpha: float, rho: float, nu: float) -> None:
    true = vl.SABR(alpha, beta, rho, nu)
    # One strike sits at the forward: interpolating the at-the-money vol between strikes
    # would bias alpha by the smile's curvature.
    strikes = 100.0 * np.exp(np.linspace(-0.48, 0.48, 25))
    strikes[12] = 100.0
    smile = vl.fit_sabr(_vols_from(true, 100.0, strikes), beta=beta)
    assert smile.params.beta == beta
    for name in ("alpha", "rho", "nu"):
        assert getattr(smile.params, name) == pytest.approx(getattr(true, name), rel=1e-8)
    assert smile.rmse < 1e-10
    assert smile.max_error < 1e-10
    assert smile.n_quotes == 25
    assert smile.forward == 100.0
    assert smile.discount == 0.97


def test_fitted_atm_vol_equals_the_interpolated_quote() -> None:
    # A smile SABR cannot match exactly, so the at-the-money point is pinned by alpha alone.
    strikes = 100.0 * np.exp(np.linspace(-0.5, 0.4, 25))
    k = np.log(strikes / 100.0)
    noisy = vl.SABR(0.2, 1.0, -0.3, 0.6)
    vols = _vols_from(noisy, 100.0, strikes)
    bumped = vols.vol + 0.004 * np.sin(7.0 * k)
    vols = vl.ImpliedVols(
        vols.valuation, vols.expiry, vols.strike, vols.kind, vols.forward, vols.discount,
        bumped, bumped - 0.001, bumped + 0.001, vols.row,
    )  # fmt: skip
    below = int(np.max(np.flatnonzero(k < 0.0)))
    atm = bumped[below] + (bumped[below + 1] - bumped[below]) * (-k[below]) / (
        k[below + 1] - k[below]
    )
    for beta in (0.0, 0.5, 1.0):
        smile = vl.fit_sabr(vols, beta=beta)
        assert float(smile.vol(100.0)) == pytest.approx(atm, abs=1e-12)
        assert smile.rmse > 1e-4


def test_fitted_atm_vol_uses_a_quote_at_the_forward() -> None:
    strikes = 100.0 * np.exp(np.linspace(-0.4, 0.4, 17))
    strikes[8] = 100.0
    vols = _vols_from(vl.SABR(2.0, 0.5, -0.2, 0.5), 100.0, strikes)
    bumped = vols.vol.copy()
    bumped[8] += 0.003
    vols = vl.ImpliedVols(
        vols.valuation, vols.expiry, vols.strike, vols.kind, vols.forward, vols.discount,
        bumped, bumped, bumped, vols.row,
    )  # fmt: skip
    smile = vl.fit_sabr(vols, beta=0.5)
    assert float(smile.vol(100.0)) == pytest.approx(bumped[8], abs=1e-12)


def test_alpha_from_atm_solves_the_cubic_and_falls_back() -> None:
    for beta, rho, nu in [(0.0, -0.5, 0.4), (0.5, 0.3, 1.1), (1.0, -0.2, 0.0), (0.7, 0.0, 2.0)]:
        alpha = alpha_from_atm(0.25, 80.0, 3.0, beta, rho, nu)
        atm = float(vl.SABR(alpha, beta, rho, nu).vol(80.0, 80.0, 3.0))
        assert atm == pytest.approx(0.25, rel=1e-14)
    # With beta = 1 and rho < 0 the at-the-money formula is a downward parabola in alpha
    # that peaks below a quote of 0.3, so the cubic has no positive real root and alpha
    # settles on the peak, the closest vol the formula can reach.
    t, rho, nu = 5.0, -0.9, 1.0
    b = rho * nu * t / 4.0
    c = 1.0 + (2.0 - 3.0 * rho * rho) * nu * nu * t / 24.0
    alpha = alpha_from_atm(0.3, 100.0, t, 1.0, rho, nu)
    assert alpha == pytest.approx(-c / (2.0 * b), rel=1e-6)
    atm = float(vl.SABR(alpha, 1.0, rho, nu).vol(100.0, 100.0, t))
    assert atm == pytest.approx(-c * c / (4.0 * b), rel=1e-10)


def test_fit_sabr_runs_from_a_chain() -> None:
    smile_true = vl.RawSVI(a=0.02, b=0.12, rho=-0.45, m=0.03, sigma=0.15)
    chain = synthetic_chain(
        {"2027-06-18": (4850.0, 0.9965, smile_true)},
        np.exp(np.linspace(-0.4, 0.3, 30)),
    ).clean()
    vols = vl.implied_vol(chain, vl.forwards(chain))
    for beta in (0.5, 1.0):
        smile = vl.fit_sabr(vols, beta=beta)
        assert math.isfinite(smile.rmse)
        assert smile.rmse < 0.005
        assert smile.max_error >= smile.rmse
        assert smile.n_quotes == 30
        assert smile.forward == pytest.approx(4850.0, rel=1e-10)
        strikes = np.array([4000.0, 4850.0, 5500.0])
        np.testing.assert_allclose(
            smile.total_variance(strikes), smile.vol(strikes) ** 2 * smile.time, rtol=1e-14
        )
    assert vl.fit_sabr(vols, beta=0.5, weights="vega").rmse < 0.01
    assert vl.SABRSmile.from_dict(smile.to_dict()) == smile
    assert repr(smile).startswith("SABRSmile(2027-06-18, alpha=")


def test_fit_sabr_rejects_bad_input() -> None:
    strikes = 100.0 * np.exp(np.linspace(-0.5, 0.4, 25))
    vols = _vols_from(vl.SABR(0.2, 1.0, -0.3, 0.6), 100.0, strikes)
    with pytest.raises(ValueError, match="beta must be between 0 and 1"):
        vl.fit_sabr(vols, beta=1.2)
    with pytest.raises(ValueError, match="beta must be between 0 and 1"):
        vl.fit_sabr(vols, beta=-0.1)
    with pytest.raises(ValueError, match="Unknown SABR formula"):
        vl.fit_sabr(vols, beta=0.5, formula="obloj")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="No quote expires on 2027-03-19"):
        vl.fit_sabr(vols, "2027-03-19", beta=0.5)
    with pytest.raises(ValueError, match="one entry per quote"):
        vl.fit_sabr(vols, beta=0.5, weights=np.ones(3))
    few = np.ones(25)
    few[2:] = np.nan
    with pytest.raises(ValueError, match="at least 3 quotes"):
        vl.fit_sabr(vols, beta=0.5, weights=few)
    one_side = np.where(strikes > 100.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="both sides of the forward"):
        vl.fit_sabr(vols, beta=0.5, weights=one_side)
    late = vl.ImpliedVols(
        np.datetime64("2029-01-01", "s"), vols.expiry, vols.strike, vols.kind, vols.forward,
        vols.discount, vols.vol, vols.bid_vol, vols.ask_vol, vols.row,
    )  # fmt: skip
    with pytest.raises(ValueError, match="not after the valuation time"):
        vl.fit_sabr(late, beta=0.5)
    two = vl.ImpliedVols(
        vols.valuation,
        np.concatenate([vols.expiry, np.full(25, np.datetime64("2029-01-04", "s"))]),
        *(np.concatenate([getattr(vols, n)] * 2) for n in ("strike", "kind", "forward")),
        *(np.concatenate([getattr(vols, n)] * 2) for n in ("discount", "vol", "bid_vol")),
        np.concatenate([vols.ask_vol] * 2),
        np.arange(50),
    )
    with pytest.raises(ValueError, match="Say which expiry"):
        vl.fit_sabr(two, beta=0.5)
    assert vl.fit_sabr(two, "2029-01-04", beta=1.0).n_quotes == 25
