"""Tests for Hagan et al. (2002) SABR implied volatility."""

from __future__ import annotations

import math

import mpmath as mp
import numpy as np
import pytest

import vollum as vl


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
