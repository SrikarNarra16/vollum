"""The risk-neutral density, read off a smile."""

from __future__ import annotations

import json
import math

import mpmath as mp
import numpy as np
import pytest
from scipy.stats import lognorm

import vollum as vl

from .test_arbitrage import VOGT


def _smile(params: vl.RawSVI, forward: float = 100.0, time: float = 0.5) -> vl.SVISmile:
    return vl.SVISmile(
        expiry=np.datetime64("2027-07-16", "s"),
        time=time,
        forward=forward,
        discount=0.98,
        params=params,
        n_quotes=0,
        rmse=0.0,
        max_error=0.0,
    )


SKEW = vl.RawSVI(a=0.02, b=0.15, rho=-0.6, m=0.03, sigma=0.12)


def test_a_flat_smile_gives_black_s_lognormal() -> None:
    vol, time, forward = 0.2, 0.5, 100.0
    flat = vl.RawSVI(a=vol * vol * time, b=0.0, rho=0.0, m=0.0, sigma=0.1)
    density = _smile(flat, forward, time).density()
    s = vol * math.sqrt(time)
    exact = lognorm(s=s, scale=forward * math.exp(-0.5 * s * s))
    np.testing.assert_allclose(density.pdf, exact.pdf(density.strike), rtol=1e-12)
    np.testing.assert_allclose(density.cdf, exact.cdf(density.strike), rtol=1e-12, atol=1e-16)


def _mp_call(params: vl.RawSVI, forward: float, strike: mp.mpf) -> mp.mpf:
    """Undiscounted Black call with the smile's vol, in 60-digit arithmetic."""
    k = mp.log(strike / forward)
    x = k - params.m
    w = params.a + params.b * (params.rho * x + mp.sqrt(x * x + params.sigma**2))
    s = mp.sqrt(w)
    return forward * mp.ncdf(-k / s + s / 2) - strike * mp.ncdf(-k / s - s / 2)


@pytest.mark.parametrize("params", [SKEW, VOGT])
def test_density_and_distribution_are_breeden_litzenberger(params: vl.RawSVI) -> None:
    """q = d2C/dK2 and P(S <= K) = 1 + dC/dK, differentiated in 60 digits."""
    forward = 100.0
    strikes = forward * np.exp(np.array([-0.6, -0.2, 0.0, 0.3, 0.8, 1.1]))
    density = _smile(params, forward).density(strikes)
    for strike, pdf, cdf in zip(strikes, density.pdf, density.cdf, strict=True):
        k = mp.mpf(strike)
        want_pdf = mp.diff(lambda x: _mp_call(params, forward, x), k, 2)
        want_cdf = 1 + mp.diff(lambda x: _mp_call(params, forward, x), k, 1)
        assert pdf == pytest.approx(float(want_pdf), rel=1e-12, abs=1e-18)
        assert cdf == pytest.approx(float(want_cdf), rel=1e-12, abs=1e-15)


def test_density_is_negative_where_the_smile_has_arbitrage() -> None:
    report = VOGT.check_arbitrage(forward=100.0)
    ((lo, hi),) = report.strike_intervals
    density = _smile(VOGT).density(np.linspace(150.0, 400.0, 251))
    assert not density.ok
    negative = density.strike[density.pdf < 0.0]
    assert negative.min() >= lo
    assert negative.max() <= hi
    with pytest.raises(ValueError, match="quantiles are not defined"):
        density.quantile(0.5)


def test_default_strikes_cover_all_but_the_far_tails() -> None:
    density = _smile(SKEW).density()
    assert density.strike.size == 401
    assert np.all(np.diff(density.strike) > 0.0)
    assert density.ok
    assert density.cdf[0] == pytest.approx(1e-4, rel=0.05)
    assert 1.0 - density.cdf[-1] == pytest.approx(1e-4, rel=0.05)
    np.testing.assert_allclose(
        np.diff(density.log_moneyness), np.diff(density.log_moneyness)[0], rtol=1e-9
    )


def test_quantiles_invert_the_distribution() -> None:
    density = _smile(SKEW).density()
    probability = np.array([0.1, 0.5, 0.9])
    strikes = density.quantile(probability)
    again = _smile(SKEW).density(strikes).cdf
    np.testing.assert_allclose(again, probability, rtol=0, atol=1e-6)
    assert np.isnan(density.quantile([1e-6, 1 - 1e-6])).all()


def test_density_is_checked_and_reads_well() -> None:
    density = _smile(SKEW).density([90.0, 100.0, 110.0])
    with pytest.raises(ValueError, match="same length"):
        vl.Density(
            expiry=density.expiry,
            time=0.5,
            forward=100.0,
            discount=0.98,
            strike=[1.0, 2.0],
            pdf=[1.0],
            cdf=[1.0],
        )
    with pytest.raises(ValueError, match="read-only"):
        density.pdf[0] = 1.0
    assert repr(density) == "Density(2027-07-16, forward 100, 3 strikes from 90 to 110)"
    data = json.loads(json.dumps(density.to_dict()))
    assert data["strike"] == [90.0, 100.0, 110.0]
    assert data["expiry"] == "2027-07-16"
