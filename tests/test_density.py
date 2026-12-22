"""The risk-neutral density, read off a smile."""

from __future__ import annotations

import json
import math
from collections.abc import Callable

import mpmath as mp
import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from scipy.integrate import quad
from scipy.stats import lognorm

import vollum as vl
from vollum.density import default_strikes, density_from_smile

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


# --- Arbitrage-free density conservation properties -------------------------------------

_FORWARD = 100.0
# scipy.integrate.quad integrates both moments to ~1e-11–1e-10 when tails decay well below
# the critical wing slope of 2, so 1e-8 provides ~2 orders of magnitude margin over quad's
# ~1e-10 error estimate without masking tail leakage.
_INTEGRAL_ATOL = 1e-8


@st.composite
def arbitrage_free_svi(draw: st.DrawFn) -> vl.RawSVI:
    """Draw raw SVI parameters whose wing slopes are strictly below 2 and arbitrage-free."""
    b_raw = draw(st.floats(0.02, 0.8))
    rho = draw(st.floats(-0.9, 0.9))
    m = draw(st.floats(-0.3, 0.2))
    sigma = draw(st.floats(0.03, 0.5))
    min_variance = draw(st.floats(0.005, 0.1))

    # Keep both wing slopes b * (1 +/- rho) strictly below 2 so tails are integrable.
    b = min(b_raw, 1.8 / (1.0 + abs(rho)))
    a = min_variance - b * sigma * math.sqrt(1.0 - rho * rho)
    return vl.RawSVI(a=a, b=b, rho=rho, m=m, sigma=sigma)


def _assert_density_integrates_and_matches_cdf(
    forward: float,
    derivatives: Callable[
        [npt.NDArray[np.float64]],
        tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]],
    ],
    density: vl.Density,
) -> None:
    def mean_integrand(k: float) -> float:
        # K * K * q(K) per unit log-moneyness, written as F * g / (sqrt(2 pi w)) *
        # exp(k - d_minus**2 / 2). The library computes q(K) with exp(-d_minus**2 / 2) on
        # its own, which underflows to zero far in a wing whose slope is near 2 while
        # K * K * q(K) is still about 1e-6 there: it decays only like
        # exp(-k (2 - slope)**2 / (8 slope)). Folding K into the exponent keeps that tail
        # in the mean, and never forms the strike, which overflows past k = 709.
        k_arr = np.array([k], dtype=np.float64)
        w, dw, d2w = derivatives(k_arr)
        g = float(vl.durrleman_g(k_arr, w, dw, d2w)[0])
        root = math.sqrt(float(w[0]))
        d_minus = -k / root - 0.5 * root
        return forward * g / (math.sqrt(2.0 * math.pi) * root) * math.exp(k - 0.5 * d_minus**2)

    def eval_point(k: float, moment: int) -> float:
        # Past |k| > 600, strike = forward * exp(k) overflows IEEE float64, and the density
        # itself (decaying at least like exp(-|k|)) is far below underflow.
        if abs(k) > 600.0:
            return mean_integrand(k) if moment == 1 and k > 0.0 else 0.0
        strike = forward * math.exp(k)
        strike_arr = np.array([strike], dtype=np.float64)
        k_arr = np.array([k], dtype=np.float64)
        pdf_arr, _ = density_from_smile(strike_arr, forward, *derivatives(k_arr))
        pdf_val = float(pdf_arr[0])
        assert math.isfinite(pdf_val), (k, pdf_val)
        if moment == 1 and pdf_val < 1e-290:
            # Near or past underflow: the library's density has lost its digits here.
            return mean_integrand(k)
        if pdf_val == 0.0:
            return 0.0
        # Change of variables dK = K dk gives K * q(K) for total probability and
        # K * (K * q(K)) for the forward mean (without squaring large strikes).
        prob_density = strike * pdf_val
        if moment == 0:
            return prob_density
        value = strike * prob_density
        # The tail formula is the library's density, rearranged: check it where both hold.
        assert math.isclose(value, mean_integrand(k), rel_tol=1e-9, abs_tol=1e-300), k
        return value

    prob, prob_err = quad(
        eval_point, -np.inf, np.inf, args=(0,), epsabs=1e-10, epsrel=1e-10, limit=200
    )
    mean, mean_err = quad(
        eval_point, -np.inf, np.inf, args=(1,), epsabs=1e-8, epsrel=1e-10, limit=200
    )
    assert abs(prob - 1.0) <= max(_INTEGRAL_ATOL, 10.0 * prob_err)
    assert abs(mean - forward) <= max(_INTEGRAL_ATOL * forward, 10.0 * mean_err)

    # Compare CDF increment over the grid range against direct quad integration of the PDF.
    k_lo = float(math.log(density.strike[0] / forward))
    k_hi = float(math.log(density.strike[-1] / forward))
    range_mass, range_err = quad(
        eval_point, k_lo, k_hi, args=(0,), epsabs=1e-12, epsrel=1e-12, limit=200
    )
    cdf_mass = float(density.cdf[-1] - density.cdf[0])
    assert abs(cdf_mass - range_mass) <= max(1e-12, 10.0 * range_err)


@given(params=arbitrage_free_svi())
def test_density_integrates_to_one_and_has_the_forward_as_its_mean(params: vl.RawSVI) -> None:
    """SVI density integrates to 1 and has mean F (Breeden & Litzenberger, 1978)."""
    assume(max(params.wing_slopes) < 2.0)
    assume(params.check_arbitrage(forward=_FORWARD).ok)
    smile = _smile(params, forward=_FORWARD)
    strikes = default_strikes(_FORWARD, params.derivatives)
    density = smile.density(strikes)
    assert density.ok
    _assert_density_integrates_and_matches_cdf(_FORWARD, params.derivatives, density)


@given(
    rho=st.floats(-0.9, 0.9),
    share=st.floats(0.05, 0.9),
    gamma=st.floats(0.0, 0.5),
    heston=st.booleans(),
    theta=st.floats(0.01, 0.3),
)
def test_ssvi_density_integrates_to_one_and_has_the_forward_as_its_mean(
    rho: float,
    share: float,
    gamma: float,
    heston: bool,
    theta: float,
) -> None:
    """SSVI density integrates to 1 and has mean F (Breeden & Litzenberger, 1978)."""
    phi: vl.PowerLawPhi | vl.HestonLikePhi
    if heston:
        phi = vl.HestonLikePhi(lam=(1.0 + abs(rho)) / 4.0 / share)
    else:
        phi = vl.PowerLawPhi(eta=2.0 * share / (1.0 + abs(rho)), gamma=gamma)
    ssvi = vl.SSVI(rho=rho, phi=phi)
    assert ssvi.free_of_static_arbitrage
    smile_params = ssvi.smile(theta)
    assume(max(smile_params.wing_slopes) < 1.9)

    expiry = np.datetime64("2027-07-16", "s")
    surface = vl.SSVISurface(
        valuation="2027-01-15",
        expiry=[expiry],
        forward=[_FORWARD],
        discount=[0.98],
        theta=[theta],
        params=ssvi,
    )
    density = surface.density(expiry)
    assert density.ok
    _assert_density_integrates_and_matches_cdf(_FORWARD, smile_params.derivatives, density)
