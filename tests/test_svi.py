"""Raw SVI: the formula, the fit, and fitting a chain end to end."""

from __future__ import annotations

import dataclasses
import json
import math

import mpmath as mp
import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import vollum as vl
from vollum.svi import _gatheral_jacquier_alpha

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


# --- Jump-wings SVI ---------------------------------------------------------------------


def test_jump_wings_matches_independent_smile_formulas() -> None:
    t = 0.75
    jw = vl.JumpWingsSVI.from_raw(TRUE, t)
    w0_arr, dw0_arr, _ = TRUE.derivatives(0.0)
    w0 = float(w0_arr)
    dw0 = float(dw0_arr)
    root_w0 = math.sqrt(w0)
    left, right = TRUE.wing_slopes

    assert jw.v == pytest.approx(float(TRUE.total_variance(0.0)) / t, rel=1e-14, abs=0.0)
    assert jw.psi == pytest.approx(dw0 / (2.0 * root_w0), rel=1e-14, abs=0.0)
    assert jw.p == pytest.approx(left / root_w0, rel=1e-14, abs=0.0)
    assert jw.c == pytest.approx(right / root_w0, rel=1e-14, abs=0.0)
    assert jw.v_min == pytest.approx(TRUE.min_total_variance / t, rel=1e-14, abs=0.0)
    assert jw.time == t


@pytest.mark.parametrize(
    "raw",
    [
        vl.RawSVI(a=0.02, b=0.15, rho=-0.5, m=0.0, sigma=0.15),  # m == 0
        vl.RawSVI(a=0.02, b=0.2, rho=0.999, m=0.04, sigma=0.12),  # rho near +1
        vl.RawSVI(a=0.02, b=0.2, rho=-0.999, m=-0.04, sigma=0.12),  # rho near -1
    ],
)
def test_jump_wings_edge_cases_round_trip(raw: vl.RawSVI) -> None:
    rebuilt = vl.JumpWingsSVI.from_raw(raw, 0.5).to_raw()
    # Recovering sigma divides (v - v_min) near the smile minimum and scales sqrt(1 - rho^2),
    # which loses a few digits relative to raw inputs near m = 0 or |rho| -> 1.
    for name in ("a", "b", "rho", "m", "sigma"):
        assert getattr(rebuilt, name) == pytest.approx(getattr(raw, name), rel=1e-11, abs=1e-14)


def test_jump_wings_invalid_parameters_raise_value_error() -> None:
    with pytest.raises(ValueError, match="time must be positive"):
        vl.JumpWingsSVI(v=0.04, psi=-0.1, p=0.2, c=0.1, v_min=0.03, time=0.0)
    with pytest.raises(ValueError, match="p and c must not be negative"):
        vl.JumpWingsSVI(v=0.04, psi=-0.1, p=-0.1, c=0.1, v_min=0.03, time=1.0)
    with pytest.raises(ValueError, match="both p and c are positive"):
        vl.JumpWingsSVI(v=0.04, psi=-0.1, p=0.0, c=0.1, v_min=0.03, time=1.0).to_raw()
    with pytest.raises(ValueError, match="no raw SVI"):
        vl.JumpWingsSVI(v=0.04, psi=2.0, p=0.2, c=0.2, v_min=0.03, time=1.0).to_raw()
    with pytest.raises(ValueError, match="underdetermined"):
        vl.JumpWingsSVI(v=0.04, psi=0.0, p=0.2, c=0.2, v_min=0.04, time=1.0).to_raw()


# --- Natural SVI ------------------------------------------------------------------------


def _mp_natural_w(nat: vl.NaturalSVI, k: mp.mpf) -> mp.mpf:
    x = mp.mpf(nat.zeta) * (k - mp.mpf(nat.mu))
    rho = mp.mpf(nat.rho)
    return mp.mpf(nat.delta) + mp.mpf(nat.omega) / 2 * (
        1 + rho * x + mp.sqrt((x + rho) ** 2 + 1 - rho**2)
    )


def test_natural_svi_validation_and_json_round_trip() -> None:
    with pytest.raises(ValueError, match="omega must not be negative"):
        vl.NaturalSVI(delta=0.0, mu=0.0, rho=0.0, omega=-0.1, zeta=1.0)
    with pytest.raises(ValueError, match="zeta must be positive"):
        vl.NaturalSVI(delta=0.0, mu=0.0, rho=0.0, omega=0.1, zeta=0.0)
    with pytest.raises(ValueError, match="rho must be strictly between"):
        vl.NaturalSVI(delta=0.0, mu=0.0, rho=1.0, omega=0.1, zeta=1.0)
    with pytest.raises(ValueError, match="must be finite"):
        vl.NaturalSVI(delta=math.nan, mu=0.0, rho=0.0, omega=0.1, zeta=1.0)

    nat = vl.NaturalSVI(delta=0.01, mu=-0.05, rho=-0.4, omega=0.04, zeta=2.5)
    rebuilt = vl.NaturalSVI.from_dict(json.loads(json.dumps(nat.to_dict())))
    assert rebuilt == nat


def test_natural_svi_matches_raw_and_high_precision() -> None:
    nat = vl.NaturalSVI(delta=0.005, mu=0.03, rho=-0.55, omega=0.04, zeta=3.2)
    raw = nat.to_raw()
    got = nat.total_variance(K)
    np.testing.assert_allclose(got, raw.total_variance(K), rtol=1e-14, atol=0.0)
    for k_val, w_val in zip(K, got, strict=True):
        want = float(_mp_natural_w(nat, mp.mpf(float(k_val))))
        assert w_val == pytest.approx(want, rel=1e-14, abs=0.0)


@settings(max_examples=100)
@given(
    b=st.floats(0.02, 0.6),
    rho=st.floats(-0.9, 0.9),
    m=st.floats(-0.3, 0.2),
    sigma=st.floats(0.03, 0.5),
    min_variance=st.floats(0.003, 0.1),
)
def test_raw_to_jump_wings_and_back_preserves_parameters(
    b: float, rho: float, m: float, sigma: float, min_variance: float
) -> None:
    b = min(b, 1.99 / (1.0 + abs(rho)))
    a = min_variance - b * sigma * math.sqrt(1.0 - rho * rho)
    raw = vl.RawSVI(a=a, b=b, rho=rho, m=m, sigma=sigma)
    jw = vl.JumpWingsSVI.from_raw(raw, 0.5)
    # Exclude smiles whose minimum lies practically at ATM (near-zero skew |psi| <= 1e-4 or
    # v - v_min <= 1e-3 * v): Lemma 3.2 becomes underdetermined at psi = 0 and subtracting v_min
    # from v in float64 loses several digits near the minimum, leaving ~1e-11 round-trip accuracy.
    assume(abs(jw.psi) > 1e-4 and jw.v - jw.v_min > 1e-3 * jw.v)
    round_trip = jw.to_raw()
    for name in ("a", "b", "rho", "m", "sigma"):
        assert getattr(round_trip, name) == pytest.approx(getattr(raw, name), rel=1e-11, abs=1e-13)


def test_jump_wings_round_trips_ssvi_smile() -> None:
    ssvi = vl.SSVI(rho=-0.65, phi=vl.PowerLawPhi(eta=1.0, gamma=0.4))
    raw = ssvi.smile(0.04)
    round_trip = vl.JumpWingsSVI.from_raw(raw, 0.5).to_raw()
    for name in ("a", "b", "rho", "m", "sigma"):
        assert getattr(round_trip, name) == pytest.approx(getattr(raw, name), rel=1e-12, abs=1e-14)


@settings(max_examples=100)
@given(
    b=st.floats(0.02, 0.6),
    rho=st.floats(-0.9, 0.9),
    m=st.floats(-0.3, 0.2),
    sigma=st.floats(0.03, 0.5),
    min_variance=st.floats(0.003, 0.1),
)
def test_raw_to_natural_and_back_preserves_parameters(
    b: float, rho: float, m: float, sigma: float, min_variance: float
) -> None:
    b = min(b, 1.99 / (1.0 + abs(rho)))
    a = min_variance - b * sigma * math.sqrt(1.0 - rho * rho)
    raw = vl.RawSVI(a=a, b=b, rho=rho, m=m, sigma=sigma)
    round_trip = vl.NaturalSVI.from_raw(raw).to_raw()
    for name in ("a", "b", "rho", "m", "sigma"):
        assert getattr(round_trip, name) == pytest.approx(getattr(raw, name), rel=1e-12, abs=1e-14)


@settings(max_examples=60)
@given(
    rho=st.floats(-0.95, 0.95),
    share=st.floats(0.05, 1.0),
    gamma=st.floats(0.0, 0.5),
    heston=st.booleans(),
    theta=st.floats(1e-3, 0.5),
)
def test_natural_svi_cross_checks_ssvi_smile(
    rho: float, share: float, gamma: float, heston: bool, theta: float
) -> None:
    phi: vl.PowerLawPhi | vl.HestonLikePhi
    if heston:
        phi = vl.HestonLikePhi(lam=(1.0 + abs(rho)) / 4.0 / share)
    else:
        phi = vl.PowerLawPhi(eta=2.0 * share / (1.0 + abs(rho)), gamma=gamma)
    phi_t = float(phi(theta))
    nat = vl.NaturalSVI(delta=0.0, mu=0.0, rho=rho, omega=theta, zeta=phi_t)
    # Direct SSVI total variance formula (Gatheral & Jacquier, 2014):
    # w(k, theta) = (theta / 2) * (1 + rho * phi * k + sqrt((phi * k + rho)^2 + 1 - rho^2)).
    ssvi_w = (
        0.5 * theta * (1.0 + rho * phi_t * K + np.sqrt((phi_t * K + rho) ** 2 + 1.0 - rho * rho))
    )
    np.testing.assert_allclose(nat.total_variance(K), ssvi_w, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(nat.to_raw().total_variance(K), ssvi_w, rtol=1e-14, atol=1e-15)


# --- SVI surface time interpolation ----------------------------------------------------


def _make_ssvi_slices() -> tuple[vl.SSVI, list[vl.SVISmile]]:
    ssvi = vl.SSVI(rho=-0.6, phi=vl.PowerLawPhi(eta=1.1, gamma=0.4))
    smiles = [
        vl.SVISmile(
            expiry=np.datetime64("2027-03-19", "s"),
            time=90.0 / 365.0,
            forward=100.0,
            discount=0.99,
            params=ssvi.smile(0.015),
            n_quotes=0,
            rmse=0.0,
            max_error=0.0,
        ),
        vl.SVISmile(
            expiry=np.datetime64("2027-09-15", "s"),
            time=270.0 / 365.0,
            forward=102.0,
            discount=0.97,
            params=ssvi.smile(0.045),
            n_quotes=0,
            rmse=0.0,
            max_error=0.0,
        ),
    ]
    return ssvi, smiles


def test_svi_surface_matches_fitted_slices_and_alpha() -> None:
    _, smiles = _make_ssvi_slices()
    # Unordered input still stores earliest first.
    surface = vl.SVISurface.from_smiles([smiles[1], smiles[0]])
    assert surface.smiles[0].expiry < surface.smiles[1].expiry

    strikes = np.array([75.0, 90.0, 100.0, 115.0, 140.0])
    for smile in smiles:
        got_w = surface.total_variance(strikes, smile.expiry)
        np.testing.assert_allclose(got_w, smile.total_variance(strikes), rtol=1e-13)
        np.testing.assert_allclose(
            surface.vol(strikes, smile.expiry), smile.vol(strikes), rtol=1e-13
        )

    # Hand-worked alpha_t from Gatheral & Jacquier (2014) eq (5.2) at t = 150 / 365:
    # theta1 = 0.015, theta2 = 0.045, frac = (150 - 90) / (270 - 90) = 1/3 -> theta_t = 0.025.
    theta1 = 0.015
    theta2 = 0.045
    theta_t = theta1 + (1.0 / 3.0) * (theta2 - theta1)
    want_alpha = (math.sqrt(theta2) - math.sqrt(theta_t)) / (math.sqrt(theta2) - math.sqrt(theta1))
    got_alpha = float(_gatheral_jacquier_alpha(theta1, theta2, theta_t))
    assert got_alpha == pytest.approx(want_alpha, rel=1e-15, abs=0.0)


def test_svi_surface_is_calendar_and_butterfly_arbitrage_free() -> None:
    _, smiles = _make_ssvi_slices()
    surface = vl.SVISurface.from_smiles(smiles)

    dates = ["2027-03-19", "2027-05-03", "2027-06-17", "2027-08-01", "2027-09-15"]
    log_m = np.linspace(-0.7, 0.7, 29)
    forwards = np.array(
        [
            math.exp((1.0 - f) * math.log(smiles[0].forward) + f * math.log(smiles[1].forward))
            for f in (0.0, 0.25, 0.5, 0.75, 1.0)
        ]
    )

    # At fixed log-moneyness across intermediate dates, total variance must never fall.
    w_grid = np.array(
        [
            surface.total_variance(fwd * np.exp(log_m), dt)
            for fwd, dt in zip(forwards, dates, strict=True)
        ]
    )
    assert np.all(np.diff(w_grid, axis=0) >= -1e-14)

    # Call prices implied by an intermediate slice must be convex in strike (mpmath 60-digit check).
    mid_date = "2027-06-17"
    mid_fwd = float(forwards[2])
    h = 0.5
    strikes = np.linspace(65.0, 145.0, 17)

    def mp_black_call(f_val: float, k_val: float, w_val: float) -> mp.mpf:
        f_m = mp.mpf(repr(f_val))
        k_m = mp.mpf(repr(k_val))
        s_m = mp.sqrt(mp.mpf(repr(w_val)))
        d1 = mp.log(f_m / k_m) / s_m + s_m / 2
        d2 = d1 - s_m
        return f_m * mp.ncdf(d1) - k_m * mp.ncdf(d2)

    with mp.workdps(60):
        for k0 in strikes:
            w_m, w_0, w_p = surface.total_variance(np.array([k0 - h, k0, k0 + h]), mid_date)
            c_m = mp_black_call(mid_fwd, float(k0 - h), float(w_m))
            c_0 = mp_black_call(mid_fwd, float(k0), float(w_0))
            c_p = mp_black_call(mid_fwd, float(k0 + h), float(w_p))
            second_diff = c_m - 2 * c_0 + c_p
            assert float(second_diff) >= -1e-13


def test_svi_surface_checks_calendar_and_rejects_out_of_range_expiries() -> None:
    crossing_a = vl.SVISmile(
        expiry=np.datetime64("2027-03-19", "s"),
        time=0.25,
        forward=100.0,
        discount=1.0,
        params=vl.RawSVI(a=0.020, b=0.10, rho=-0.4, m=0.0, sigma=0.2),
        n_quotes=0,
        rmse=0.0,
        max_error=0.0,
    )
    crossing_b = vl.SVISmile(
        expiry=np.datetime64("2027-06-18", "s"),
        time=0.50,
        forward=100.0,
        discount=1.0,
        params=vl.RawSVI(a=0.005, b=0.15, rho=-0.4, m=0.0, sigma=0.2),
        n_quotes=0,
        rmse=0.0,
        max_error=0.0,
    )
    with pytest.raises(ValueError, match="2027-03-19 to 2027-06-18"):
        vl.SVISurface.from_smiles([crossing_a, crossing_b])

    unchecked = vl.SVISurface.from_smiles([crossing_a, crossing_b], check=False)
    assert len(unchecked.smiles) == 2

    _, smiles = _make_ssvi_slices()
    surface = vl.SVISurface.from_smiles(smiles)
    with pytest.raises(ValueError, match="outside the fitted expiries"):
        surface.total_variance(100.0, "2027-01-01")
    with pytest.raises(ValueError, match="outside the fitted expiries"):
        surface.vol(100.0, "2028-01-01")

    # Broadcasting strikes (2, 1) against expiries (3,) produces shape (2, 3).
    vol_grid = surface.vol(np.array([[95.0], [105.0]]), ["2027-03-19", "2027-06-17", "2027-09-15"])
    assert vol_grid.shape == (2, 3)
    assert np.all(np.isfinite(vol_grid))


def test_svi_surface_with_one_slice_is_that_smile_at_its_expiry() -> None:
    _, smiles = _make_ssvi_slices()
    one = vl.SVISurface.from_smiles(smiles[:1])
    assert repr(one) == "SVISurface(1 expiry, 2027-03-19)"

    strikes = np.array([75.0, 90.0, 100.0, 115.0, 140.0])
    np.testing.assert_allclose(
        one.total_variance(strikes, smiles[0].expiry), smiles[0].total_variance(strikes), rtol=1e-15
    )
    np.testing.assert_allclose(
        one.vol(strikes, smiles[0].expiry), smiles[0].vol(strikes), rtol=1e-15
    )
    # Strikes that are not positive have no variance; the rest keep their shape.
    got = one.total_variance(np.array([[0.0], [-5.0], [100.0]]), [smiles[0].expiry])
    assert got.shape == (3, 1)
    assert np.isnan(got[0, 0])
    assert np.isnan(got[1, 0])
    assert np.isfinite(got[2, 0])
    with pytest.raises(ValueError, match="outside the fitted expiries"):
        one.vol(100.0, "2027-03-20")


def test_svi_surface_repr_names_the_first_and_last_expiry() -> None:
    _, smiles = _make_ssvi_slices()
    surface = vl.SVISurface.from_smiles(smiles)
    assert repr(surface) == "SVISurface(2 expiries, 2027-03-19 to 2027-09-15)"


def test_svi_surface_refuses_slices_it_cannot_interpolate() -> None:
    _, smiles = _make_ssvi_slices()
    first = smiles[0]
    with pytest.raises(ValueError, match="At least one SVISmile"):
        vl.SVISurface(())
    with pytest.raises(ValueError, match="positive time to expiry"):
        vl.SVISurface((dataclasses.replace(first, time=0.0),))
    with pytest.raises(ValueError, match="positive forward"):
        vl.SVISurface((dataclasses.replace(first, forward=math.nan),))
    with pytest.raises(ValueError, match="positive discount"):
        vl.SVISurface((dataclasses.replace(first, discount=-1.0),))
    with pytest.raises(ValueError, match="strictly increasing"):
        vl.SVISurface((first, first))
    # A later expiry with a shorter time to expiry is out of order too.
    with pytest.raises(ValueError, match="strictly increasing"):
        vl.SVISurface((first, dataclasses.replace(smiles[1], time=first.time / 2.0)))
    with pytest.raises(ValueError, match="missing dates"):
        vl.SVISurface.from_smiles(smiles).vol(100.0, np.datetime64("NaT", "s"))


def test_svi_surface_from_smiles_refuses_a_butterfly_arbitrage() -> None:
    _, smiles = _make_ssvi_slices()
    # Wings steeper than two on the right: Durrleman's condition fails there.
    steep = dataclasses.replace(
        smiles[1], params=vl.RawSVI(a=0.01, b=1.5, rho=0.5, m=0.0, sigma=0.2)
    )
    with pytest.raises(ValueError, match="Butterfly arbitrage at expiry 2027-09-15"):
        vl.SVISurface.from_smiles([smiles[0], steep])
    assert len(vl.SVISurface.from_smiles([smiles[0], steep], check=False).smiles) == 2


# --- Weight presets ---------------------------------------------------------------------


def test_quote_weights_formulas_nan_bid_floor_and_errors() -> None:
    vols = _vols()

    np.testing.assert_array_equal(vl.quote_weights(vols, "equal"), np.ones(len(vols)))

    vega_w = vl.quote_weights(vols, "vega")
    indep_vega = np.array(
        [
            float(
                vl.black76_greeks(
                    float(vols.forward[i]),
                    float(vols.strike[i]),
                    float(vols.time[i]),
                    float(vols.vol[i]),
                    discount=float(vols.discount[i]),
                ).vega
            )
            ** 2
            for i in range(len(vols))
        ]
    )
    np.testing.assert_allclose(vega_w, indep_vega, rtol=1e-14, atol=0.0)

    # Inject a NaN bid_vol on quote 0 and a locked spread (< MIN_SPREAD_WIDTH) on quote 1.
    bid = vols.bid_vol.copy()
    ask = vols.ask_vol.copy()
    mid = vols.vol.copy()
    bid[0] = math.nan
    ask[0] = mid[0] + 0.005
    bid[1] = mid[1] - 1e-6
    ask[1] = mid[1] + 1e-6
    # Quote 2 has no ask vol, and quote 3 has neither a bid nor an ask vol.
    bid[2] = mid[2] - 0.004
    ask[2] = math.nan
    bid[3] = math.nan
    ask[3] = math.nan
    tweaked = vl.ImpliedVols(
        vols.valuation,
        vols.expiry,
        vols.strike,
        vols.kind,
        vols.forward,
        vols.discount,
        mid,
        bid,
        ask,
        vols.row,
    )
    spread_w = vl.quote_weights(tweaked, "spread")
    want_0 = 1.0 / (2.0 * (ask[0] - mid[0])) ** 2
    assert spread_w[0] == pytest.approx(want_0, rel=1e-14)
    # Locked quote hits MIN_SPREAD_WIDTH = 1e-4 -> weight = 1e8.
    assert spread_w[1] == pytest.approx(1.0 / (1e-4) ** 2, rel=1e-14)
    assert spread_w[2] == pytest.approx(1.0 / (2.0 * (mid[2] - bid[2])) ** 2, rel=1e-14)
    assert math.isnan(spread_w[3])
    expected_rest = 1.0 / (ask[4:] - bid[4:]) ** 2
    np.testing.assert_allclose(spread_w[4:], expected_rest, rtol=1e-14)

    # A NaN weight leaves its quote out of both fits, exactly as if it were not there.
    expiry = tweaked.expiry[3]
    keep = np.ones(len(tweaked), dtype=bool)
    keep[3] = False
    by_preset = vl.fit_svi(tweaked, expiry, weights="spread")
    by_array = vl.fit_svi(tweaked, expiry, weights=np.where(keep, spread_w, 0.0))
    assert by_preset.params == by_array.params
    assert by_preset.n_quotes == by_array.n_quotes
    surface_preset = vl.fit_ssvi(tweaked, weights="spread")
    surface_array = vl.fit_ssvi(tweaked, weights=np.where(keep, spread_w, 0.0))
    assert surface_preset.params == surface_array.params

    with pytest.raises(ValueError, match=r"equal.*vega.*spread"):
        vl.quote_weights(vols, "bad")  # type: ignore[arg-type]


@pytest.mark.parametrize("preset", ["equal", "vega", "spread"])
def test_weight_presets_match_array_and_recover_smile(preset: str) -> None:
    vols = _vols()
    arr = vl.quote_weights(vols, preset)  # type: ignore[arg-type]

    smile_preset = vl.fit_svi(vols, "2027-03-19", weights=preset)  # type: ignore[arg-type]
    smile_arr = vl.fit_svi(vols, "2027-03-19", weights=arr)
    assert smile_preset.params == smile_arr.params
    assert smile_preset.rmse < 1e-9
    for name in ("a", "b", "rho", "m", "sigma"):
        assert getattr(smile_preset.params, name) == pytest.approx(getattr(TRUE, name), abs=1e-7)

    surf_preset = vl.fit_ssvi(vols, weights=preset)  # type: ignore[arg-type]
    surf_arr = vl.fit_ssvi(vols, weights=arr)
    assert surf_preset.params == surf_arr.params
    np.testing.assert_array_equal(surf_preset.theta, surf_arr.theta)


def test_vega_weights_minimize_price_ls_on_ssvi() -> None:
    ssvi = vl.SSVI(rho=-0.6, phi=vl.PowerLawPhi(eta=1.1, gamma=0.4))
    chain = synthetic_chain(
        {
            "2027-03-19": (4850.0, 0.9965, ssvi.smile(0.015)),
            "2027-06-18": (4900.0, 0.9850, ssvi.smile(0.035)),
        },
        np.exp(np.linspace(-0.45, 0.35, 25)),
    ).clean()
    vols = vl.implied_vol(chain, vl.forwards(chain))

    # Small perturbation (0.1 vol point = 0.001): price_err ~= vega * vol_err holds to first order.
    rng = np.random.default_rng(17)
    noisy_vol = vols.vol + rng.normal(0.0, 0.001, size=len(vols))
    noisy = vl.ImpliedVols(
        vols.valuation,
        vols.expiry,
        vols.strike,
        vols.kind,
        vols.forward,
        vols.discount,
        noisy_vol,
        vols.bid_vol,
        vols.ask_vol,
        vols.row,
    )

    fit_eq = vl.fit_ssvi(noisy, weights="equal")
    fit_vega = vl.fit_ssvi(noisy, weights="vega")

    err_eq = fit_eq.vol(noisy.strike, noisy.expiry) - noisy.vol
    err_vg = fit_vega.vol(noisy.strike, noisy.expiry) - noisy.vol
    vega = vl.black76_greeks(
        noisy.forward, noisy.strike, noisy.time, noisy.vol, discount=noisy.discount
    ).vega

    assert float(np.sum(err_eq**2)) < float(np.sum(err_vg**2))
    assert float(np.sum((vega * err_vg) ** 2)) < float(np.sum((vega * err_eq) ** 2))

    p_quote = vl.black76_price(
        noisy.forward, noisy.strike, noisy.time, noisy.vol, discount=noisy.discount, kind=noisy.kind
    )
    p_eq = vl.black76_price(
        noisy.forward,
        noisy.strike,
        noisy.time,
        fit_eq.vol(noisy.strike, noisy.expiry),
        discount=noisy.discount,
        kind=noisy.kind,
    )
    p_vg = vl.black76_price(
        noisy.forward,
        noisy.strike,
        noisy.time,
        fit_vega.vol(noisy.strike, noisy.expiry),
        discount=noisy.discount,
        kind=noisy.kind,
    )
    assert float(np.sum((p_vg - p_quote) ** 2)) < float(np.sum((p_eq - p_quote) ** 2))


def test_spread_weights_resist_wide_outlier_quote() -> None:
    vols = _vols()
    mid = vols.vol.copy()
    bid = mid - 0.001
    ask = mid + 0.001

    # Bump quote 10 in the first expiry upward by 2 vol points and give it a wide spread.
    idx = 10
    true_val = float(mid[idx])
    strike_bumped = float(vols.strike[idx])
    mid[idx] = true_val + 0.02
    bid[idx] = mid[idx] - 0.05
    ask[idx] = mid[idx] + 0.05

    bumped = vl.ImpliedVols(
        vols.valuation,
        vols.expiry,
        vols.strike,
        vols.kind,
        vols.forward,
        vols.discount,
        mid,
        bid,
        ask,
        vols.row,
    )
    smile_eq = vl.fit_svi(bumped, "2027-03-19", weights="equal")
    smile_sp = vl.fit_svi(bumped, "2027-03-19", weights="spread")
    pull_eq = abs(float(smile_eq.vol(strike_bumped)) - true_val)
    pull_sp = abs(float(smile_sp.vol(strike_bumped)) - true_val)
    assert pull_sp < pull_eq
