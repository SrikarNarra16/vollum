"""Black-76 and Black–Scholes prices and Greeks."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import mpmath as mp
import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

import vollum as vl
from vollum._typing import FloatArray

from .conftest import mp_black76

# --- Golden values from textbooks ------------------------------------------------------
# Each is quoted to the precision the book prints.


def test_hull_example_15_6() -> None:
    # Hull, Options, Futures, and Other Derivatives, 11th ed. (2022), Example 15.6.
    call, put = vl.black_scholes_price(42.0, 40.0, 0.5, 0.2, rate=0.1, kind=["call", "put"])
    assert round(float(call), 2) == 4.76
    assert round(float(put), 2) == 0.81


def test_haug_generalised_black_scholes() -> None:
    # Haug, The Complete Guide to Option Pricing Formulas, 2nd ed. (2007), 1.1.6:
    # S = 60, K = 65, T = 0.25, r = b = 8%, sigma = 30%: call 2.1334.
    assert round(float(vl.black_scholes_price(60.0, 65.0, 0.25, 0.3, rate=0.08)), 4) == 2.1334


def test_haug_merton_dividend_yield() -> None:
    # Haug (2007), 1.1.6: S = 100, K = 95, T = 0.5, r = 10%, q = 5%, sigma = 20%: put 2.4648.
    put = vl.black_scholes_price(100.0, 95.0, 0.5, 0.2, rate=0.1, dividend_yield=0.05, kind="put")
    assert round(float(put), 4) == 2.4648


def test_haug_black_76() -> None:
    # Haug (2007), 1.1.6: F = K = 19, T = 0.75, r = 10%, sigma = 28%: call = put = 1.7011.
    d = math.exp(-0.1 * 0.75)
    call, put = vl.black76_price(19.0, 19.0, 0.75, 0.28, discount=d, kind=["call", "put"])
    assert round(float(call), 4) == 1.7011
    assert round(float(put), 4) == 1.7011


# --- Against 60-digit arithmetic --------------------------------------------------------


@given(
    f=st.floats(1.0, 1e4),
    log_k=st.floats(-1.5, 1.5),
    t=st.floats(1e-3, 10.0),
    vol=st.floats(0.01, 2.0),
    r=st.floats(-0.02, 0.15),
    call=st.booleans(),
)
def test_price_matches_reference(
    f: float, log_k: float, t: float, vol: float, r: float, call: bool
) -> None:
    k = f * math.exp(log_k)
    d = math.exp(-r * t)
    ref = mp_black76(f, k, t, vol, d, call)
    assume(ref > mp.mpf("1e-280"))
    got = float(vl.black76_price(f, k, t, vol, discount=d, kind="call" if call else "put"))
    # Rounding ln(F/K) and sigma*sqrt(T) costs about eps times the price's condition
    # number: (1 + h^2 + s^2) through the Gaussian, and e^{|x|/2}/b through the
    # absolute error in x when the normalized price b is small.
    s = vol * math.sqrt(t)
    h = log_k / s
    b = float(ref) / (d * math.sqrt(f * k))
    condition = 1.0 + h * h + s * s + math.exp(0.5 * abs(log_k)) / b
    assert float(abs((mp.mpf(got) - ref) / ref)) <= 32 * condition * 2.0**-52


def test_deep_out_of_the_money_keeps_relative_accuracy() -> None:
    # A naive F*N(d1) - K*N(d2) returns 0 or a negative number here.
    f, k, t, vol = 100.0, 400.0, 0.25, 0.2
    got = float(vl.black76_price(f, k, t, vol))
    ref = mp_black76(f, k, t, vol, 1.0, True)
    assert got > 0.0
    assert float(abs((mp.mpf(got) - ref) / ref)) < 1e-12


# --- Identities -------------------------------------------------------------------------


@given(
    f=st.floats(1.0, 1e4),
    log_k=st.floats(-2.0, 2.0),
    t=st.floats(0.0, 10.0),
    vol=st.floats(0.0, 3.0),
    r=st.floats(-0.05, 0.2),
)
def test_put_call_parity(f: float, log_k: float, t: float, vol: float, r: float) -> None:
    k = f * math.exp(log_k)
    d = math.exp(-r * t)
    call, put = vl.black76_price(f, k, t, vol, discount=d, kind=["call", "put"])
    assert float(call - put) == pytest.approx(d * (f - k), rel=1e-12, abs=1e-12 * (f + k))


def test_black_scholes_is_black_76_on_the_forward() -> None:
    s, k, t, vol, r, q = 4812.5, 5000.0, 0.75, 0.21, 0.043, 0.014
    bs = vl.black_scholes_price(s, k, t, vol, rate=r, dividend_yield=q, kind="put")
    b76 = vl.black76_price(
        s * math.exp((r - q) * t), k, t, vol, discount=math.exp(-r * t), kind="put"
    )
    assert float(bs) == pytest.approx(float(b76), rel=1e-15)


def test_zero_volatility_or_expiry_is_discounted_intrinsic() -> None:
    prices = vl.black76_price(110.0, [100.0, 120.0], [0.0, 1.0], 0.0, discount=0.95)
    assert prices.tolist() == pytest.approx([0.95 * 10.0, 0.0])


def test_model_prices_have_no_static_arbitrage() -> None:
    # Black prices across strikes are decreasing and convex for calls.
    k = np.linspace(50.0, 200.0, 301)
    c = vl.black76_price(100.0, k, 1.0, 0.3)
    assert np.all(np.diff(c) < 0.0)
    assert np.all(np.diff(c, 2) > -1e-12)


def test_kind_can_be_an_array_of_signs() -> None:
    a = vl.black76_price(100.0, 100.0, 1.0, 0.2, kind=np.array([1, -1, 1]))
    b = vl.black76_price(100.0, 100.0, 1.0, 0.2, kind=["call", "put", "C"])
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("kind", ["straddle", "", 0, 2, True])
def test_unknown_kind_is_rejected(kind: object) -> None:
    with pytest.raises(ValueError, match="kind"):
        vl.black76_price(100.0, 100.0, 1.0, 0.2, kind=kind)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "args",
    [
        (-1.0, 100.0, 1.0, 0.2),
        (100.0, 0.0, 1.0, 0.2),
        (100.0, 100.0, -1.0, 0.2),
        (100.0, 100.0, 1.0, -0.2),
    ],
)
def test_out_of_domain_inputs_give_nan(args: tuple[float, float, float, float]) -> None:
    assert np.isnan(vl.black76_price(*args))


def test_returns_float64_of_broadcast_shape() -> None:
    out = vl.black76_price(np.full((4, 1), 100.0), np.linspace(80, 120, 3), 0.5, 0.2)
    assert out.shape == (4, 3)
    assert out.dtype == np.float64


# --- Greeks against finite differences ---------------------------------------------------


@dataclass(frozen=True)
class Case:
    s: float
    log_k: float
    t: float
    vol: float
    r: float
    q: float
    kind: str

    @property
    def k(self) -> float:
        return self.s * math.exp(self.log_k)


CASES = st.builds(
    Case,
    s=st.floats(20.0, 500.0),
    log_k=st.floats(-0.6, 0.6),
    t=st.floats(0.05, 4.0),
    vol=st.floats(0.05, 1.2),
    r=st.floats(-0.01, 0.12),
    q=st.floats(0.0, 0.08),
    kind=st.sampled_from(["call", "put"]),
)


Fn = Callable[[float], float]


def _first(f: Fn, x: float, h: float) -> float:
    """Central difference with one Richardson step: error of order h^4."""

    def central(step: float) -> float:
        return (f(x + step) - f(x - step)) / (2.0 * step)

    return (4.0 * central(0.5 * h) - central(h)) / 3.0


def _second(f: Fn, x: float, h: float) -> float:
    """Second central difference with one Richardson step."""

    def central(step: float) -> float:
        return (f(x + step) - 2.0 * f(x) + f(x - step)) / (step * step)

    return (4.0 * central(0.5 * h) - central(h)) / 3.0


def _check(analytic: FloatArray, numeric: float, scale: float, order: int) -> None:
    # Steps are 1e-3 of each variable's natural scale, so rounding in the price
    # (about 1e-16 of it) is amplified by 1e3 per derivative order.
    rel, abs_ = (1e-7, 1e-11 * scale) if order == 1 else (1e-5, 1e-8 * scale)
    assert float(analytic) == pytest.approx(numeric, rel=rel, abs=abs_)


@given(CASES)
def test_black_scholes_greeks_match_finite_differences(c: Case) -> None:
    k = c.k  # the strike stays fixed while spot moves

    def price(s: float = c.s, vol: float = c.vol, t: float = c.t, r: float = c.r) -> float:
        return float(vl.black_scholes_price(s, k, t, vol, rate=r, dividend_yield=c.q, kind=c.kind))

    def greeks(s: float = c.s, vol: float = c.vol, t: float = c.t) -> vl.Greeks:
        return vl.black_scholes_greeks(s, k, t, vol, rate=c.r, dividend_yield=c.q, kind=c.kind)

    g = greeks()
    hs = 1e-3 * c.s * c.vol * math.sqrt(c.t)
    hv, ht, hr = 1e-3 * c.vol, 1e-3 * c.t, 1e-3 * c.vol / math.sqrt(c.t)
    big = max(c.s, k)

    _check(g.delta, _first(lambda s: price(s=s), c.s, hs), big / hs, 1)
    _check(g.gamma, _second(lambda s: price(s=s), c.s, hs), big / hs**2, 2)
    _check(g.vega, _first(lambda v: price(vol=v), c.vol, hv), big / hv, 1)
    _check(g.volga, _second(lambda v: price(vol=v), c.vol, hv), big / hv**2, 2)
    _check(g.theta, -_first(lambda t: price(t=t), c.t, ht), big / ht, 1)
    _check(g.rho, _first(lambda r: price(r=r), c.r, hr), big / hr, 1)
    vanna = _first(lambda s: _first(lambda v: price(s=s, vol=v), c.vol, hv), c.s, hs)
    _check(g.vanna, vanna, big / (hs * hv), 2)

    # First differences of analytic lower-order Greeks use the same step rule (order 1).
    _check(g.speed, _first(lambda s: float(greeks(s=s).gamma), c.s, hs), big / hs**3, 1)
    _check(g.zomma, _first(lambda v: float(greeks(vol=v).gamma), c.vol, hv), big / (hs**2 * hv), 1)
    _check(g.color, -_first(lambda t: float(greeks(t=t).gamma), c.t, ht), big / (hs**2 * ht), 1)
    _check(g.ultima, _first(lambda v: float(greeks(vol=v).volga), c.vol, hv), big / hv**3, 1)


@given(CASES)
def test_black_76_greeks_match_finite_differences(c: Case) -> None:
    f, k = c.s, c.k

    def price(f_: float = f, vol: float = c.vol, t: float = c.t, r: float = c.r) -> float:
        return float(vl.black76_price(f_, k, t, vol, discount=math.exp(-r * t), kind=c.kind))

    def greeks(f_: float = f, vol: float = c.vol, t: float = c.t) -> vl.Greeks:
        return vl.black76_greeks(f_, k, t, vol, discount=math.exp(-c.r * t), kind=c.kind)

    g = greeks()
    hf = 1e-3 * f * c.vol * math.sqrt(c.t)
    hv, ht, hr = 1e-3 * c.vol, 1e-3 * c.t, 1e-3 * c.vol / math.sqrt(c.t)
    big = max(f, k)

    _check(g.delta, _first(lambda x: price(f_=x), f, hf), big / hf, 1)
    _check(g.gamma, _second(lambda x: price(f_=x), f, hf), big / hf**2, 2)
    _check(g.vega, _first(lambda v: price(vol=v), c.vol, hv), big / hv, 1)
    _check(g.volga, _second(lambda v: price(vol=v), c.vol, hv), big / hv**2, 2)
    # Theta holds the forward and the continuously compounded rate fixed.
    _check(g.theta, -_first(lambda t: price(t=t), c.t, ht), big / ht, 1)
    # Rho holds the forward fixed and moves only the discount factor.
    _check(g.rho, _first(lambda r: price(r=r), c.r, hr), big / hr, 1)
    vanna = _first(lambda x: _first(lambda v: price(f_=x, vol=v), c.vol, hv), f, hf)
    _check(g.vanna, vanna, big / (hf * hv), 2)

    # First differences of analytic lower-order Greeks use the same step rule (order 1).
    _check(g.speed, _first(lambda x: float(greeks(f_=x).gamma), f, hf), big / hf**3, 1)
    _check(g.zomma, _first(lambda v: float(greeks(vol=v).gamma), c.vol, hv), big / (hf**2 * hv), 1)
    # Color holds the forward and the continuously compounded rate fixed, like theta.
    _check(g.color, -_first(lambda t: float(greeks(t=t).gamma), c.t, ht), big / (hf**2 * ht), 1)
    _check(g.ultima, _first(lambda v: float(greeks(vol=v).volga), c.vol, hv), big / hv**3, 1)


@pytest.mark.parametrize(
    ("f", "k", "t", "vol", "d", "call"),
    [
        (120.0, 90.0, 0.5, 0.25, 0.98, True),  # in the money
        (100.0, 100.0, 1.0, 0.20, 0.95, True),  # at the money
        (80.0, 140.0, 0.75, 0.30, 0.97, False),  # far out of the money
        (100.0, 105.0, 0.04, 0.35, 0.998, True),  # short expiry
        (100.0, 85.0, 3.5, 0.22, 0.85, False),  # long expiry
    ],
)
def test_black_76_third_order_greeks_match_mpmath(
    f: float, k: float, t: float, vol: float, d: float, call: bool
) -> None:
    g = vl.black76_greeks(f, k, t, vol, discount=d, kind="call" if call else "put")
    fm, km, tm, vm, dm = map(mp.mpf, (f, k, t, vol, d))
    rate = -mp.log(dm) / tm

    want_speed = float(mp.diff(lambda f_: mp_black76(f_, km, tm, vm, dm, call), fm, 3))
    want_zomma = float(
        mp.diff(
            lambda v_: mp.diff(lambda f_: mp_black76(f_, km, tm, v_, dm, call), fm, 2),
            vm,
            1,
        )
    )
    want_color = float(
        -mp.diff(
            lambda t_: mp.diff(
                lambda f_: mp_black76(f_, km, t_, vm, mp.exp(-rate * t_), call), fm, 2
            ),
            tm,
            1,
        )
    )
    want_ultima = float(mp.diff(lambda v_: mp_black76(fm, km, tm, v_, dm, call), vm, 3))

    # Float64 evaluation loses a few digits near d1 * d2 = 1 or in the wings while the
    # 60-digit mpmath reference stays exact, so 1e-10 relative holds everywhere here.
    assert float(g.speed) == pytest.approx(want_speed, rel=1e-10)
    assert float(g.zomma) == pytest.approx(want_zomma, rel=1e-10)
    assert float(g.color) == pytest.approx(want_color, rel=1e-10)
    assert float(g.ultima) == pytest.approx(want_ultima, rel=1e-10)


def test_greeks_at_zero_volatility_take_their_limits() -> None:
    g = vl.black76_greeks(100.0, [90.0, 110.0, 100.0], 1.0, 0.0, discount=0.9)
    assert g.delta.tolist() == pytest.approx([0.9, 0.0, 0.45])
    for name in ("gamma", "vega", "vanna", "volga", "speed", "zomma", "color", "ultima"):
        values = getattr(g, name)
        assert values[:2].tolist() == [0.0, 0.0]
        assert np.isnan(values[2])  # the limit at the money does not exist


def test_greeks_to_dict() -> None:
    g = vl.black_scholes_greeks(42.0, 40.0, 0.5, 0.2, rate=0.1)
    d = g.to_dict()
    assert set(d) == {
        "delta",
        "gamma",
        "vega",
        "theta",
        "rho",
        "vanna",
        "volga",
        "speed",
        "zomma",
        "color",
        "ultima",
    }
    assert float(d["delta"]) == pytest.approx(0.7791, abs=5e-5)
