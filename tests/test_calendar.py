"""Calendar spread arbitrage between raw SVI fits to consecutive expiries."""

from __future__ import annotations

import json
import math

import mpmath as mp
import numpy as np
import pytest

import vollum as vl

from .conftest import synthetic_chain


def _smile(expiry: str, params: vl.RawSVI) -> vl.SVISmile:
    return vl.SVISmile(
        expiry=np.datetime64(expiry, "s"),
        time=0.25,
        forward=100.0,
        discount=1.0,
        params=params,
        n_quotes=0,
        rmse=0.0,
        max_error=0.0,
    )


NEAR = vl.RawSVI(a=0.020, b=0.10, rho=-0.4, m=0.0, sigma=0.2)
CROSSING = vl.RawSVI(a=0.005, b=0.15, rho=-0.4, m=0.0, sigma=0.2)
"""Lower at the money than ``NEAR``, steeper in both wings: the two cross twice."""


def test_crossing_smiles_are_found_and_located() -> None:
    smiles = [_smile("2027-03-19", NEAR), _smile("2027-06-18", CROSSING)]
    report = vl.check_calendar(smiles)
    assert not report.ok
    (pair,) = report.pairs
    ((lo, hi),) = pair.intervals

    def gap(k: mp.mpf) -> mp.mpf:
        def w(p: vl.RawSVI) -> mp.mpf:
            return p.a + p.b * (p.rho * (k - p.m) + mp.sqrt((k - p.m) ** 2 + p.sigma**2))

        return w(CROSSING) - w(NEAR)

    # The ends are where the gap crosses minus the tolerance; with none, they are its roots.
    shifted = vl.check_calendar(smiles, tolerance=0.0).pairs[0].intervals[0]
    assert shifted[0] == pytest.approx(float(mp.findroot(gap, -0.14)), abs=1e-13)
    assert shifted[1] == pytest.approx(float(mp.findroot(gap, 0.43)), abs=1e-13)
    assert lo == pytest.approx(float(mp.findroot(lambda k: gap(k) + 1e-10, -0.14)), abs=1e-13)
    assert hi == pytest.approx(float(mp.findroot(lambda k: gap(k) + 1e-10, 0.43)), abs=1e-13)
    k_min = mp.findroot(lambda k: mp.diff(gap, k), 0.09)
    assert pair.argmin == pytest.approx(float(k_min), abs=1e-6)
    assert pair.min_gap == pytest.approx(float(gap(k_min)), rel=1e-10)
    assert report.failures == (pair,)
    assert str(report).splitlines() == [
        "Calendar arbitrage between 1 of 1 pairs of expiries.",
        (
            "  2027-03-19 to 2027-06-18: total variance falls by up to 0.005835 "
            "(at k = 0.0873), on k from -0.1399 to 0.4256."
        ),
    ]
    assert repr(report) == "CalendarReport(ok=False, 1 of 1 fail)"
    assert repr(pair) == "CalendarPair(2027-03-19 to 2027-06-18, ok=False, min_gap=-0.00583485)"
    data = json.loads(json.dumps(report.to_dict()))
    assert data["pairs"][0]["intervals"] == [[lo, hi]]
    assert data["pairs"][0]["earlier"] == "2027-03-19"


def test_order_of_the_smiles_does_not_matter() -> None:
    smiles = [_smile("2027-06-18", CROSSING), _smile("2027-03-19", NEAR)]
    pair = vl.check_calendar(smiles).pairs[0]
    assert str(pair.earlier)[:10] == "2027-03-19"
    assert not pair.ok


def test_a_flatter_wing_below_runs_on_for_ever() -> None:
    # Higher at the money and steeper on the left, but flatter on the right: the later
    # smile drops below the earlier one somewhere in the right wing and stays below.
    later = vl.RawSVI(a=0.03, b=0.10, rho=-0.6, m=0.0, sigma=0.2)
    pair = vl.check_calendar([_smile("2027-03-19", NEAR), _smile("2027-06-18", later)]).pairs[0]
    assert not pair.ok
    assert len(pair.intervals) == 1
    lo, hi = pair.intervals[0]
    assert math.isfinite(lo)
    assert lo > 0.0
    assert hi == math.inf
    assert json.loads(json.dumps(pair.to_dict()))["intervals"][-1][1] == math.inf
    assert str(pair) == (
        f"2027-03-19 to 2027-06-18: total variance falls for every k above {lo:.4f}, "
        "and by more the further out the wing goes."
    )


def test_open_stretches_read_in_words() -> None:
    # The same smiles mirrored in k: now the later one dips in the left wing.
    near = vl.RawSVI(a=NEAR.a, b=NEAR.b, rho=-NEAR.rho, m=NEAR.m, sigma=NEAR.sigma)
    later = vl.RawSVI(a=0.03, b=0.10, rho=0.6, m=0.0, sigma=0.2)
    pair = vl.check_calendar([_smile("2027-03-19", near), _smile("2027-06-18", later)]).pairs[0]
    ((lo, hi),) = pair.intervals
    assert lo == -math.inf
    assert hi < 0.0
    assert f"falls for every k below {hi:.4f}, and by more" in str(pair)
    lower = vl.RawSVI(a=NEAR.a - 0.001, b=NEAR.b, rho=NEAR.rho, m=NEAR.m, sigma=NEAR.sigma)
    pair = vl.check_calendar([_smile("2027-03-19", NEAR), _smile("2027-06-18", lower)]).pairs[0]
    assert pair.intervals == ((-math.inf, math.inf),)
    assert str(pair) == (
        "2027-03-19 to 2027-06-18: total variance falls at every k, "
        "and by more the further out the wing goes."
    )


def test_equal_smiles_are_level_not_arbitrage() -> None:
    report = vl.check_calendar([_smile("2027-03-19", NEAR), _smile("2027-06-18", NEAR)])
    assert report.ok
    assert report.pairs[0].min_gap == 0.0
    assert str(report) == (
        "No calendar arbitrage: total variance rises with the expiry at every strike, "
        "across the one pair of consecutive expiries."
    )
    assert str(report.pairs[0]) == "2027-03-19 to 2027-06-18: total variance rises by at least 0."


def test_tolerance_absorbs_small_dips_only() -> None:
    lower = vl.RawSVI(a=NEAR.a - 1e-12, b=NEAR.b, rho=NEAR.rho, m=NEAR.m, sigma=NEAR.sigma)
    smiles = [_smile("2027-03-19", NEAR), _smile("2027-06-18", lower)]
    assert vl.check_calendar(smiles).ok
    assert not vl.check_calendar(smiles, tolerance=0.0).ok


def test_inputs_are_checked() -> None:
    near = _smile("2027-03-19", NEAR)
    with pytest.raises(ValueError, match="at least two expiries"):
        vl.check_calendar([near])
    with pytest.raises(ValueError, match="share the expiry 2027-03-19"):
        vl.check_calendar([near, near])
    with pytest.raises(ValueError, match="tolerance must not be negative"):
        vl.check_calendar([near, _smile("2027-06-18", NEAR)], tolerance=-1.0)


def test_svi_fits_to_an_ssvi_chain_pass() -> None:
    ssvi = vl.SSVI(rho=-0.7, phi=vl.PowerLawPhi(eta=1.1, gamma=0.4))
    expiries = {"2027-03-19": (4850.0, 0.9965, 0.0063), "2027-06-18": (4900.0, 0.985, 0.0158)}
    chain = synthetic_chain(
        {e: (f, d, ssvi.smile(theta)) for e, (f, d, theta) in expiries.items()},
        np.exp(np.linspace(-0.3, 0.2, 21)),
        half_spread=1e-9,
        min_half_spread=1e-9,
    )
    vols = vl.implied_vol(chain, vl.forwards(chain))
    smiles = [vl.fit_svi(vols, e) for e in expiries]
    assert max(s.rmse for s in smiles) < 1e-9
    report = vl.check_calendar(smiles)
    assert report.ok
    assert len(report.pairs) == 1
    assert report.pairs[0].min_gap > 0.0
