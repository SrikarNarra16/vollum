"""Implied volatility for a whole chain."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest

import vollum as vl

from .conftest import synthetic_chain

SMILE = vl.RawSVI(a=0.02, b=0.15, rho=-0.6, m=0.03, sigma=0.12)
STRIKES = np.exp(np.linspace(-0.4, 0.3, 15))


def _chain() -> vl.OptionChain:
    return synthetic_chain(
        {"2027-03-19": (4850.0, 0.9965, SMILE), "2027-06-18": (4900.0, 0.985, SMILE)},
        STRIKES,
    ).clean()


def test_out_of_the_money_quotes_give_back_the_smile() -> None:
    chain = _chain()
    vols = vl.implied_vol(chain, vl.forwards(chain))
    assert len(vols) == 30  # one quote per strike, at each of two expiries
    assert np.all(np.where(vols.kind > 0, vols.strike >= vols.forward, vols.strike < vols.forward))
    want = SMILE.vol(vols.log_moneyness, vols.time)
    np.testing.assert_allclose(vols.vol, want, rtol=1e-10)
    np.testing.assert_allclose(vols.total_variance, want**2 * vols.time, rtol=1e-9)
    assert np.all(vols.bid_vol < vols.vol)
    assert np.all(vols.vol < vols.ask_vol)
    np.testing.assert_array_equal(vols.row, np.sort(vols.row))


def test_all_quotes_on_request() -> None:
    chain = _chain()
    vols = vl.implied_vol(chain, vl.forwards(chain), quotes="all")
    assert len(vols) == len(chain)
    np.testing.assert_allclose(vols.vol, SMILE.vol(vols.log_moneyness, vols.time), rtol=1e-8)
    with pytest.raises(ValueError, match="'otm' or 'all'"):
        vl.implied_vol(chain, vl.forwards(chain), quotes="itm")  # type: ignore[arg-type]


def test_expiries_without_a_forward_keep_their_quotes() -> None:
    chain = _chain()
    curve = vl.forwards(chain.select("2027-03-19"))
    vols = vl.implied_vol(chain, curve)
    june = vols.select("2027-06-18")
    assert len(june) == 2 * STRIKES.size
    assert np.isnan(june.vol).all()
    assert np.isnan(june.forward).all()
    assert "with a vol" in repr(vols)


def test_select_frames_and_read_only() -> None:
    chain = _chain()
    vols = vl.implied_vol(chain, vl.forwards(chain))
    assert [str(e)[:10] for e in vols.expiries] == ["2027-03-19", "2027-06-18"]
    with pytest.raises(ValueError, match="No quote expires on 2027-09-17"):
        vols.select("2027-09-17")
    with pytest.raises(ValueError, match="read-only"):
        vols.vol[0] = 0.0
    frame = vols.to_frame()
    assert isinstance(frame, pd.DataFrame)
    assert {"log_moneyness", "time", "vol", "bid_vol", "ask_vol", "row"} <= set(frame.columns)
    assert frame["kind"].iloc[0] in {"call", "put"}
    polars = vols.to_frame("polars")
    assert isinstance(polars, pl.DataFrame)
    np.testing.assert_allclose(polars["vol"].to_numpy(), vols.vol)
