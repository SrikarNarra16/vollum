"""The sample chain: it loads, it cleans as documented, and a fit finds the truth."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

import vollum as vl
from vollum import data


@pytest.fixture(scope="module")
def chain() -> vl.OptionChain:
    return data.sample_chain().clean(max_age=dt.timedelta(minutes=15))


def test_sample_chain_loads() -> None:
    raw = data.sample_chain()
    assert len(raw) == 691
    assert raw.valuation == np.datetime64(data.SAMPLE_VALUATION, "s")
    assert [str(e)[:10] for e in raw.expiries] == list(data.SAMPLE_EXPIRIES)
    assert raw.updated is not None
    assert set(np.unique(raw.kind)) == {-1.0, 1.0}
    assert raw.report is None


def test_cleaning_finds_the_planted_faults(chain: vl.OptionChain) -> None:
    report = chain.report
    assert report is not None
    assert str(report).splitlines() == [
        "Kept 634 of 691 quotes. Dropped 57:",
        "   1 crossed (bid above ask)",
        "  47 zero bid",
        "   8 stale",
        "   1 duplicate",
    ]


def test_forwards_match_the_truth(chain: vl.OptionChain) -> None:
    curve = vl.forwards(chain)
    np.testing.assert_allclose(curve.forward, data.sample_forward(curve.time), rtol=1e-5)
    np.testing.assert_allclose(curve.discount, data.sample_discount(curve.time), rtol=2e-5)


def test_ssvi_fit_finds_the_surface_within_the_noise(chain: vl.OptionChain) -> None:
    vols = vl.implied_vol(chain, vl.forwards(chain))
    surface = vl.fit_ssvi(vols)
    assert 0.0012 < surface.rmse < 0.0020  # the noise is 0.15 vol points
    truth = data.SAMPLE_SSVI
    assert isinstance(surface.params.phi, vl.PowerLawPhi)
    assert isinstance(truth.phi, vl.PowerLawPhi)
    assert surface.params.rho == pytest.approx(truth.rho, abs=0.02)
    assert surface.params.phi.eta == pytest.approx(truth.phi.eta, abs=0.03)
    assert surface.params.phi.gamma == pytest.approx(truth.phi.gamma, abs=0.02)
    np.testing.assert_allclose(surface.atm_vol, data.sample_atm_vol(surface.time), atol=0.001)
    report = surface.check_arbitrage()
    assert report.ok
    assert report.conditions_ok


def test_svi_fits_one_by_one_cross_in_the_wings(chain: vl.OptionChain) -> None:
    """The case for SSVI: separate fits are each fine but disagree past the quotes."""
    vols = vl.implied_vol(chain, vl.forwards(chain))
    smiles = [vl.fit_svi(vols, e) for e in vols.expiries]
    assert all(s.check_arbitrage().ok for s in smiles)
    report = vl.check_calendar(smiles)
    assert not report.ok
    for pair in report.failures:
        assert pair.intervals[-1][1] == np.inf  # the right wing, beyond the last strike
        assert pair.intervals[0][0] > 0.4


def test_truth_helpers() -> None:
    assert float(data.sample_forward(0.0)) == data.SAMPLE_SPOT
    assert float(data.sample_discount(1.0)) == pytest.approx(np.exp(-0.04))
    assert float(data.sample_atm_vol(0.0)) == pytest.approx(0.175)
    assert data.SAMPLE_SSVI.free_of_static_arbitrage
