"""Timing benchmarks for the operations on the benchmark page.

Run them with ``uv run pytest benchmarks``. pytest-benchmark prints a table and, with
``--benchmark-save``, keeps one to compare a later run against.
"""

from __future__ import annotations

import numpy as np
import pytest

import vollum as vl
from vollum.data import sample_chain

from .report import Options

pytestmark = pytest.mark.benchmark


@pytest.fixture(scope="module")
def options() -> Options:
    return Options()


@pytest.fixture(scope="module")
def vols():
    chain = sample_chain().clean()
    return vl.implied_vol(chain, vl.forwards(chain))


def test_implied_vol_10k(benchmark, options: Options) -> None:
    result = benchmark(options.implied_vol)
    np.testing.assert_allclose(result, options.vol, rtol=0, atol=1e-12)


def test_black76_price_10k(benchmark, options: Options) -> None:
    np.testing.assert_allclose(benchmark(options.black76, options.vol), options.price)


def test_svi_fit_one_expiry(benchmark, vols):
    smile = benchmark(vl.fit_svi, vols, "2027-03-19")
    assert smile.check_arbitrage().ok


def test_ssvi_fit_surface(benchmark, vols):
    surface = benchmark(vl.fit_ssvi, vols)
    assert surface.check_arbitrage().ok


def test_chain_to_surface(benchmark):
    def pipeline():
        chain = sample_chain().clean()
        return vl.fit_ssvi(vl.implied_vol(chain, vl.forwards(chain)))

    assert benchmark(pipeline).check_arbitrage().ok
