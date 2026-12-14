r"""A sample option chain to try Vollum on, with the surface it was made from.

:func:`sample_chain` loads a snapshot of index option quotes: six monthly expiries
from five weeks to eleven months, calls and puts at every strike, with bids, asks and
the time each quote last changed. It looks like a day's close on an equity index, with
its skew, its wide spreads in the wings and a few quotes that cleaning should remove,
but it is synthetic: every price was made by ``scripts/make_sample_chain.py`` from the
SSVI surface below, plus noise. Because the truth is known, you can see how close a
fit comes to it.

**The surface behind it.** Spot 4,812.50 on 15 January 2027 at 16:00, an interest
rate of 4% and a dividend yield of 1.5%, both continuously compounded, so the forward
to time :math:`t` is :math:`4812.5\,e^{0.025t}` (:func:`sample_forward`) and the
discount factor :math:`e^{-0.04t}` (:func:`sample_discount`). Implied volatility
follows the SSVI surface :data:`SAMPLE_SSVI` (power-law curvature,
:math:`\rho = -0.7`, :math:`\eta = 1.1`, :math:`\gamma = 0.4`) with at-the-money
volatility :func:`sample_atm_vol`, rising from about 18% at the first expiry to about
21% at the last.

**What was done to it.** Each strike's volatility has normal noise with a standard
deviation of 0.15 vol points added, the same for the call and the put. Bids and asks
are the prices at that volatility less and plus a half-spread of 0.25 vol points,
widening in the wings, rounded outward to ticks of 0.05 below 3.00 and 0.10 above.
A bid that rounds to nothing is zero. Then the data gets the faults real data has:
one crossed quote, one quote listed twice, and a handful of quotes last updated more
than an hour before the close.

**Licence.** The data is synthetic and part of Vollum, under the same BSD 3-Clause
licence as the code. It contains no exchange or vendor data.

Examples:
    >>> import vollum as vl
    >>> from vollum.data import sample_chain
    >>> chain = sample_chain()
    >>> chain
    OptionChain(691 quotes, 6 expiries from 2027-02-19 to 2027-12-17, valuation 2027-01-15T16:00:00)
"""

from __future__ import annotations

import csv
from importlib import resources
from typing import Final

import numpy as np

from vollum._typing import ArrayLike, FloatArray, as_float_array
from vollum.chain import OptionChain
from vollum.ssvi import SSVI, PowerLawPhi

__all__ = [
    "SAMPLE_DIVIDEND_YIELD",
    "SAMPLE_EXPIRIES",
    "SAMPLE_RATE",
    "SAMPLE_SPOT",
    "SAMPLE_SSVI",
    "SAMPLE_VALUATION",
    "sample_atm_vol",
    "sample_chain",
    "sample_discount",
    "sample_forward",
]

SAMPLE_VALUATION: Final = "2027-01-15T16:00:00"
"""When the sample quotes were taken."""

SAMPLE_EXPIRIES: Final = (
    "2027-02-19",
    "2027-03-19",
    "2027-04-16",
    "2027-06-18",
    "2027-09-17",
    "2027-12-17",
)
"""The sample chain's expiries, all third Fridays."""

SAMPLE_SPOT: Final = 4812.5
SAMPLE_RATE: Final = 0.04
SAMPLE_DIVIDEND_YIELD: Final = 0.015

SAMPLE_SSVI: Final = SSVI(rho=-0.7, phi=PowerLawPhi(eta=1.1, gamma=0.4))
"""The SSVI parameters the sample chain was priced from."""

_FILE: Final = "sample_chain.csv"


def sample_atm_vol(time: ArrayLike) -> FloatArray:
    r"""At-the-money implied volatility of the sample surface, :math:`0.21 - 0.035\,e^{-t/0.35}`.

    Args:
        time: Years to expiry.
    """
    t = as_float_array(time)
    return np.asarray(0.21 - 0.035 * np.exp(-t / 0.35), dtype=np.float64)


def sample_chain() -> OptionChain:
    """Load the sample option chain.

    Returns:
        An :class:`~vollum.OptionChain` of 691 quotes, not yet cleaned. Clean it with
        ``max_age`` to drop the stale quotes too.
    """
    expiry: list[str] = []
    strike: list[float] = []
    kind: list[str] = []
    bid: list[float] = []
    ask: list[float] = []
    updated: list[str] = []
    text = resources.files(__package__).joinpath(_FILE).read_text(encoding="utf-8")
    for row in csv.DictReader(text.splitlines()):
        expiry.append(row["expiry"])
        strike.append(float(row["strike"]))
        kind.append(row["kind"])
        bid.append(float(row["bid"]))
        ask.append(float(row["ask"]))
        updated.append(row["updated"])
    return OptionChain.from_arrays(
        valuation=SAMPLE_VALUATION,
        expiry=np.array(expiry, dtype="datetime64[s]"),
        strike=np.array(strike),
        kind=np.array(kind),
        bid=np.array(bid),
        ask=np.array(ask),
        updated=np.array(updated, dtype="datetime64[s]"),
    )


def sample_forward(time: ArrayLike) -> FloatArray:
    r"""Forward of the sample underlying, :math:`4812.5\,e^{(0.04 - 0.015)t}`.

    Args:
        time: Years to expiry.
    """
    t = as_float_array(time)
    carry = SAMPLE_RATE - SAMPLE_DIVIDEND_YIELD
    return np.asarray(SAMPLE_SPOT * np.exp(carry * t), dtype=np.float64)


def sample_discount(time: ArrayLike) -> FloatArray:
    r"""Discount factor of the sample, :math:`e^{-0.04t}`.

    Args:
        time: Years to expiry.
    """
    return np.asarray(np.exp(-SAMPLE_RATE * as_float_array(time)), dtype=np.float64)
