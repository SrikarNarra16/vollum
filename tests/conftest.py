"""Shared fixtures: high-precision references and Hypothesis profiles."""

from __future__ import annotations

import os

import mpmath as mp
import numpy as np
from hypothesis import HealthCheck, settings

import vollum as vl

settings.register_profile("default", max_examples=200, deadline=None)
settings.register_profile(
    "ci", max_examples=1_000, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.register_profile("dev", max_examples=50, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))

mp.mp.dps = 60
EPS = 2.0**-52


def mp_normalized_black(x: float, s: float) -> mp.mpf:
    """b(x, s) in 60-digit arithmetic, straight from the definition."""
    xm, sm = mp.mpf(x), mp.mpf(s)
    if sm == 0:
        return max(mp.e ** (xm / 2) - mp.e ** (-xm / 2), mp.mpf(0))
    return mp.ncdf(xm / sm + sm / 2) * mp.e ** (xm / 2) - mp.ncdf(xm / sm - sm / 2) * mp.e ** (
        -xm / 2
    )


def mp_black76(f: float, k: float, t: float, vol: float, d: float, call: bool) -> mp.mpf:
    """Discounted Black-76 price in 60-digit arithmetic."""
    fm, km, tm, vm, dm = map(mp.mpf, (f, k, t, vol, d))
    s = vm * mp.sqrt(tm)
    d1 = mp.log(fm / km) / s + s / 2
    d2 = d1 - s
    if call:
        return dm * (fm * mp.ncdf(d1) - km * mp.ncdf(d2))
    return dm * (km * mp.ncdf(-d2) - fm * mp.ncdf(-d1))


# --- Synthetic chains -------------------------------------------------------------------

VALUATION = "2027-01-15"


def synthetic_chain(
    smiles: dict[str, tuple[float, float, vl.RawSVI]],
    strikes: np.ndarray,
    *,
    valuation: str = VALUATION,
    half_spread: float = 0.01,
    min_half_spread: float = 0.05,
) -> vl.OptionChain:
    """A chain of calls and puts priced exactly from a raw SVI smile per expiry.

    ``smiles`` maps an expiry to ``(forward, discount, smile)``; strikes are in units of
    the forward. Every strike gets a call and a put whose mid is the model price, with a
    half spread of ``half_spread`` of the price, at least ``min_half_spread``. Bids that
    would go below zero are set to zero.
    """
    when = np.datetime64(valuation, "s")
    expiry, strike, kind, bid, ask = [], [], [], [], []
    for exp, (fwd, disc, smile) in smiles.items():
        t = float((np.datetime64(exp, "s") - when) / np.timedelta64(365 * 86_400, "s"))
        k_abs = fwd * strikes
        vol = smile.vol(np.log(strikes), t)
        for sign in (1.0, -1.0):
            price = vl.black76_price(fwd, k_abs, t, vol, discount=disc, kind=sign)
            half = np.maximum(half_spread * price, min_half_spread)
            expiry += [exp] * strikes.size
            strike.append(k_abs)
            kind.append(np.full(strikes.size, sign))
            bid.append(np.maximum(price - half, 0.0))
            ask.append(price + half)
    return vl.OptionChain.from_arrays(
        valuation=valuation,
        expiry=np.array(expiry, dtype="datetime64[s]"),
        strike=np.concatenate(strike),
        kind=np.concatenate(kind),
        bid=np.concatenate(bid),
        ask=np.concatenate(ask),
    )
