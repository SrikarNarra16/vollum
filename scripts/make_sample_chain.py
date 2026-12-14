"""Write the sample option chain shipped in ``src/vollum/data/sample_chain.csv``.

Run it from the repository root with ``uv run python scripts/make_sample_chain.py``.
The quotes are priced from the SSVI surface documented in :mod:`vollum.data`, with
noise and the faults described there, from a fixed random seed, so running it again
writes the same file on the same versions of NumPy and Vollum.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

import vollum as vl
from vollum.data import (
    SAMPLE_EXPIRIES,
    SAMPLE_SSVI,
    SAMPLE_VALUATION,
    sample_atm_vol,
    sample_discount,
    sample_forward,
)

OUT = Path(__file__).resolve().parents[1] / "src" / "vollum" / "data" / "sample_chain.csv"
SEED = 20270115
VOL_NOISE = 0.0015
HALF_SPREAD = 0.0025
"""Half the bid–ask spread at the money, in volatility."""
WING_SPREAD = 0.0015
"""How much the half-spread widens per at-the-money standard deviation from the money."""
LOW_SDS, HIGH_SDS = 5.0, 3.0
"""Strikes run this many at-the-money standard deviations below and above the forward."""
STALE = 8


def tick(price: np.ndarray) -> np.ndarray:
    return np.where(price < 3.0, 0.05, 0.10)


def main() -> None:
    rng = np.random.default_rng(SEED)
    valuation = np.datetime64(SAMPLE_VALUATION, "s")
    rows: list[dict[str, str]] = []
    for expiry in SAMPLE_EXPIRIES:
        when = np.datetime64(expiry, "s")
        t = float((when - valuation) / np.timedelta64(365 * 86_400, "s"))
        forward, discount = float(sample_forward(t)), float(sample_discount(t))
        theta = float(sample_atm_vol(t)) ** 2 * t
        sd = math.sqrt(theta)
        step = 50.0 if t < 0.3 else 100.0
        lo = math.ceil(forward * math.exp(-LOW_SDS * sd) / step) * step
        hi = math.floor(forward * math.exp(HIGH_SDS * sd) / step) * step
        strikes = np.arange(lo, hi + step / 2, step)
        k = np.log(strikes / forward)
        vol = np.sqrt(SAMPLE_SSVI.total_variance(k, theta) / t)
        vol = vol + VOL_NOISE * rng.standard_normal(strikes.size)
        half = HALF_SPREAD + WING_SPREAD * np.abs(k) / sd
        for sign, name in ((1.0, "call"), (-1.0, "put")):
            bid = vl.black76_price(forward, strikes, t, vol - half, discount=discount, kind=sign)
            ask = vl.black76_price(forward, strikes, t, vol + half, discount=discount, kind=sign)
            bid = np.floor(bid / tick(bid) + 1e-9) * tick(bid)
            ask = np.ceil(ask / tick(ask) - 1e-9) * tick(ask)
            age = rng.integers(1, 300, strikes.size)
            for i, strike in enumerate(strikes):
                rows.append(
                    {
                        "expiry": expiry,
                        "strike": f"{strike:.0f}",
                        "kind": name,
                        "bid": f"{bid[i]:.2f}",
                        "ask": f"{ask[i]:.2f}",
                        "updated": str(valuation - np.timedelta64(int(age[i]), "s")),
                    }
                )

    # The faults real data has. Each is on a quote that matters to a fit: near the
    # money, out of the money.
    near = [
        i for i, r in enumerate(rows) if float(r["bid"]) > 0.0 and 20.0 < float(r["ask"]) < 120.0
    ]
    picks = rng.choice(near, size=STALE + 2, replace=False)
    crossed, duplicated, stale = picks[0], picks[1], picks[2:]
    r = rows[crossed]
    r["bid"], r["ask"] = f"{float(r['ask']) + 0.5:.2f}", r["bid"]
    for i in stale:
        late = int(rng.integers(3_900, 9_000))
        rows[i]["updated"] = str(valuation - np.timedelta64(late, "s"))
    copy = dict(rows[duplicated])
    copy["bid"] = f"{float(copy['bid']) + 0.1:.2f}"
    copy["ask"] = f"{float(copy['ask']) + 0.1:.2f}"
    rows.insert(duplicated + 1, copy)

    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} quotes to {OUT.relative_to(Path.cwd())}.")


if __name__ == "__main__":
    main()
