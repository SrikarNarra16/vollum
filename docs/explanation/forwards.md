---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Forwards from put–call parity

Implied volatility is measured against a forward, and a wrong forward bends every
smile: puts and calls at the same strike come out with different volatilities, and the
smile's minimum slides away from the money. Vollum does not ask you for a forward. It
reads one from the quotes.

## Parity

A call minus a put with the same strike and expiry pays {math}`S_T - K` at expiry
whatever happens, which is a forward contract. So, with no assumptions about the
underlying's distribution,

$$
C - P = D\,(F - K).
$$

Across the strikes of one expiry, call-minus-put is a straight line in {math}`K`, with
slope {math}`-D` and intercept {math}`DF`. Fitting that line gives both the forward and
the discount factor from the chain itself (Stoll, 1969), with no rate curve and no
dividend forecast. It is the right forward for implied volatility because it is the one
the option prices already agree on.

The Cboe's VIX calculation also reads its forward from parity, but at the single strike
where call and put prices are closest, and with a rate it supplies. A line through every
pair needs neither, and one stale quote moves it less.

## Quotes are not prices

A pair's mids can sit anywhere inside the parity band

$$
C^{\text{bid}} - P^{\text{ask}} \;\le\; D\,(F - K) \;\le\; C^{\text{ask}} - P^{\text{bid}},
$$

and a pair outside it is a quote that is stale, mistyped or about to be traded away. So
Vollum measures each pair's residual in units of half the width of its own band and fits
the line by Huber regression (Huber, 1964): a residual within the band counts fully, as
in least squares, and beyond it counts only in proportion to its size, so one bad pair
has a bounded effect on the answer. All expiries are solved together, by iteratively
reweighted least squares in a few vectorized sums.

## One bad quote

On the sample chain the fit recovers the forward the quotes were priced from to within
a cent. Then move one call's bid and ask up by 60 points, as a stale quote might be after
a fall in the market:

```{code-cell} ipython3
import numpy as np
import vollum as vl
from vollum.data import SAMPLE_VALUATION, sample_chain, sample_forward

frame = sample_chain().clean().select("2027-04-16").to_frame()
calls = frame.kind == "call"
middle = np.sort(frame.strike[calls].unique())[30]
stale = frame.copy()
stale.loc[calls & (stale.strike == middle), ["bid", "ask"]] += 60.0


def least_squares_forward(quotes):
    mid = (quotes.bid + quotes.ask) / 2
    c = mid[quotes.kind == "call"].set_axis(quotes.strike[quotes.kind == "call"])
    p = mid[quotes.kind == "put"].set_axis(quotes.strike[quotes.kind == "put"])
    strikes = c.index.intersection(p.index)
    slope, intercept = np.polyfit(strikes, c[strikes] - p[strikes], 1)
    return intercept / -slope


def vollum_forward(quotes):
    chain = vl.OptionChain.from_frame(quotes.drop(columns="row"), valuation=SAMPLE_VALUATION)
    return float(vl.forwards(chain).forward[0])


truth = float(sample_forward(vl.forwards(sample_chain().select("2027-04-16")).time)[0])
print(f"priced from {truth:,.2f}\n")
print(f"{'':16} {'clean':>9}  {'one stale':>9}")
print(f"least squares    {least_squares_forward(frame):9.2f}  {least_squares_forward(stale):9.2f}")
print(f"Vollum (Huber)   {vollum_forward(frame):9.2f}  {vollum_forward(stale):9.2f}")
```

Least squares moves by a point for one quote in sixty; the Huber fit does not move.

## When you know the rate

If you trust a rate, pass it: `vl.forwards(chain, rate=0.04)` fixes the discount factor
at {math}`e^{-rT}` and fits only the forward, which needs a single pair per expiry
instead of two. For most chains, letting the quotes choose both is safer. The slope of
the parity line is the price of a box spread, so the discount factor it gives is the
rate at which the option market itself lends to that expiry, which can differ from any
published rate by more than the forward can tolerate.

## In Vollum

- {func}`~vollum.forwards` fits the curve; {class}`~vollum.ForwardCurve` holds the
  forward, discount factor and zero rate for each expiry, and how many pairs pinned
  each one down.

## Sources

- Huber, P. J. (1964). Robust estimation of a location parameter. *Annals of
  Mathematical Statistics*, 35(1), 73–101. <https://doi.org/10.1214/aoms/1177703732>
- Stoll, H. R. (1969). The relationship between put and call option prices. *Journal of
  Finance*, 24(5), 801–824. <https://doi.org/10.1111/j.1540-6261.1969.tb01694.x>
- Cboe Global Markets. *Cboe Volatility Index: VIX white paper*. Describes the
  single-strike forward of the VIX calculation.
