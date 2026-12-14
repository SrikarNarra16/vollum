---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Quickstart

From a raw option chain to an arbitrage-free volatility surface, its density and a
chart, on the sample data that ships with Vollum. It takes about five minutes.

```{code-cell} ipython3
:tags: [remove-cell]
from vollum_docs_charts import show
```

## Load and clean a chain

Vollum ships a sample chain: 691 quotes on an equity index across six expiries, with
the faults real data has. It is synthetic, priced from a known surface, so you can see
how close each step comes to the truth.

```{code-cell} ipython3
import datetime as dt

import vollum as vl
from vollum.data import sample_chain

chain = sample_chain()
chain
```

Cleaning drops quotes that cannot be trusted and says which and why. Quotes older than
`max_age` at the valuation time count as stale.

```{code-cell} ipython3
chain = chain.clean(max_age=dt.timedelta(minutes=15))
print(chain.report)
```

## Find the forwards

Each expiry's forward and discount factor come from put–call parity: a call less a put
at the same strike is worth the discounted forward less the discounted strike. Vollum
fits that line through every pair, robustly, so one bad quote cannot move it.

```{code-cell} ipython3
curve = vl.forwards(chain)
print(curve)
```

The sample was priced with a forward of $4812.5\,e^{0.025t}$ and a discount factor of
$e^{-0.04t}$. The fitted forwards land within a few hundredths of a point of those:

```{code-cell} ipython3
from vollum.data import sample_forward

(curve.forward - sample_forward(curve.time)).round(3)
```

## Invert the implied volatilities

```{code-cell} ipython3
vols = vl.implied_vol(chain, curve)
vols
```

By default only out-of-the-money quotes are used, calls above the forward and puts
below it, because they are the liquid side of each strike. Each has a bid, mid and ask
volatility.

## Fit a surface

{func}`~vollum.fit_ssvi` fits Gatheral and Jacquier's SSVI surface to every expiry at
once and keeps its parameters inside the conditions that rule out static arbitrage.

```{code-cell} ipython3
surface = vl.fit_ssvi(vols)
print(surface)
```

```{code-cell} ipython3
print(surface.check_arbitrage())
```

The surface gives a volatility at any strike and date, including dates between the
quoted expiries:

```{code-cell} ipython3
float(surface.vol(4800.0, "2027-05-21"))
```

## See the market's distribution

The risk-neutral density at an expiry comes from the smile's own derivatives, by
Breeden and Litzenberger's formula:

```{code-cell} ipython3
density = surface.density("2027-03-19")
density.quantile([0.1, 0.5, 0.9]).round()
```

## Draw it

Charts need the plot extra, `pip install "vollum[plot]"`. Each one has a title that
says what it shows.

```{code-cell} ipython3
:tags: [remove-output]
import vollum.plot

vollum.plot.smile(surface, vols, expiry="2027-03-19")
```

```{code-cell} ipython3
:tags: [remove-input]
show(lambda dark: vollum.plot.smile(surface, vols, expiry="2027-03-19", dark=dark))
```

```{code-cell} ipython3
:tags: [remove-output]
vollum.plot.density(density)
```

```{code-cell} ipython3
:tags: [remove-input]
show(lambda dark: vollum.plot.density(density, dark=dark))
```

## Next

- The [tutorial](../tutorial/raw-chain-to-surface.ipynb) takes the same chain slowly and
  shows what goes wrong when smiles are fitted one expiry at a time.
- [Building an arbitrage-free surface from scratch](../guide/surface-from-scratch.md)
  explains each step and why it is done that way.
- [Read a chain from a data frame](../how-to/read-data-frames.md) shows how to bring your
  own quotes in from pandas, Polars or PyArrow.
