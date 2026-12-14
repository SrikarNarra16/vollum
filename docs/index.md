---
myst:
  html_meta:
    description: "Vollum turns a raw option chain into an arbitrage-free implied volatility surface, checks any surface you give it, and draws the result in the house style."
---

# Vollum

```{toctree}
:hidden:
:caption: Guide

getting-started/install
getting-started/quickstart
tutorial/raw-chain-to-surface
guide/surface-from-scratch
how-to/index
```

```{toctree}
:hidden:
:caption: Theory

explanation/index
```

```{toctree}
:hidden:
:caption: Reference

reference/index
benchmarks
changelog
```

```{toctree}
:hidden:
:caption: Contribute

contributing/index
contributing/design
contributing/governance
contributing/releasing
citing
```

::::{container} vl-columns

:::{container}
### Fit
Implied volatility to machine precision by Jäckel's method, then a raw SVI smile
for one expiry or Gatheral and Jacquier's SSVI surface for all of them at once.
[Fit a surface](getting-started/quickstart.md)
:::

:::{container}
### Check
Butterfly and calendar arbitrage, found to the exact strikes where a smile fails,
for any surface you give it, not only Vollum's own.
[Read an arbitrage report](how-to/read-an-arbitrage-report.md)
:::

:::{container}
### Use
The risk-neutral density, vols at any strike and date, and charts in a style fit
for a research note, by day and by night.
[Draw the results](how-to/plot-in-house-style.md)
:::

::::

## From quotes to a surface in five lines

```python
import vollum as vl
from vollum.data import sample_chain

chain = sample_chain().clean()  # drops crossed, unbid and duplicate quotes
curve = vl.forwards(chain)  # forward and discount factor per expiry
vols = vl.implied_vol(chain, curve)  # out-of-the-money quotes, bid, mid and ask
surface = vl.fit_ssvi(vols)  # every expiry at once
surface.check_arbitrage().ok  # True: free of static arbitrage
```

The [quickstart](getting-started/quickstart.md) runs this on the sample chain and shows
what each step returns. Every example in these pages runs each time the docs are built,
so the output you see is the output you will get.

## Where to go next

| If you want to | Read |
| --- | --- |
| Fit your first surface | [Quickstart](getting-started/quickstart.md) |
| Follow one chain from raw quotes to a density | [Tutorial](tutorial/raw-chain-to-surface.ipynb) |
| Understand the whole method, start to finish | [Building an arbitrage-free surface from scratch](guide/surface-from-scratch.md) |
| Do one task: clean, read a data frame, choose a model | [How-to guides](how-to/index.md) |
| See the mathematics and its sources | [Theory](explanation/index.md) |
| Look up a function | [API reference](reference/index.md) |
| Check the speed and accuracy claims | [Benchmarks](benchmarks.md) |
| Add something | [Contributing](contributing/index.md) |
