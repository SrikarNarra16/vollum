# Benchmarks

How long Vollum takes over the work it does, and how it compares with two libraries
that do some of the same work one option at a time: [vollib](https://github.com/vollib/vollib),
which wraps Peter Jäckel's *Let's Be Rational*, and [QuantLib](https://www.quantlib.org)'s
Python bindings. Neither fits SVI or SSVI, so those rows are Vollum's alone.

```{include} benchmarks/results.md
```

## What was timed

Implied volatility and prices
: Ten thousand out-of-the-money options on a forward of 4,812.5, with expiries from a
  week to two years, volatilities from 8% to 60%, a 4% rate, and strikes from three
  standard deviations below the forward to two and a half above it. Every price is one a
  market would quote. Each library recovers the volatility from the price, and the last
  column is the largest gap between what it recovered and the volatility that made the
  price. QuantLib is asked for an accuracy of 10{sup}`-12`, because its default stops at
  10{sup}`-6`.

SVI fit
: {func}`~vollum.fit_svi` on each of the sample chain's six expiries, averaged. It
  searches a 21 by 21 grid over the two nonlinear parameters, then refines the three
  best starting points with Nelder–Mead and a trust-region solver. That costs time and
  buys a fit that does not depend on a starting guess. A desk that refits one smile at a time can live with a fifth of a second;
  one that refits thousands will want something faster.

SSVI fit
: {func}`~vollum.fit_ssvi` on all six expiries at once. It fits three shared parameters
  and one at-the-money variance per expiry from three starting points read off the
  quotes, each refined by a trust-region solver with the exact Jacobian, and finishes
  well before a single SVI smile does.

Sample chain to fitted surface
: Everything in the [quickstart](getting-started/quickstart.md): clean the chain, find
  the forwards, invert the prices and fit SSVI.

## How it was timed

Each number is the median wall-clock time of several runs, after one run to warm up,
with NumPy held to one thread. The vollib and QuantLib rows call the library once per
option from a Python loop, which is how those libraries are used from Python, so part
of their time is the loop itself. Timings on another machine will differ; the ratios
between libraries tend to hold better than the times themselves.

## Run them yourself

The page's numbers come from one script, which writes the table above:

```console
$ uv run --with vollib --with QuantLib python benchmarks/report.py
```

The same operations run as [pytest-benchmark](https://pytest-benchmark.readthedocs.io)
tests, which keep a history to compare a change against:

```console
$ uv run --group bench pytest benchmarks --benchmark-autosave
$ uv run --group bench pytest benchmarks --benchmark-compare
```
