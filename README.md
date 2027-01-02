<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/hero-dark.svg">
  <img alt="Vollum: arbitrage-free volatility surfaces, in a few lines of Python" src="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/hero-light.svg" width="100%">
</picture>

[![Tests](https://img.shields.io/github/actions/workflow/status/SrikarNarra16/vollum/ci.yml?branch=main&style=flat-square&label=tests&labelColor=16131A&color=4A0F1D)](https://github.com/SrikarNarra16/vollum/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-4A0F1D?style=flat-square&labelColor=16131A)](https://github.com/SrikarNarra16/vollum/blob/main/pyproject.toml)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-4A0F1D?style=flat-square&labelColor=16131A)](https://github.com/SrikarNarra16/vollum/blob/main/LICENSE)
[![Types](https://img.shields.io/badge/types-mypy%20strict-4A0F1D?style=flat-square&labelColor=16131A)](https://github.com/SrikarNarra16/vollum/blob/main/pyproject.toml)
[![Lint](https://img.shields.io/badge/lint-ruff-4A0F1D?style=flat-square&labelColor=16131A)](https://github.com/SrikarNarra16/vollum/blob/main/pyproject.toml)
[![Docs](https://img.shields.io/badge/docs-srikarnarra16.github.io-4A0F1D?style=flat-square&labelColor=16131A)](https://srikarnarra16.github.io/vollum/docs/)
[![Status](https://img.shields.io/badge/status-alpha-B89155?style=flat-square&labelColor=16131A)](https://github.com/SrikarNarra16/vollum/blob/main/CHANGELOG.md)

Vollum turns a raw option chain into an implied-volatility surface that is free
of static arbitrage, checks any surface you give it, and draws the result in a
style fit for a research note. It is written in NumPy and SciPy, typed
throughout, and tested against published values and arbitrary-precision
references.

**Status.** Vollum 0.3 is the current release. The whole road from a raw chain
to an arbitrage-free surface works and is tested: implied volatility, cleaning,
forwards, SVI and SSVI fits, arbitrage checks, the risk-neutral density and
charts. It is alpha software, so names may still change before 1.0; every
change is listed in the [changelog](https://github.com/SrikarNarra16/vollum/blob/main/CHANGELOG.md).
See the [roadmap](#roadmap).

The [documentation](https://srikarnarra16.github.io/vollum/docs/) has a tutorial,
how-to guides, the theory with its references, and every public function. The
[website](https://srikarnarra16.github.io/vollum/) shows the sample chain's fit
working in your browser.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/divider-dark.svg">
  <img alt="" src="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/divider-light.svg" width="100%">
</picture>

## What works today

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/pipeline-dark.svg">
  <img alt="Seven steps from quotes to a surface, all built and tested: quotes, cleaning, forwards, implied volatility, the SVI and SSVI fits, the arbitrage checks, and density and charts." src="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/pipeline-light.svg" width="100%">
</picture>

- **Prices** for European calls and puts under Black–Scholes–Merton (spot, rate,
  dividend yield) and Black-76 (forward, discount factor), for any broadcastable
  array of inputs.
- **Greeks** for both models: delta, gamma, vega, theta, rho, vanna, volga, speed,
  zomma, color and ultima.
- **Implied volatility** with Peter Jäckel's "Let's Be Rational": two
  Householder steps from a rational first guess. Every answer is then checked
  against its own price, and any point the check cannot certify is solved
  again by bisection, so a bad input never returns a plausible-looking wrong
  number.
- **Clear failures.** A price below intrinsic value or above the no-arbitrage
  maximum has no implied volatility. Vollum returns `nan` for it, or, with
  `on_error="raise"`, tells you how many prices failed, why, and where the first
  one is.
- **Option chains** from pandas, Polars or PyArrow, through
  [Narwhals](https://narwhals-dev.github.io/narwhals/), or from plain arrays.
- **Quote cleaning** that drops crossed, unbid, expired, stale and duplicate
  quotes and keeps a report of every row it dropped and why, so nothing goes
  missing silently.
- **Forwards and discount factors** for each expiry from put–call parity. The
  line is fitted by Huber regression with each pair scaled by its own bid–ask
  band, so one bad quote cannot drag the forward away.
- **Raw SVI** fitted to each expiry by the quasi-explicit method: the three
  linear parameters are solved exactly for each pair of the other two, which
  makes the fit fast and free of starting guesses.
- **Butterfly arbitrage checks** with Durrleman's condition, scanned across the
  whole smile and refined to the exact strikes where it fails, along with the
  wing slopes and the minimum variance.
- **SSVI across expiries**, Gatheral and Jacquier's surface, fitted to every
  expiry at once. The fit keeps its parameters inside the paper's no-arbitrage
  conditions, so the surface is free of static arbitrage by construction, at the
  fitted expiries and every date between them.
- **Calendar arbitrage checks** for smiles fitted one expiry at a time: every
  strike range where total variance falls from one expiry to the next, found
  to the root.
- **Risk-neutral density** from any smile or surface by Breeden and
  Litzenberger's formula, worked out from the smile's own derivatives rather
  than by differencing prices, with its distribution and quantiles.
- **A sample chain** of 691 quotes across six expiries, with the faults real
  data has, to learn on and test against. It is synthetic, so it carries no
  licence beyond Vollum's own.
- **Weights in the fits**: every quote counts equally by default, or pass
  `weights="vega"` to fit in option price, or `weights="spread"` to let tightly
  quoted strikes lead.
- **SVI surfaces** that join smiles fitted one expiry at a time and fill the dates
  between them without adding arbitrage, by Gatheral and Jacquier's call-price
  mixing. Smiles that cross in the wings are refused by name.
- **SABR** implied volatility by Hagan et al.'s formula, checked against a
  60-digit reference.
- **Charts** of a smile against its quotes, of total variance across expiries,
  of the density, and of the whole surface as a heatmap or in 3D, in the Vollum
  house style by day and by night. Matplotlib stays optional:
  `pip install "vollum[plot]"`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/divider-dark.svg">
  <img alt="" src="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/divider-light.svg" width="100%">
</picture>

## Accuracy

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/accuracy-dark.svg">
  <img alt="Scatter of 1,200 round-trip implied volatility errors, all far below the 1e-12 test tolerance" src="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/accuracy-light.svg" width="100%">
</picture>

These claims are what the test suite checks on every commit, on Linux, macOS
and Windows.

| What is checked | Against | Tolerance |
| --- | --- | --- |
| Normalized Black price | `mpmath` at 60 digits, all four regions of the method | 16 (1 + h² + t²) ε |
| Textbook prices and Greeks | Hull, Haug | 4 decimal places, as printed |
| Price → vol → price | the original price | relative 1e-12 |
| Vol from a 60-digit reference price | `mpmath` root finding | relative 1e-13 |
| Greeks | Richardson finite differences | relative 1e-7 (first order), 1e-5 (second) |
| Implied vol of a 10,000-option chain | the vols it was priced from | relative 1e-12, in one call |
| Forward and discount factor | the values a synthetic chain was priced with | relative 1e-10 |
| Raw SVI fit | any smile SVI can make, refitted from 25 points | 1e-11 of the largest variance |
| Durrleman's g | the density from 50-digit second differences of prices | relative 1e-10 |
| Butterfly check | Gatheral and Jacquier's theorem 4.2, and their example 3.1 | every case |
| SSVI total variance and its slopes | `mpmath` at 60 digits | relative 1e-13 |
| SSVI fit | the surface a chain was priced from | relative 1e-10 in θ, 1e-8 in curvature |
| SSVI free of arbitrage | Gatheral and Jacquier's theorems 4.1 and 4.2, checked on a grid | every case |
| Calendar check | the crossing points of two smiles, by `mpmath` root finding | 1e-13 in log-moneyness |
| Density and its distribution | Breeden and Litzenberger, from 60-digit differences of prices | relative 1e-12 |
| Density of a flat smile | Black's lognormal | relative 1e-12 |

Here ε is machine epsilon, and h and t are the scaled moneyness and volatility
of Jäckel's paper. Property tests draw thousands of random inputs per run
across strikes, maturities and volatilities that span many orders of magnitude.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/divider-dark.svg">
  <img alt="" src="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/divider-light.svg" width="100%">
</picture>

## Install

Vollum needs Python 3.12 or later; NumPy, SciPy and Narwhals come with it.

```sh
pip install vollum            # or: uv add vollum
pip install "vollum[plot]"    # with Matplotlib, for the charts
```

To work on Vollum itself, clone it and run `uv sync`;
[CONTRIBUTING.md](https://github.com/SrikarNarra16/vollum/blob/main/CONTRIBUTING.md)
has the rest.

## Quickstart

```python
import numpy as np
import vollum

# Hull, Options, Futures and Other Derivatives, example 15.6
vollum.black_scholes_price(42.0, 40.0, 0.5, 0.2, rate=0.1, kind="call")
# 4.7594

greeks = vollum.black_scholes_greeks(42.0, 40.0, 0.5, 0.2, rate=0.1)
greeks.delta, greeks.gamma
# 0.7791, 0.0500

# A whole chain at once: strikes across, expiries down
strikes = np.linspace(80.0, 120.0, 9)
expiries = np.array([[0.25], [0.5], [1.0]])
vols = 0.2 + 0.1 * ((strikes - 100.0) / 100.0) ** 2
prices = vollum.black76_price(100.0, strikes, expiries, vols, discount=0.98, kind="put")

recovered = vollum.implied_vol_black76(prices, 100.0, strikes, expiries, discount=0.98, kind="put")
np.abs(recovered - vols).max()
# about 2e-16
```

Charts pick up the house style inside one `with` block:

```python
import matplotlib.pyplot as plt
import vollum.plot

with vollum.plot.style():  # or style(dark=True)
    fig, ax = plt.subplots()
    ax.plot(strikes, vols)
    ax.set_title("The smile is steepest at the shortest expiry")
```

### From a chain to an arbitrage-free surface

Vollum ships a sample chain: 691 quotes on an index, across six expiries, with
the faults real data has. It is synthetic, so you can use it for anything.

```python
import datetime as dt
import vollum as vl
from vollum.data import sample_chain

chain = sample_chain().clean(max_age=dt.timedelta(minutes=15))
print(chain.report)
# Kept 634 of 691 quotes. Dropped 57:
#    1 crossed (bid above ask)
#   47 zero bid
#    8 stale
#    1 duplicate

curve = vl.forwards(chain)  # forward and discount factor for each expiry
vols = vl.implied_vol(chain, curve)
surface = vl.fit_ssvi(vols)  # every expiry at once
print(surface)
# SSVI surface, power-law curvature: rho=-0.6931, eta=1.105, gamma=0.4015.
# Fitted to 289 quotes; rmse 0.16 vol points, worst 0.49.
#
# expiry       years     forward  ATM vol
# 2027-02-19   0.094     4823.83   18.35%
# 2027-03-19   0.171     4833.09   18.85%
# 2027-04-16   0.247     4842.36   19.26%
# 2027-06-18   0.420     4863.29   19.92%
# 2027-09-17   0.669     4893.73   20.45%
# 2027-12-17   0.919     4924.31   20.69%

print(surface.check_arbitrage())
# No static arbitrage at the 6 fitted expiries: every smile passes Durrleman's condition, and total variance rises with the expiry at every strike.
# The parameters meet Gatheral and Jacquier's conditions, so expiries in between are free of static arbitrage too.
```

Fit each expiry on its own and every smile passes the butterfly check, yet
the smiles cross in the wing, which is calendar arbitrage:

```python
smiles = [vl.fit_svi(vols, expiry=e) for e in vols.expiries]
print(vl.check_calendar(smiles))
# Calendar arbitrage between 2 of 5 pairs of expiries.
#   2027-04-16 to 2027-06-18: total variance falls for every k above 0.5318, and by more the further out the wing goes.
#   2027-09-17 to 2027-12-17: total variance falls for every k above 1.1708, and by more the further out the wing goes.
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/calendar-dark.svg">
  <img alt="Total variance by expiry on the sample chain. Fitted one expiry at a time, 2 of 5 pairs of smiles cross, which is calendar arbitrage; the SSVI surface fitted to all expiries at once has no crossings." src="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/calendar-light.svg" width="100%">
</picture>

The surface gives a volatility for any strike and date, and the market's
distribution for the underlying at each expiry:

```python
print(round(float(surface.vol(4800.0, "2027-05-21")), 4))  # between two expiries
# 0.2018

density = surface.density("2027-03-19")
print(density.quantile([0.1, 0.5, 0.9]).round())
# [4315. 4901. 5257.]
```

Three charts show it all, each with a title that says what it shows:

```python
import vollum.plot

vollum.plot.smile(surface, vols, expiry="2027-03-19")  # the fit against its quotes
vollum.plot.total_variance(smiles)  # crossings in red
vollum.plot.density(density, dark=True)  # the middle 80% shaded
```

A smile can look fine and still allow arbitrage. This one, from Gatheral and
Jacquier's paper, has positive variance and gentle wings, yet its implied
density is negative between two strikes:

```python
vogt = vl.RawSVI(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
print(vogt.check_arbitrage(forward=4850.0))
# Butterfly arbitrage.
#   g falls to -0.03286 at k = 0.8793, negative on
#     k from 0.6424 to 1.2569 (strikes 9,220.11 to 17,045.59)
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/divider-dark.svg">
  <img alt="" src="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/divider-light.svg" width="100%">
</picture>

## Roadmap

| Version | What it adds |
| --- | --- |
| 0.1 Core | Prices, Greeks and implied vol; chain cleaning and forwards; SVI per expiry and SSVI across expiries; butterfly and calendar arbitrage checks; risk-neutral density; smile, total variance and density charts; a sample dataset; documentation |
| 0.2 Parameterizations | Natural and jump-wings SVI, a put–call parity check, third-order Greeks, Polars in every guide |
| 0.3 Models (this release) | SABR implied vol, SVI surfaces between expiries, vega and spread weights in the fits, heatmap and 3D surface charts |
| 0.4 Models, continued | Extended SSVI, SABR calibration, Cboe and Deribit data loaders |
| 0.5 Dynamics | Heston calibration, Dupire local volatility, an optional Numba backend, conda-forge |
| 0.6 Products | Variance swaps, a VIX-style index, sticky-strike and sticky-delta scenarios |
| 1.0 Stable | A frozen API, complete docs, a deprecation policy and a paper for the Journal of Open Source Software |

Out of scope: exotic pricing, market-data services, paid data and trading systems.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/divider-dark.svg">
  <img alt="" src="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/divider-light.svg" width="100%">
</picture>

## Contributing

Vollum is built to be easy to contribute to. Setup is one command, every
`good first issue` names the files to touch and the test to write, and every
pull request gets a first review within 48 hours. Start with
[CONTRIBUTING.md](https://github.com/SrikarNarra16/vollum/blob/main/CONTRIBUTING.md).

Thank you to everyone whose work is in Vollum:
[@ShashankS1011](https://github.com/ShashankS1011).

## Citing Vollum

If Vollum helps your research, please cite it using
[CITATION.cff](https://github.com/SrikarNarra16/vollum/blob/main/CITATION.cff); GitHub's "Cite this repository" button formats it
for you. Please also cite the method you relied on:

- P. Jäckel, "Let's Be Rational", *Wilmott* 2015(75), 40–53, 2015.
  [doi:10.1002/wilm.10395](https://doi.org/10.1002/wilm.10395)
- J. Gatheral and A. Jacquier, "Arbitrage-free SVI volatility surfaces",
  *Quantitative Finance* 14(1), 59–71, 2014.
  [doi:10.1080/14697688.2013.819986](https://doi.org/10.1080/14697688.2013.819986)
- D. T. Breeden and R. H. Litzenberger, "Prices of state-contingent claims
  implicit in option prices", *Journal of Business* 51(4), 621–651, 1978.
  [doi:10.1086/296025](https://doi.org/10.1086/296025)

## License

BSD 3-Clause. See [LICENSE](https://github.com/SrikarNarra16/vollum/blob/main/LICENSE).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/divider-dark.svg">
  <img alt="" src="https://raw.githubusercontent.com/SrikarNarra16/vollum/main/assets/readme/divider-light.svg" width="100%">
</picture>

<sub>Vollum is set in Source Serif 4 and IBM Plex. Its artwork is drawn by <code>scripts/render_readme_art.py</code>; the accuracy and calendar charts are recomputed by the library each time it runs.</sub>
