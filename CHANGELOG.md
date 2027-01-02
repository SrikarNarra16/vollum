# Changelog

Every change a user could notice is listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and Vollum uses
[semantic versioning](https://semver.org/spec/v2.0.0.html) from 1.0 onward.

## Unreleased

### Added

- A website at <https://srikarnarra16.github.io/vollum/>, built from `site/`:
  the pipeline, the models and the arbitrage checks, with the sample chain's fit,
  its densities and the whole surface drawn live in the browser.

### Changed

- The documentation moved to <https://srikarnarra16.github.io/vollum/docs/>.
  Every old address sends you on to the same page at its new one.

## 0.3.0

The first model beyond SVI, surfaces built from SVI slices, a choice of weights
in the fits, and two charts that show a whole surface at once. Every feature in
this release came from Shashank Singh
([@ShashankS1011](https://github.com/ShashankS1011)). Nothing from 0.2 was
removed or renamed.

### Added

- `quote_weights()` and the `"equal"`, `"vega"` and `"spread"` weight presets for `fit_svi()` and `fit_ssvi()` ([#45](https://github.com/SrikarNarra16/vollum/pull/45)).
- `SVISurface`, arbitrage-free interpolation in time between fitted SVI slices by the call-price mixing of Gatheral and Jacquier (2014), section 5.3 ([#44](https://github.com/SrikarNarra16/vollum/pull/44)).
- `heatmap()` and `surface3d()` in `vollum.plot`, drawing an SSVI surface in the house style ([#46](https://github.com/SrikarNarra16/vollum/pull/46)).
- `SABR`, Hagan et al.'s (2002) Black-76 implied volatility for the SABR model,
  with parameter checks and `to_dict`/`from_dict`
  ([#43](https://github.com/SrikarNarra16/vollum/pull/43)).

## 0.2.0

Two more ways to write an SVI smile, a put–call parity check for raw chains,
third-order Greeks, and Polars in every guide. Every change in this release
came from Vollum's first outside contributor, Shashank Singh
([@ShashankS1011](https://github.com/ShashankS1011)). Nothing from 0.1 was
removed or renamed.

### Added

- Third-order Greeks for both models: `speed`, `zomma`, `color` and `ultima`,
  as new fields of `Greeks`, checked against 50-digit references. `color` is
  gamma lost per year, the same sign convention as `theta`
  ([#38](https://github.com/SrikarNarra16/vollum/pull/38)).
- `NaturalSVI`, Gatheral and Jacquier's natural SVI parameterization, with exact
  conversions to and from `RawSVI` by their Lemma 3.1. SSVI's smiles are now
  built through it ([#35](https://github.com/SrikarNarra16/vollum/pull/35)).
- `JumpWingsSVI`, the jump-wings parameterization: at-the-money variance, skew,
  the two wing slopes and the minimum variance, with conversions to and from
  `RawSVI` by Lemma 3.2 ([#36](https://github.com/SrikarNarra16/vollum/pull/36)).
- `check_parity()` and `ParityReport`, which list every call–put pair whose
  bid–ask parity band leaves out `D(F - K)`, with the signed gap and the rows
  the quotes came from ([#37](https://github.com/SrikarNarra16/vollum/pull/37)).
- Polars versions of every how-to example
  ([#39](https://github.com/SrikarNarra16/vollum/pull/39)), and a quickstart
  that uses Polars only, with a test that it never imports pandas
  ([#33](https://github.com/SrikarNarra16/vollum/pull/33)).
- A property test that every arbitrage-free density integrates to one and has
  the forward as its mean ([#34](https://github.com/SrikarNarra16/vollum/pull/34)).

### Changed

- `Greeks` has four more fields, so code that builds a `Greeks` from seven
  positional arrays must pass all eleven. Reading Greeks from
  `black76_greeks()` and `black_scholes_greeks()` is unchanged.

## 0.1.0

The first release: from a raw option chain to an arbitrage-free surface, with
the checks to prove it and documentation for every step. It needs Python 3.12
or later, NumPy 2.1, SciPy 1.14 and Narwhals 2.0, a small library with no
dependencies of its own that lets Vollum read data frames without requiring
pandas or Polars.

### Added

- Black–Scholes–Merton and Black-76 prices for calls and puts, vectorized over
  any broadcastable inputs.
- First- and second-order Greeks for both models: delta, gamma, vega, theta,
  rho, vanna and volga, returned together as a `Greeks` record.
- Implied volatility for both models with Jäckel's "Let's Be Rational": two
  Householder steps from a rational initial guess, then a residual check, with
  bisection for any point the check does not certify.
- `on_error="raise"` on the implied-vol functions, which names how many prices
  have no volatility and why.
- `OptionChain`, read from pandas, Polars or PyArrow through Narwhals, or built
  from arrays with `OptionChain.from_arrays`, and written back with `to_frame`.
- `OptionChain.clean()`, which drops invalid, expired, crossed, unbid, stale and
  duplicate quotes and returns a `CleaningReport` naming every dropped row and
  the reason.
- `forwards()`, which finds the forward and discount factor for each expiry
  from put–call parity by Huber regression, each pair scaled by its bid–ask
  band, and returns a `ForwardCurve`. Pass `rate=` to fix the discount factor.
- `implied_vol()` for a whole chain, using out-of-the-money quotes by default,
  with bid, mid and ask vols in an `ImpliedVols` record.
- `RawSVI`, with total variance, its derivatives and Durrleman's g, and
  `RawSVI.fit`, a quasi-explicit least-squares fit with wing slopes held below 2.
- `fit_svi()`, which fits one expiry of a chain and reports the fit error in
  vol points as an `SVISmile`.
- `RawSVI.check_arbitrage()` and `durrleman_g()`, which find every strike range
  with butterfly arbitrage, as a `ButterflyReport`.
- The Vollum chart style for Matplotlib, `vollum.plot.style()`, in light and
  night editions, with the `vollum_surface` and `vollum_violation` color ramps.
- `fit_ssvi()`, which fits Gatheral and Jacquier's SSVI surface to every expiry
  of a chain at once, with power-law (`PowerLawPhi`, the default) or Heston-like
  (`HestonLikePhi`) curvature, and keeps the parameters inside the paper's
  no-arbitrage conditions. It returns an `SSVISurface` that gives total
  variance, vols, forwards and discount factors at any strike and date.
- `SSVI`, the surface's parameters, with total variance, its derivatives and
  each expiry's smile as a `RawSVI`.
- `check_calendar()`, which finds every strike range where total variance falls
  between consecutive expiries of SVI fits, as a `CalendarReport` of
  `CalendarPair`s.
- `SSVISurface.check_arbitrage()`, a `SurfaceReport` covering butterfly and
  calendar arbitrage at the fitted expiries and the parameter conditions that
  cover the dates between them.
- `SVISmile.density()` and `SSVISurface.density()`, the risk-neutral density and
  distribution by Breeden and Litzenberger's formula, as a `Density` with
  `quantile()`.
- `vollum.data.sample_chain()`, a synthetic chain of 691 quotes across six
  expiries with the faults real data has, under Vollum's own licence, and the
  script that makes it.
- Charts in the house style: `vollum.plot.smile()`, `vollum.plot.total_variance()`
  and `vollum.plot.density()`, each with a title that states what it shows.
- Documentation at <https://srikarnarra16.github.io/vollum/>: a quickstart, a
  tutorial notebook, how-to guides, the theory behind each method with its
  references, a long write-up on building a surface from scratch, and the API
  reference, all built with every example run.
- Benchmarks of implied volatility, prices and the SVI and SSVI fits, with
  vollib and QuantLib for comparison, in `benchmarks/`.
