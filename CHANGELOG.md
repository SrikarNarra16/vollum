# Changelog

Every change a user could notice is listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and Vollum uses
[semantic versioning](https://semver.org/spec/v2.0.0.html) from 1.0 onward.

## Unreleased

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

### Changed

- Vollum now depends on Narwhals 2.0 or later, a small library with no
  dependencies of its own, so it can read data frames without requiring pandas
  or Polars.
