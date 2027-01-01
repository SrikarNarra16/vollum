---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# SVI and butterfly arbitrage

```{code-cell} ipython3
:tags: [remove-cell]
from vollum_docs_charts import show
```

An expiry's implied volatilities, one per quoted strike, are a scatter of points. To
price or hedge at any other strike, or to read a density, they have to become a curve.
The curve must fit the quotes, behave sensibly beyond them, and never imply a price for
a butterfly spread below zero.

## Total variance

Smiles are easier to describe in total implied variance, {math}`w(k) = \sigma(k)^2 T`,
as a function of log-moneyness {math}`k = \ln(K/F)`. In those coordinates Black's
formula depends on the strike only through {math}`k` and on volatility and time only
through {math}`w`, and both conditions for a surface free of static arbitrage, below,
are conditions on {math}`w`.

## The raw SVI smile

Gatheral (2004) proposed the *stochastic volatility inspired* parameterization

$$
w(k) = a + b\left(\rho\,(k - m) + \sqrt{(k - m)^2 + \sigma^2}\right).
$$

It is a hyperbola. Far from the money it is a straight line in each wing, with slopes
{math}`b(1 - \rho)` on the left and {math}`b(1 + \rho)` on the right; near the money it
is rounded, with its vertex near {math}`k = m`. Each parameter has one job:

| Parameter | What it does |
| --- | --- |
| {math}`a` | moves the whole smile up or down |
| {math}`b` | sets the angle between the wings |
| {math}`\rho` | tilts the smile: below zero, the left wing is steeper, the usual skew of equity indexes |
| {math}`m` | moves the smile left or right |
| {math}`\sigma` | rounds the vertex: the larger it is, the wider the smile's bottom |

Five numbers describe an expiry, and the form is not arbitrary. Gatheral and Jacquier
(2011) showed that it is exactly the limit of the Heston model's smile at long
maturities, and linear wings are what Lee's (2004)
moment formula says total variance must have: it can grow at most linearly in
{math}`|k|`, with slope at most 2, and the slope in each wing is fixed by how many
moments of the underlying are finite.

## Fitting it

Vollum fits raw SVI by the quasi-explicit method of Zeliade Systems (2009). For fixed
{math}`m` and {math}`\sigma`, the smile is linear in the remaining three parameters, so
the best {math}`a`, {math}`b` and {math}`\rho` come from a small constrained least
squares problem, solved exactly, with the wing slopes kept between 0 and 2. Only
{math}`m` and {math}`\sigma` are searched, first on a grid, then by Nelder–Mead from the
three best grid points, and a bounded least-squares step polishes all five. The search
needs no starting guess and cannot reach a smile with negative variance or a wing
steeper than Lee's bound.

Errors are measured in implied volatility, the unit traders quote in: each residual in
total variance is weighted by {math}`1/w`, which to first order turns it into a
volatility error.

```{code-cell} ipython3
import vollum as vl
from vollum.data import sample_chain

chain = sample_chain().clean()
vols = vl.implied_vol(chain, vl.forwards(chain))
smile = vl.fit_svi(vols, "2027-03-19")
smile
```

```{code-cell} ipython3
:tags: [remove-input]
import vollum.plot

show(lambda dark: vollum.plot.smile(smile, vols, dark=dark))
```

## The jump-wings parameterization

Traders rarely quote raw SVI constants directly; they monitor at-the-money volatility,
skew and wing slopes. Gatheral and Jacquier (2014, equation 3.5) express the same smile
at expiry {math}`t` in five directly observable quantities derived from {math}`w(k)`:

| Parameter | What it measures |
| --- | --- |
| {math}`v` | annualized ATM variance {math}`w(0) / t` |
| {math}`\psi` | ATM skew {math}`w'(0) / (2\sqrt{w(0)})` |
| {math}`p` | dimensionless left wing slope {math}`b(1 - \rho) / \sqrt{w(0)}` |
| {math}`c` | dimensionless right wing slope {math}`b(1 + \rho) / \sqrt{w(0)}` |
| {math}`v_{\min}` | minimum annualized variance on the smile {math}`\min_k w(k) / t` |

{class}`~vollum.JumpWingsSVI` converts between these observables and {class}`~vollum.RawSVI`
via Lemma 3.2 (provided {math}`\psi \neq 0` so the curvature is uniquely determined):

```{code-cell} ipython3
jw = vl.JumpWingsSVI.from_raw(smile.params, smile.time)
jw
```

## The natural parameterization

Gatheral and Jacquier (2014, lemma 3.1) rewrite the same hyperbola in five parameters
whose link to [SSVI](ssvi.md) is immediate:

$$
w(k) = \Delta + \frac{\omega}{2}\left(1 + \zeta\,\rho\,(k - \mu)
     + \sqrt{\left(\zeta\,(k - \mu) + \rho\right)^2 + 1 - \rho^2}\right).
$$

| Parameter | What it does |
| --- | --- |
| {math}`\Delta` | minimum total variance baseline (shifts the smile up or down; {math}`\Delta \ge 0`) |
| {math}`\mu` | horizontal translation of the smile |
| {math}`\rho` | wing correlation / skew tilt ({math}`|\rho| < 1`), shared directly with SSVI |
| {math}`\omega` | overall at-the-money variance scale ({math}`\omega > 0`) |
| {math}`\zeta` | curvature / slope scaling ({math}`\zeta > 0`) |

When {math}`\Delta = \mu = 0`, {math}`\omega = \theta` and {math}`\zeta = \varphi(\theta)`,
the formula reduces straight to SSVI. {class}`~vollum.NaturalSVI` converts back and
forth to {class}`~vollum.RawSVI`:

```{code-cell} ipython3
nat = vl.NaturalSVI.from_raw(smile.params)
nat
```

## Butterfly arbitrage

A butterfly spread, long a call at {math}`K - h` and at {math}`K + h` and short two at
{math}`K`, can never pay less than nothing, so it can never cost less than nothing.
Letting {math}`h \to 0`, call prices must be convex in the strike, and Breeden and
Litzenberger (1978) showed that their second derivative is the discounted density of
the underlying at expiry. A smile is free of butterfly arbitrage exactly when the
density it implies is nowhere negative.

Written in total variance, the density per unit of log-moneyness is

$$
p(k) = \frac{g(k)}{\sqrt{2\pi w(k)}}\,\exp\!\left(-\frac{d_-(k)^2}{2}\right),
\qquad
d_\pm(k) = -\frac{k}{\sqrt{w(k)}} \pm \frac{\sqrt{w(k)}}{2},
$$

where

$$
g(k) = \left(1 - \frac{k\,w'(k)}{2\,w(k)}\right)^2
     - \frac{w'(k)^2}{4}\left(\frac{1}{w(k)} + \frac{1}{4}\right)
     + \frac{w''(k)}{2}
$$

is Durrleman's function (Durrleman, 2010). Everything in front of {math}`g` is
positive, so the density has the sign of {math}`g`. Gatheral and Jacquier (2014, lemma
2.2) make this precise: a smile is free of butterfly arbitrage if and only if
{math}`w > 0` and {math}`g \ge 0` everywhere, and {math}`d_+(k) \to -\infty` as
{math}`k \to \infty`. For a smile with linear wings, the last condition holds when both
wing slopes are below 2.

None of this is guaranteed by a good fit. SVI can match every quote and still dip below
zero density between them or beyond them, so Vollum checks the fitted smile rather than
trusting it:

```{code-cell} ipython3
print(smile.check_arbitrage())
```

{meth}`~vollum.SVISmile.check_arbitrage` evaluates {math}`g` exactly from the smile's
derivatives on a fine grid, refines every sign change, and reports each interval where
{math}`g` is negative. [Read an arbitrage report](../how-to/read-an-arbitrage-report.md)
works through a smile that fails.

## One expiry at a time

Butterfly arbitrage is a property of one smile. Fitting each expiry on its own says
nothing about how the smiles relate, and two smiles that each pass can still cross, so
that a longer option is worth less than a shorter one. That is calendar arbitrage, and
[SSVI](ssvi.md) is built to rule it out.

## Between expiries

When per-expiry SVI fits pass both butterfly checks and {func}`~vollum.check_calendar`,
{class}`~vollum.SVISurface` interpolates between consecutive slices without introducing
arbitrage using Lemma 5.1 of Gatheral and Jacquier (2014, section 5.3). Rather than
blending total variance directly — which can break convexity in strike — it blends the
two slices' normalized Black call prices at the same log-moneyness using the weight

$$
\alpha_t = \frac{\sqrt{\theta_2} - \sqrt{\theta_t}}{\sqrt{\theta_2} - \sqrt{\theta_1}},
\qquad
\theta_t = \theta_1 + \frac{t - t_1}{t_2 - t_1}(\theta_2 - \theta_1),
$$

and inverts the mixed call price back to total variance via
{func}`~vollum.normalized_implied_vol`. By contrast, {class}`~vollum.SSVISurface`
evaluates one parametric smile at {math}`\theta_t` linearly interpolated in time; call-price
mixing lets independent per-expiry SVI smiles agree with the market at every node while
keeping intermediate dates arbitrage-free.

The mixing needs slices that are already free of arbitrage, and smiles fitted one expiry
at a time often are not: far in the wings, where there are few quotes, a later smile can
dip below an earlier one. Two of the five neighboring pairs in the sample chain do, above
about $k = 0.53$ and $k = 1.14$. {meth}`~vollum.SVISurface.from_smiles` then raises and
names the pairs, rather than interpolating across them. {func}`~vollum.fit_ssvi` fits all
expiries together and cannot produce such a crossing, so it is the better start when the
wings matter.

## In Vollum

- {func}`~vollum.fit_svi` fits one expiry and returns an {class}`~vollum.SVISmile`.
- {class}`~vollum.SVISurface` interpolates arbitrage-free between fitted {class}`~vollum.SVISmile`
  slices using Gatheral and Jacquier's (2014) Lemma 5.1.
- {class}`~vollum.RawSVI` is the parameterization on its own: total variance,
  derivatives, {math}`g`, and the butterfly check.
- {class}`~vollum.JumpWingsSVI` converts between raw SVI and annualized ATM variance
  {math}`v`, ATM skew {math}`\psi`, scaled wing slopes {math}`(p, c)` and minimum
  variance {math}`v_{\min}` (Gatheral and Jacquier, 2014, equation 3.5 and Lemma 3.2).
- {class}`~vollum.NaturalSVI` converts losslessly to and from {class}`~vollum.RawSVI`
  via Lemma 3.1 of Gatheral and Jacquier (2014). SSVI is the special case where
  {math}`\Delta = \mu = 0`, {math}`\omega = \theta` and {math}`\zeta = \varphi(\theta)`.
- {func}`~vollum.durrleman_g` computes {math}`g` for any smile, given {math}`w`,
  {math}`w'` and {math}`w''`.

## Sources

- Breeden, D. T. and Litzenberger, R. H. (1978). Prices of state-contingent claims
  implicit in option prices. *The Journal of Business*, 51(4), 621–651.
  <https://doi.org/10.1086/296025>
- Durrleman, V. (2010). From implied to spot volatilities. *Finance and Stochastics*,
  14(2), 157–177. <https://doi.org/10.1007/s00780-009-0112-1>
- Gatheral, J. (2004). A parsimonious arbitrage-free implied volatility parameterization
  with application to the valuation of volatility derivatives. Presentation at Global
  Derivatives & Risk Management, Madrid.
- Gatheral, J. and Jacquier, A. (2011). Convergence of Heston to SVI. *Quantitative
  Finance*, 11(8), 1129–1132. <https://arxiv.org/abs/1002.3633>
- Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces.
  *Quantitative Finance*, 14(1), 59–71. <https://doi.org/10.1080/14697688.2013.819986>
- Lee, R. W. (2004). The moment formula for implied volatility at extreme strikes.
  *Mathematical Finance*, 14(3), 469–480.
  <https://doi.org/10.1111/j.0960-1627.2004.00200.x>
- Zeliade Systems (2009). Quasi-explicit calibration of Gatheral's SVI model. Zeliade
  white paper ZWP-0005.
