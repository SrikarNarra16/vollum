---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
myst:
  html_meta:
    description: "How to turn a raw option chain into an implied volatility surface free of static arbitrage, step by step, and why each step is done the way it is."
---

# Building an arbitrage-free volatility surface from scratch

```{code-cell} ipython3
:tags: [remove-cell]
from vollum_docs_charts import show
```

A volatility surface is the market's price list for risk, written in one number per
strike and expiry. Traders read it to quote options, risk systems read it to value
books, and researchers read it to learn what the market fears. All of them assume it is
internally consistent: that no combination of the options it prices could be bought for
less than nothing and still never lose.

Many are never checked. Each expiry's smile is fitted on its own, the smiles are
stacked, and nothing tests whether the stack holds together. This essay builds one that
does, from the quotes up, and explains at each step what can go wrong and what Vollum
does about it. The code is short, because the library does the work; the reasons are the
point.

## The problem in one picture

Here are an index's quotes for six expiries, turned into implied volatilities and fitted
one expiry at a time with raw SVI, a smile in wide use on trading desks. Every fit is close,
and every smile, on its own, is sound. Drawn as total variance, the quantity that must
rise with the expiry at every strike, two pairs of smiles cross:

```{code-cell} ipython3
:tags: [remove-input]
import vollum as vl
import vollum.plot
from vollum.data import sample_chain

chain = sample_chain().clean()
curve = vl.forwards(chain)
vols = vl.implied_vol(chain, curve)
smiles = [vl.fit_svi(vols, expiry) for expiry in vols.expiries]
show(lambda dark: vollum.plot.total_variance(smiles, dark=dark))
```

Where they cross, an option with a longer expiry is priced below one with a shorter
expiry at the same moneyness. Sell the short one, buy the long one, and you are paid to
take a position that cannot lose. No market leaves that open for long, so a surface that
contains it is not describing the market. It is describing the fitting procedure.

The crossings are beyond the last quoted strike, where each smile extrapolates. That is
why the fits gave no warning, and why it matters anyway: densities, variance swaps,
far out-of-the-money options and any Monte Carlo that samples the tails all read the
wings.

## Step 1: decide what to trust

A chain arrives with problems that have nothing to do with volatility. Some quotes are
crossed, with the bid above the ask. Some strikes have no bid at all, so their mid is
half the ask, a number nobody would trade at. Some quotes are minutes or hours old and
describe a market that has since moved. Some appear twice.

Each of these pulls a fit toward a price that does not exist. The temptation is to
filter silently and move on, but a filter you cannot see is a filter you cannot audit.
Vollum removes them and says which went and why:

```{code-cell} ipython3
import datetime as dt

clean = sample_chain().clean(max_age=dt.timedelta(minutes=15))
print(clean.report)
```

Two choices here are deliberate. Zero bids are dropped rather than kept at half the ask,
because an option nobody will buy has an upper bound, not a price. And staleness is
measured against the newest quote in the chain rather than the clock, so a snapshot taken
after the close is not thrown away whole.

## Step 2: find the forward the options agree on

Implied volatility is measured relative to a forward, and the forward is where most
surfaces first go wrong. Take it from a futures price and it may be stale; compute it
from spot, a rate and a dividend forecast and every error in the forecast bends the
smile. Calls and puts at the same strike then imply different volatilities, and the
smile's minimum drifts away from the money.

The options themselves pin the forward down. Put–call parity, {math}`C - P = D(F - K)`,
says that call-minus-put is a straight line in the strike; its slope is the discount
factor and its intercept gives the forward. Fitting that line through every strike, with
each pair's residual measured against its own bid–ask band and large residuals given
bounded influence, gives a forward that one bad quote cannot move:

```{code-cell} ipython3
curve = vl.forwards(clean)
print(curve)
```

It is the forward the option market already agrees on, which is the only one that makes
calls and puts consistent with each other.

## Step 3: turn prices into volatilities, exactly

Black's formula maps volatility to price one to one, so every price strictly between
its bounds has exactly one implied volatility. Finding it well is harder than it looks.
Newton's method stalls far from the money, where vega vanishes, and the price formula
itself loses its significant digits there, leaving nothing to invert.

Jäckel's "Let's Be Rational" (2015) solves both: a normalized price evaluated without
cancellation, a rational initial guess that is nearly right, and two Householder steps on
an objective transformed to be nearly linear. Vollum runs it on whole arrays and finishes
any entry that has not settled by bisection, so an answer is never silently wrong. For
each strike it uses the out-of-the-money option, whose price is all time value and so
holds the most digits of volatility:

```{code-cell} ipython3
vols = vl.implied_vol(clean, curve)
vols
```

Each quote gets three volatilities, at the bid, the mid and the ask. The spread between
the first and last is how much the market itself is unsure, and a fit that lands inside
it at every strike is as good as the data allows.

## Step 4: choose a shape that cannot misbehave

A smile is a curve through those points. Splines fit anything and extrapolate badly;
polynomials in strike go negative. What is wanted is a shape with few parameters, the
right behavior in the wings, and enough smoothness to differentiate twice.

Gatheral's SVI is that shape. In total variance {math}`w = \sigma^2 T` against
log-moneyness {math}`k = \ln(K/F)`, it is a hyperbola: rounded near the money and linear
in each wing, which is exactly how Lee's moment formula says a smile must grow. Its fit
is well posed, too: for fixed position and curvature, the other three parameters solve a
small linear problem exactly, so only two are searched.

But a good shape is not enough. SVI can fit every quote and still imply a negative
density somewhere, because nothing in the fit asks it not to. The density's sign is
the sign of Durrleman's function {math}`g(k)`, which depends only on {math}`w` and its
first two derivatives, so a smile can be checked exactly:

```{code-cell} ipython3
march = vl.fit_svi(vols, "2027-03-19")
print(march.check_arbitrage())
```

This one passes. Each of the six does. And as the picture at the top shows, that is not
the same as a surface.

## Step 5: fit the expiries together

The fix is to stop fitting expiries independently. Gatheral and Jacquier's SSVI writes
every smile in terms of its own at-the-money total variance {math}`\theta_t`, with one
skew {math}`\rho` and one curvature function {math}`\varphi(\theta)` for the whole
surface:

$$
w(k, \theta_t) = \frac{\theta_t}{2}\left(1 + \rho\,\varphi(\theta_t)\,k
    + \sqrt{\left(\varphi(\theta_t)\,k + \rho\right)^2 + 1 - \rho^2}\right).
$$

They prove that the surface is free of calendar arbitrage when {math}`\theta_t` never
falls and {math}`\theta\varphi(\theta)` grows, but not too fast, and free of butterfly
arbitrage when {math}`\theta\varphi(\theta)` and {math}`\theta\varphi(\theta)^2` stay
below bounds set by the skew. For the power-law curvature
{math}`\varphi(\theta) = \eta\,\theta^{-\gamma}(1+\theta)^{\gamma-1}`, both reduce to
{math}`\eta(1+|\rho|) \le 2` with {math}`0 \le \gamma \le 1/2`.

Conditions like these are usually imposed as penalties, which an optimizer is free to
trade against fit. Vollum instead writes the parameters so that the optimizer cannot
leave the safe region at all: {math}`\theta` is the first expiry's value plus increments
that cannot be negative, and {math}`\eta` is a fraction of its bound. Every point the
optimizer visits is a valid surface, so there is nothing to repair at the end.

```{code-cell} ipython3
surface = vl.fit_ssvi(vols)
print(surface)
```

Nine parameters for six expiries, against thirty for the separate smiles, and the fit is
nearly as close. The surface passes every check, and the parameters meet the paper's
conditions, so the dates between the expiries are covered too:

```{code-cell} ipython3
print(surface.check_arbitrage())
```

```{code-cell} ipython3
:tags: [remove-input]
show(lambda dark: vollum.plot.total_variance(surface, dark=dark))
```

## Step 6: check what you built

A surface that passed its own construction still deserves an independent check, because
the check is what a reader of your results will trust. Vollum's checks work on any
surface, not only its own: {func}`~vollum.durrleman_g` takes any smile's total variance
and two derivatives, and {func}`~vollum.check_calendar` any list of smiles. Each returns
a report that says where a failure is and how large, in log-moneyness and in strike,
because "it failed" is not something anyone can fix.

The strongest check is the density. A surface free of butterfly arbitrage implies, at
every expiry, a density that is nowhere negative, integrates to one and has the forward
as its mean. Those are three numbers anyone can verify:

```{code-cell} ipython3
import numpy as np

june = surface.density("2027-06-18", strikes=np.linspace(1.0, 25_000.0, 250_001))
total = np.trapezoid(june.pdf, june.strike)
mean = np.trapezoid(june.strike * june.pdf, june.strike)
print(f"min density {june.pdf.min():.1e}, integral {total:.6f}, mean {mean:,.2f}, forward {june.forward:,.2f}")
```

## What it costs

SSVI's discipline has a price. One skew for every expiry cannot follow a smile whose
skew changes sign, and an expiry with an event in it, an election or an earnings date,
will fit less closely than five free parameters would allow. When that matters more than
consistency, fit that expiry with SVI and check the calendar against its neighbors. The
choice should be made knowingly, and a surface that is used for pricing across expiries
should be one that cannot contradict itself.

## The whole thing

From a raw chain to a checked surface:

```python
import datetime as dt

import vollum as vl
from vollum.data import sample_chain

chain = sample_chain().clean(max_age=dt.timedelta(minutes=15))
curve = vl.forwards(chain)
vols = vl.implied_vol(chain, curve)
surface = vl.fit_ssvi(vols)
assert surface.check_arbitrage().ok
```

The [tutorial](../tutorial/raw-chain-to-surface.ipynb) runs the same steps and looks
harder at each output. The [theory pages](../explanation/index.md) give the mathematics
and every source.

## Sources

- Breeden, D. T. and Litzenberger, R. H. (1978). Prices of state-contingent claims
  implicit in option prices. *The Journal of Business*, 51(4), 621–651.
  <https://doi.org/10.1086/296025>
- Durrleman, V. (2010). From implied to spot volatilities. *Finance and Stochastics*,
  14(2), 157–177. <https://doi.org/10.1007/s00780-009-0112-1>
- Gatheral, J. (2004). A parsimonious arbitrage-free implied volatility parameterization
  with application to the valuation of volatility derivatives. Presentation at Global
  Derivatives & Risk Management, Madrid.
- Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces.
  *Quantitative Finance*, 14(1), 59–71. <https://doi.org/10.1080/14697688.2013.819986>
- Huber, P. J. (1964). Robust estimation of a location parameter. *Annals of
  Mathematical Statistics*, 35(1), 73–101. <https://doi.org/10.1214/aoms/1177703732>
- Jäckel, P. (2015). Let's be rational. *Wilmott*, 2015(75), 40–53.
  <https://doi.org/10.1002/wilm.10395>
- Lee, R. W. (2004). The moment formula for implied volatility at extreme strikes.
  *Mathematical Finance*, 14(3), 469–480.
  <https://doi.org/10.1111/j.0960-1627.2004.00200.x>
