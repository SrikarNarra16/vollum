---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# SSVI and calendar arbitrage

```{code-cell} ipython3
:tags: [remove-cell]
from vollum_docs_charts import show
```

A surface is more than a stack of smiles. Its expiries have to agree with each other,
and the strikes and dates between them have to be filled in without creating a price
that contradicts one already quoted. Gatheral and Jacquier's (2014) *surface SVI* is
built so that they do.

## Calendar arbitrage

Hold log-moneyness fixed and lengthen the expiry. For an underlying that pays
proportional dividends, a calendar spread struck at the same moneyness, long the later
option and short the earlier one, can never be worth less than nothing, and that
translates into a condition on total variance alone (Gatheral and Jacquier, 2014, lemma
2.1):

$$
\partial_t w(k, t) \ge 0 \quad \text{for every } k.
$$

Total variance must never fall as the expiry lengthens. Drawn as curves of
{math}`w` against {math}`k`, one per expiry, the curves must never cross. Smiles fitted
one expiry at a time have no reason to obey this, and the sample chain's do not:
[Choose SVI or SSVI](../how-to/choose-svi-or-ssvi.md) shows two pairs crossing in the
right wing.

## The SSVI surface

SSVI writes total variance as a function of the at-the-money total variance
{math}`\theta_t = \sigma_{\text{ATM}}(t)^2\,t`:

$$
w(k, \theta_t) = \frac{\theta_t}{2}\left(1 + \rho\,\varphi(\theta_t)\,k
    + \sqrt{\left(\varphi(\theta_t)\,k + \rho\right)^2 + 1 - \rho^2}\right).
$$

Every expiry shares one skew {math}`\rho` and one *curvature function*
{math}`\varphi`, and each expiry's smile is a raw SVI smile. The at-the-money term
structure {math}`\theta_t` is read from the quotes, one number per expiry; the shape of
the whole surface takes two or three more. Vollum offers the two curvature functions of
the paper:

| Curvature | {math}`\varphi(\theta)` | Free of static arbitrage when |
| --- | --- | --- |
| Power law, {class}`~vollum.PowerLawPhi` | {math}`\eta\,\theta^{-\gamma}(1+\theta)^{\gamma-1}` | {math}`\eta(1+\lvert\rho\rvert) \le 2` and {math}`0 \le \gamma \le 1/2` |
| Heston-like, {class}`~vollum.HestonLikePhi` | {math}`\frac{1}{\lambda\theta}\left(1 - \frac{1 - e^{-\lambda\theta}}{\lambda\theta}\right)` | {math}`\lambda \ge (1+\lvert\rho\rvert)/4` |

In both cases {math}`\theta_t` must not fall as {math}`t` grows.

## Why it holds

The paper gives two results. Its theorem 4.1 says an SSVI surface is free of calendar
arbitrage exactly when {math}`\theta_t` never falls and {math}`\theta\varphi(\theta)`
rises with {math}`\theta`, but not too fast for the skew. Its theorem 4.2 says each
smile is free of butterfly arbitrage when

$$
\theta\varphi(\theta)\,(1 + |\rho|) < 4
\quad\text{and}\quad
\theta\varphi(\theta)^2\,(1 + |\rho|) \le 4
$$

for every {math}`\theta`. The conditions in the table are what these become for each
curvature function. The intuition: at the money the smile's slope in total variance
is {math}`\rho\,\theta\varphi(\theta)`, and both theorems limit how steep a smile can
be for the variance it has. Too steep a skew with too little variance forces a negative density, and a
skew that steepens faster than variance grows forces two expiries to cross.

The full argument, why the condition on {math}`\theta\varphi(\theta)` is exactly what
keeps the smiles from crossing, is worth reading in the paper itself, section 4.

## Fitting it

{func}`~vollum.fit_ssvi` fits {math}`\rho`, the curvature parameters and one
{math}`\theta` per expiry to every quote at once, by bounded least squares in implied
volatility. The parameters are written so that every point the optimizer can reach is a
surface free of static arbitrage: {math}`\theta` is the first expiry's value plus
increments that cannot be negative, and the curvature is scaled to its bound. The
optimizer cannot leave the safe region, so there is nothing to repair afterwards.

```{code-cell} ipython3
import vollum as vl
from vollum.data import sample_chain

chain = sample_chain().clean()
vols = vl.implied_vol(chain, vl.forwards(chain))
surface = vl.fit_ssvi(vols)
print(surface)
```

```{code-cell} ipython3
print(surface.check_arbitrage())
```

The curves of total variance, one per expiry, never cross:

```{code-cell} ipython3
:tags: [remove-input]
import vollum.plot

show(lambda dark: vollum.plot.total_variance(surface, dark=dark))
```

## Between and beyond the expiries

Between fitted expiries, Vollum interpolates {math}`\theta_t` linearly in time, which
keeps it from falling, and the forward and discount factor linearly in their
logarithms, so rates are flat between expiries. Before the first expiry and after the
last, {math}`\theta_t` keeps the nearest fitted at-the-money volatility, so it grows in
proportion to {math}`t`, the extrapolation Gatheral and Jacquier suggest. Any date you
ask for gets a smile that is consistent with every quoted one.

## What it gives up

One skew for every expiry is a strong assumption. Index skews usually flatten as the
expiry lengthens, and SSVI captures that through {math}`\varphi`, but a skew that
changes sign, or a short expiry with an event in it, will fit less closely than five
free parameters per expiry would allow. Then fit each expiry with SVI and check the
calendar between them, or use SSVI for the surface and SVI where one expiry's fit
matters most.

## In Vollum

- {func}`~vollum.fit_ssvi` fits a surface and returns an {class}`~vollum.SSVISurface`,
  which gives vols, total variance, densities and smiles at any strike and date.
- {class}`~vollum.SSVI` is the parameterization on its own, with
  {class}`~vollum.PowerLawPhi` and {class}`~vollum.HestonLikePhi`.
- {func}`~vollum.check_calendar` checks any list of smiles, from Vollum or not.

## Sources

- Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces.
  *Quantitative Finance*, 14(1), 59–71. <https://doi.org/10.1080/14697688.2013.819986>
- Gatheral, J. (2006). *The Volatility Surface: A Practitioner's Guide*. Wiley.
