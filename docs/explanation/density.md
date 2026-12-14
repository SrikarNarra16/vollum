---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# The risk-neutral density

```{code-cell} ipython3
:tags: [remove-cell]
from vollum_docs_charts import show
```

A surface of option prices is also a statement about where the underlying will be at
each expiry. Reading that distribution off the smile is the most direct use of a
surface free of arbitrage, and the clearest test of one.

## Breeden and Litzenberger

A butterfly spread of calls at {math}`K - h`, {math}`K` and {math}`K + h`, scaled by
{math}`1/h^2`, pays almost exactly when the underlying ends near {math}`K`. As
{math}`h \to 0` it becomes a bet on the underlying ending at {math}`K`, and its price
becomes the second derivative of the call price in the strike. Breeden and Litzenberger
(1978) drew the conclusion:

$$
\frac{\partial^2 C}{\partial K^2} = D\,q(K),
$$

where {math}`q` is the density of the underlying at expiry under the risk-neutral
measure, the one in which every price is its discounted expected payoff. It is not a
forecast. It weights outcomes by how much the market charges to insure against them,
which is why its left tail is heavier than any historical one.

## Differentiate the smile, not the prices

Differentiating quoted prices twice amplifies every rounding error and every tick in the
quotes into a jagged, often negative density. Vollum differentiates the fitted smile
instead, exactly. With total variance {math}`w(k)` at log-moneyness {math}`k`, the
density per unit of strike is

$$
q(K) = \frac{g(k)}{K\sqrt{2\pi w(k)}}\,\exp\!\left(-\frac{d_-(k)^2}{2}\right),
\qquad
d_-(k) = -\frac{k}{\sqrt{w(k)}} - \frac{\sqrt{w(k)}}{2},
$$

where {math}`g` is Durrleman's function from [the SVI page](svi.md). It is exact for any
smile with two derivatives, it is negative exactly where the smile has butterfly
arbitrage, and for a flat smile, {math}`g = 1`, it is the lognormal density of Black's
model.

The distribution function comes from the first derivative of the call price, the price
of a digital option:

$$
\mathbb{P}(S_T \le K) = 1 + \frac{1}{D}\frac{\partial C}{\partial K}
= \Phi(-d_-) + \varphi(d_-)\,\frac{w'(k)}{2\sqrt{w(k)}}.
$$

The second term is the smile's correction to Black's model. With the usual downward
skew, {math}`w'(k) < 0`, so a fall below a low strike is more likely than a flat smile
says.

## Two checks it must pass

A density must integrate to one, and under the risk-neutral measure its mean must be
the forward. Integrated over a wide grid of strikes, the sample surface's density at the
June expiry does both:

```{code-cell} ipython3
import numpy as np
import vollum as vl
from vollum.data import sample_chain

chain = sample_chain().clean()
vols = vl.implied_vol(chain, vl.forwards(chain))
surface = vl.fit_ssvi(vols)

wide = surface.density("2027-06-18", strikes=np.linspace(1.0, 25_000.0, 250_001))
total = np.trapezoid(wide.pdf, wide.strike)
mean = np.trapezoid(wide.strike * wide.pdf, wide.strike)
print(f"integral {total:.6f}, mean {mean:,.2f}, forward {wide.forward:,.2f}")
```

## Reading it

By default the density is computed on 401 strikes that leave out one part in ten
thousand of probability in each tail. Quantiles answer the questions people actually
ask:

```{code-cell} ipython3
june = surface.density("2027-06-18")
low, median, high = june.quantile([0.05, 0.5, 0.95])
print(f"90% of the probability lies between {low:,.0f} and {high:,.0f}; median {median:,.0f}")
```

The median is above the forward and the left tail is much longer than the right: the
market expects a modest rise as the likeliest outcome, paid for by a long tail of large
falls. The mean stays at the forward, where it must.

```{code-cell} ipython3
:tags: [remove-input]
import vollum.plot

show(lambda dark: vollum.plot.density(june, dark=dark))
```

## In Vollum

- {meth}`~vollum.SSVISurface.density` and {meth}`~vollum.SVISmile.density` return a
  {class}`~vollum.Density`, with the density, the distribution function and quantiles.
- {func}`~vollum.plot.density` draws it, with any negative stretch in red.

## Sources

- Breeden, D. T. and Litzenberger, R. H. (1978). Prices of state-contingent claims
  implicit in option prices. *The Journal of Business*, 51(4), 621–651.
  <https://doi.org/10.1086/296025>
- Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces.
  *Quantitative Finance*, 14(1), 59–71. <https://doi.org/10.1080/14697688.2013.819986>
