---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Choose SVI or SSVI

```{code-cell} ipython3
:tags: [remove-cell]
from vollum_docs_charts import show
```

Vollum fits two models. Raw SVI fits one expiry at a time, with five parameters per
smile. SSVI fits every expiry at once, with a skew and a curvature shared by all of them
and one at-the-money level per expiry. The short answer:

- **Use SSVI** when you need a surface: prices or vols between expiries, a density at any
  date, or anything that will be hedged or priced off more than one expiry. It is free of
  static arbitrage by construction.
- **Use SVI** when you care about one expiry and need it to fit as closely as possible,
  or when the smiles change shape from one expiry to the next in a way one shared skew
  cannot follow. Then check each smile and the calendar between them.

## Fit both to the same quotes

```{code-cell} ipython3
import vollum as vl
from vollum.data import sample_chain

chain = sample_chain().clean()
curve = vl.forwards(chain)
vols = vl.implied_vol(chain, curve)

smiles = [vl.fit_svi(vols, expiry) for expiry in vols.expiries]
surface = vl.fit_ssvi(vols)
```

## Compare the fits

SVI has five parameters for each expiry, thirty here, against SSVI's nine, so it can
follow each expiry more closely. On the sample chain the difference is small, because the
sample was priced from an SSVI surface; on market data it is usually larger. Errors are
root mean square, in implied volatility points:

```{code-cell} ipython3
import numpy as np
import pandas as pd


def ssvi_rmse(expiry):
    quotes = vols.select(expiry)
    has_vol = np.isfinite(quotes.vol)
    error = surface.vol(quotes.strike[has_vol], expiry) - quotes.vol[has_vol]
    return float(np.sqrt(np.mean(error**2)))


pd.DataFrame(
    {
        "expiry": [str(s.expiry)[:10] for s in smiles],
        "quotes": [s.n_quotes for s in smiles],
        "SVI": [round(100 * s.rmse, 3) for s in smiles],
        "SSVI": [round(100 * ssvi_rmse(s.expiry), 3) for s in smiles],
    }
).set_index("expiry")
```

The same comparison in Polars:

```{code-cell} ipython3
import polars as pl

pl.DataFrame(
    {
        "expiry": [str(s.expiry)[:10] for s in smiles],
        "quotes": [s.n_quotes for s in smiles],
        "SVI": [round(100 * s.rmse, 3) for s in smiles],
        "SSVI": [round(100 * ssvi_rmse(s.expiry), 3) for s in smiles],
    }
)
```

```{code-cell} ipython3
:tags: [remove-cell]
cmp_pd = pd.DataFrame(
    {
        "expiry": [str(s.expiry)[:10] for s in smiles],
        "quotes": [s.n_quotes for s in smiles],
        "SVI": [round(100 * s.rmse, 3) for s in smiles],
        "SSVI": [round(100 * ssvi_rmse(s.expiry), 3) for s in smiles],
    }
)
cmp_pl = pl.DataFrame(
    {
        "expiry": [str(s.expiry)[:10] for s in smiles],
        "quotes": [s.n_quotes for s in smiles],
        "SVI": [round(100 * s.rmse, 3) for s in smiles],
        "SSVI": [round(100 * ssvi_rmse(s.expiry), 3) for s in smiles],
    }
)
for col in ("expiry", "quotes", "SVI", "SSVI"):
    assert cmp_pl[col].to_list() == cmp_pd[col].tolist()
```

## Check the arbitrage

Each SVI smile passes its own butterfly check, but the smiles were fitted without
regard to each other, and two pairs cross in the right wing:

```{code-cell} ipython3
print(vl.check_calendar(smiles))
```

The SSVI surface passes every check, because its parameters cannot leave the region
where Gatheral and Jacquier prove it free of static arbitrage:

```{code-cell} ipython3
print(surface.check_arbitrage())
```

## See where the SVI smiles cross

Total variance should never fall as the expiry lengthens. In the per-expiry SVI fits it
does, beyond the last quoted strike, where each smile is extrapolating:

```{code-cell} ipython3
:tags: [remove-output]
import vollum.plot

vollum.plot.total_variance(smiles)
```

```{code-cell} ipython3
:tags: [remove-input]
show(lambda dark: vollum.plot.total_variance(smiles, dark=dark))
```

A crossing beyond the quotes still matters. A density, a variance swap or a far
out-of-the-money option priced from those smiles reads the wing, and there the two
expiries disagree about which is worth more.

## Choosing weights

Both {func}`~vollum.fit_svi` and {func}`~vollum.fit_ssvi` accept a ``weights`` preset or
a custom array via {func}`~vollum.quote_weights`:

- ``"equal"`` (the default): every quote carries weight 1, minimizing unweighted squared
  error in implied volatility.
- ``"vega"``: weights by :math:`\text{vega}^2`, turning the objective into least squares
  in option price to first order (Christoffersen and Jacobs, 2004). Near-the-money options
  carry most of the price sensitivity, while deep wings receive little weight.
- ``"spread"``: weights by :math:`1 / (\text{ask\_vol} - \text{bid\_vol})^2`, putting
  tightly quoted markets in control while down-weighting wide, illiquid wings.

```{code-cell} ipython3
surface_vega = vl.fit_ssvi(vols, weights="vega")
surface_spread = vl.fit_ssvi(vols, weights="spread")
round(100 * surface_vega.rmse, 3), round(100 * surface_spread.rmse, 3)
```

## When the skew changes with the expiry

SSVI's one skew is a compromise when the front expiries want a steeper skew than the
back ones, as on most index surfaces. {func}`~vollum.fit_essvi` fits extended SSVI, which
gives each expiry its own skew and keeps SSVI's guarantee of no static arbitrage, at the
cost of three numbers per expiry and a fit that runs one expiry at a time. Reach for it
when SSVI misses in a pattern that changes with the expiry, rather than for one expiry
alone; [Extended SSVI](../explanation/essvi.md) gives the conditions.

```{code-cell} ipython3
extended = vl.fit_essvi(vols)
round(100 * extended.rmse, 3), round(100 * surface.rmse, 3)
```

## When to use which

| You need | Use |
| --- | --- |
| A surface to price or hedge across expiries | SSVI |
| A density or vol at a date between expiries | SSVI |
| A surface whose skew flattens or steepens with the expiry | Extended SSVI |
| The closest possible fit to one expiry | SVI, then {meth}`~vollum.SVISmile.check_arbitrage` |
| Smiles whose skew changes sign or shape across expiries | SVI for each, then {func}`~vollum.check_calendar` |
| A starting point for a model of your own | Either; the [theory pages](../explanation/index.md) give the conditions |
