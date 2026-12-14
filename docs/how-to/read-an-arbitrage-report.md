---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Read an arbitrage report

```{code-cell} ipython3
:tags: [remove-cell]
from vollum_docs_charts import show
```

Every check in Vollum returns a report rather than a bare `True` or `False`. A report
says whether the check passed, and when it did not, where it failed and by how much,
in the units you would use to fix it. This guide reads each kind on a smile that fails.

## A smile with butterfly arbitrage

Gatheral and Jacquier (2014, example 3.1) give a raw SVI smile, due to Axel Vogt, whose
parameters look harmless and whose smile has butterfly arbitrage all the same. It is a
good one to read:

```{code-cell} ipython3
import vollum as vl

vogt = vl.RawSVI(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
report = vogt.check_arbitrage()
print(report)
```

The report checks three conditions, and the smile is free of butterfly arbitrage only
when all three hold:

| Field | Holds when |
| --- | --- |
| {attr}`~vollum.ButterflyReport.variance_ok` | total variance is positive everywhere |
| {attr}`~vollum.ButterflyReport.density_ok` | Durrleman's {math}`g(k)` is never negative, so neither is the density |
| {attr}`~vollum.ButterflyReport.wings_ok` | both wing slopes are below 2, so call prices fall to zero |

Vogt's smile has positive variance and gentle wings. Its density is what fails:

```{code-cell} ipython3
report.variance_ok, report.density_ok, report.wings_ok
```

When {math}`g` goes negative, the report says where:

```{code-cell} ipython3
report.min_g, report.argmin, report.intervals
```

`intervals` are in log-moneyness, {math}`k = \ln(K/F)`. Give a forward and they come
back as strikes too:

```{code-cell} ipython3
vogt.check_arbitrage(forward=4812.5).strike_intervals
```

The density is negative wherever {math}`g` is, so on this smile a butterfly spread with
strikes in that range would have a negative price: a payment for taking a position that
cannot lose. Here is {math}`g` across the smile, with the failing stretch in red:

```{code-cell} ipython3
:tags: [remove-input]
import matplotlib.pyplot as plt
import numpy as np
import vollum.plot

k = np.linspace(-1.5, 2.0, 701)
g = vogt.durrleman_g(k)


def draw(dark):
    c = vollum.plot.palette(dark=dark)
    with vollum.plot.style(dark=dark):
        fig, ax = plt.subplots()
        ax.plot(k, g, color=c["oxblood"])
        ax.fill_between(k, g, 0, where=g < 0, color=c["signal"], linewidth=0)
        ax.axhline(0, color=c["ink"], linewidth=1)
        ax.annotate(
            f"Negative from k = {report.intervals[0][0]:.2f} to {report.intervals[0][1]:.2f}",
            xy=(report.argmin, report.min_g),
            xytext=(16, -4),
            textcoords="offset points",
            color=c["signal"],
            va="top",
        )
        ax.set_xlabel("Log-moneyness k")
        ax.set_ylabel("Durrleman's g(k)")
        ax.set_title("Vogt's smile has a negative density to the right of the money")
    return ax


show(draw)
```

## A calendar report

A surface also needs total variance to rise with the expiry at every log-moneyness.
{func}`~vollum.check_calendar` checks consecutive pairs of smiles. Fitted one expiry at a
time, the sample chain's smiles cross in the right wing:

```{code-cell} ipython3
from vollum.data import sample_chain

chain = sample_chain().clean()
vols = vl.implied_vol(chain, vl.forwards(chain))
smiles = [vl.fit_svi(vols, expiry) for expiry in vols.expiries]

calendar = vl.check_calendar(smiles)
print(calendar)
```

Each pair is a {class}`~vollum.CalendarPair`, with the smallest gap in total variance
between the two expiries and where it is negative:

```{code-cell} ipython3
failing = [pair for pair in calendar.pairs if not pair.ok]
[(str(p.earlier)[:10], str(p.later)[:10], p.intervals) for p in failing]
```

An interval that ends at infinity means the gap keeps growing in that wing: the later
smile's wing is less steep than the earlier one's, and no amount of distance will put
them back in order.

## A surface report

{meth}`~vollum.SSVISurface.check_arbitrage` puts the butterfly check of every expiry and
the calendar check together, and also says whether the SSVI parameters meet Gatheral and
Jacquier's sufficient conditions:

```{code-cell} ipython3
surface = vl.fit_ssvi(vols)
checked = surface.check_arbitrage()
print(checked)
```

```{code-cell} ipython3
checked.ok, checked.conditions_ok, checked.butterfly_ok, checked.calendar_ok
```

## Keep the report

Every report has `to_dict()`, which returns plain Python types for JSON, so the check
can be stored with the surface it describes:

```{code-cell} ipython3
report.to_dict()
```

## Tolerance

Each check takes a `tolerance`, by default {math}`10^{-10}`. A value of {math}`g` or a
gap in total variance counts as negative only below minus the tolerance, so a smile that
touches zero to rounding error still passes. Raise it only if you know your inputs are
noisy at that level, and say so where you report the result.
