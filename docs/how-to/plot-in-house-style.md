---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Plot in the house style

```{code-cell} ipython3
:tags: [remove-cell]
from vollum_docs_charts import show
```

`vollum.plot` draws five charts ready made, and gives you the style they use for any
chart of your own. It needs the plot extra:

```console
$ pip install "vollum[plot]"
```

Every chart follows the same rules: the title is a sentence that states the finding,
series are labeled where they end rather than in a legend box, the model is oxblood and
the market ink, one brass point marks the thing to look at, and red appears only for a
failure, with a label that says so.

## Smile, total variance and density

```{code-cell} ipython3
import vollum as vl
import vollum.plot
from vollum.data import sample_chain

chain = sample_chain().clean()
vols = vl.implied_vol(chain, vl.forwards(chain))
surface = vl.fit_ssvi(vols)
```

If your quotes are already in a Polars frame, pass them straight to
{meth}`~vollum.OptionChain.from_frame` and continue with the same calls:

```{code-cell} ipython3
import polars as pl

quotes_pl = sample_chain().to_frame("polars")
chain_pl = vl.OptionChain.from_frame(quotes_pl, valuation=chain.valuation).clean()
vols_pl = vl.implied_vol(chain_pl, vl.forwards(chain_pl))
vols_pl.to_frame("polars").select("expiry", "strike", "kind", "vol").head(5)
```

```{code-cell} ipython3
:tags: [remove-cell]
import numpy as np

np.testing.assert_allclose(vols_pl.vol, vols.vol, equal_nan=True)
```

{func}`~vollum.plot.smile` draws a fitted smile with the quotes it was fitted to, each
with a bar from the bid's vol to the ask's:

```{code-cell} ipython3
:tags: [remove-output]
vollum.plot.smile(surface, vols, expiry="2027-06-18")
```

```{code-cell} ipython3
:tags: [remove-input]
show(lambda dark: vollum.plot.smile(surface, vols, expiry="2027-06-18", dark=dark))
```

{func}`~vollum.plot.total_variance` draws every expiry's total variance against
log-moneyness. Lines must never cross; where they do, the gap is drawn in red:

```{code-cell} ipython3
:tags: [remove-output]
vollum.plot.total_variance(surface)
```

```{code-cell} ipython3
:tags: [remove-input]
show(lambda dark: vollum.plot.total_variance(surface, dark=dark))
```

{func}`~vollum.plot.density` draws the risk-neutral density at one expiry:

```{code-cell} ipython3
:tags: [remove-output]
vollum.plot.density(surface.density("2027-06-18"))
```

```{code-cell} ipython3
:tags: [remove-input]
show(lambda dark: vollum.plot.density(surface.density("2027-06-18"), dark=dark))
```

Each returns the Matplotlib `Axes` it drew on, so you can add to it, and each takes
`title=` if the sentence it writes is not the one you want.

## The whole surface at once

{func}`~vollum.plot.heatmap` and {func}`~vollum.plot.surface3d` render an
{class}`~vollum.SSVISurface` across log-moneyness and expiry using the ``vollum_surface``
color ramp and percent ticks:

```{code-cell} ipython3
:tags: [remove-output]
vollum.plot.heatmap(surface)
```

```{code-cell} ipython3
:tags: [remove-input]
show(lambda dark: vollum.plot.heatmap(surface, dark=dark))
```

```{code-cell} ipython3
:tags: [remove-output]
vollum.plot.surface3d(surface)
```

```{code-cell} ipython3
:tags: [remove-input]
show(lambda dark: vollum.plot.surface3d(surface, dark=dark))
```

## By night

Pass `dark=True` to any of them for the night palette, for dark slides and dark-mode
pages. The charts on this site switch with the page.

```{code-cell} ipython3
:tags: [remove-output]
vollum.plot.smile(surface, vols, expiry="2027-06-18", dark=True)
```

## Your own charts

Draw inside {func}`vollum.plot.style` and a chart of your own picks up the fonts, the
colors and the rules. {func}`~vollum.plot.palette` gives the colors by role. Here the
at-the-money volatility of each expiry, with the shortest marked in brass:

```{code-cell} ipython3
:tags: [remove-output]
import matplotlib.pyplot as plt


def term_structure(dark=False):
    c = vollum.plot.palette(dark=dark)
    years, atm = surface.time, surface.atm_vol
    with vollum.plot.style(dark=dark):
        fig, ax = plt.subplots()
        ax.plot(years, 100 * atm, color=c["oxblood"], marker="o", markersize=4)
        ax.plot(years[0], 100 * atm[0], "o", color=c["brass"], markersize=8)
        ax.annotate(
            f"{100 * atm[0]:.1f}% to {str(surface.expiry[0])[:10]}",
            xy=(years[0], 100 * atm[0]),
            xytext=(10, -4),
            textcoords="offset points",
            va="top",
            color=c["brass_deep"],
        )
        ax.set_xlabel("Years to expiry")
        ax.set_ylabel("At-the-money volatility, %")
        ax.set_title("At-the-money volatility rises with the expiry")
    return ax


term_structure()
```

```{code-cell} ipython3
:tags: [remove-input]
show(term_structure)
```

## Saving a chart

The style saves at 200 dots per inch with the page color as background, so a saved PNG
matches the page it goes on. For the web, SVG with the text left as text keeps the type
sharp and searchable:

```{code-cell} ipython3
:tags: [remove-output]
import matplotlib as mpl

with vollum.plot.style(), mpl.rc_context({"svg.fonttype": "none"}):
    ax = vollum.plot.smile(surface, vols, expiry="2027-06-18")
    ax.figure.savefig("smile.svg")
plt.close("all")
```

```{code-cell} ipython3
:tags: [remove-cell]
import os

os.remove("smile.svg")
```
