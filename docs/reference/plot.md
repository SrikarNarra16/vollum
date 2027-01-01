# Plotting

`vollum.plot` draws smiles, total variance and densities in the house style, by day and
by night. It needs the plot extra: `pip install "vollum[plot]"`. Each chart function
returns the Matplotlib `Axes` it drew on, so you can add to it.

```{eval-rst}
.. automodule:: vollum.plot
   :members: smile, total_variance, density, heatmap, surface3d, style, palette, register_colormaps
   :member-order: bysource
```

## Colors and the style sheet

The colors are the design tokens in `docs/design/tokens.css`, and a test fails if the
two drift apart. Each is importable from `vollum.plot`.

```{eval-rst}
.. autodata:: vollum.plot._tokens.LIGHT
   :no-value:
   :no-index:
.. autodata:: vollum.plot._tokens.DARK
   :no-value:
   :no-index:
.. autodata:: vollum.plot._tokens.SURFACE_RAMP
   :no-value:
   :no-index:
.. autodata:: vollum.plot._tokens.VIOLATION_RAMP
   :no-value:
   :no-index:
.. autodata:: vollum.plot._style.STYLE_PATH
   :no-value:
   :no-index:
```
