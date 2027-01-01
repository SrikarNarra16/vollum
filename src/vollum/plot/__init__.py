"""Charts in the Vollum house style.

Needs Matplotlib, from the optional extra: ``pip install "vollum[plot]"``. Importing
this module is the only thing in Vollum that imports Matplotlib.

Five charts come ready made, each drawn on a Matplotlib ``Axes`` and returned:

- :func:`smile`: a fitted smile against strike, with the quotes it was fitted to.
- :func:`total_variance`: total variance by expiry, with any calendar arbitrage in red.
- :func:`density`: the risk-neutral density, with any negative stretch in red.
- :func:`heatmap`: implied volatility across log-moneyness and expiry on ``vollum_surface``.
- :func:`surface3d`: 3D implied volatility surface in the house style.

Each works out a title that states what the chart shows. The house style is here too,
so that any other chart can follow the design language:

    >>> import matplotlib.pyplot as plt
    >>> import vollum.plot
    >>> with vollum.plot.style():
    ...     fig, ax = plt.subplots()
    ...     _ = ax.plot([0.1, 0.2], [0.21, 0.19], label="SSVI fit")
    >>> plt.close(fig)
"""

from vollum.plot._charts import density, heatmap, smile, surface3d, total_variance
from vollum.plot._style import STYLE_PATH, palette, register_colormaps, style
from vollum.plot._tokens import DARK, LIGHT, SURFACE_RAMP, VIOLATION_RAMP

__all__ = [
    "DARK",
    "LIGHT",
    "STYLE_PATH",
    "SURFACE_RAMP",
    "VIOLATION_RAMP",
    "density",
    "heatmap",
    "palette",
    "register_colormaps",
    "smile",
    "style",
    "surface3d",
    "total_variance",
]
