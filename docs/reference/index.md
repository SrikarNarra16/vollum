# API reference

Everything below is importable from the top-level package, `import vollum as vl`, except
the sample chain and the plots, which live in `vollum.data` and `vollum.plot`. Names that
start with an underscore are private and may change in any release.

```{toctree}
:hidden:

pricing
implied-vol
chain
forwards
svi
ssvi
essvi
sabr
arbitrage
density
data
plot
```

| Page | What it covers |
| --- | --- |
| [Prices and Greeks](pricing.md) | {func}`~vollum.black76_price`, {func}`~vollum.black_scholes_price`, their Greeks, and the normalized Black function |
| [Implied volatility](implied-vol.md) | {func}`~vollum.implied_vol` for a whole chain, and inversions of single prices |
| [Option chains](chain.md) | {class}`~vollum.OptionChain`, cleaning, and {class}`~vollum.CleaningReport` |
| [Forwards and discount factors](forwards.md) | {func}`~vollum.forwards` and {class}`~vollum.ForwardCurve` |
| [SVI smiles](svi.md) | {func}`~vollum.fit_svi`, {class}`~vollum.SVISmile` and {class}`~vollum.RawSVI` |
| [SSVI surfaces](ssvi.md) | {func}`~vollum.fit_ssvi`, {class}`~vollum.SSVISurface` and the curvature functions |
| [Extended SSVI surfaces](essvi.md) | {func}`~vollum.fit_essvi`, {class}`~vollum.ESSVISurface` and {class}`~vollum.ESSVISlice` |
| [SABR model](sabr.md) | {class}`~vollum.SABR` and Hagan et al.'s (2002) Black implied volatility formula |
| [Arbitrage checks](arbitrage.md) | {class}`~vollum.SurfaceReport`, {func}`~vollum.durrleman_g` and {func}`~vollum.check_calendar` |
| [Risk-neutral density](density.md) | {class}`~vollum.Density` |
| [The sample chain](data.md) | {func}`~vollum.data.sample_chain` and the parameters it was priced from |
| [Plotting](plot.md) | {func}`~vollum.plot.smile`, {func}`~vollum.plot.total_variance`, {func}`~vollum.plot.density` and the house style |
