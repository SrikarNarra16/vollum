# SABR model

Hagan, Kumar, Lesniewski and Woodward's (2002) closed-form Black implied volatility formula
for a single expiry under the SABR stochastic volatility model, and its calibration to one
expiry of a chain with β fixed.

```{eval-rst}
.. automodule:: vollum.sabr
   :no-members:
```

```{eval-rst}
.. currentmodule:: vollum
```

```{eval-rst}
.. autoclass:: SABR
```

## Fitting a smile

```{eval-rst}
.. autofunction:: fit_sabr
```

```{eval-rst}
.. autoclass:: SABRSmile
```

```{eval-rst}
.. autofunction:: vollum.sabr.alpha_from_atm
```

```{eval-rst}
.. autodata:: vollum.sabr.RHO_BOUND
```

```{eval-rst}
.. autodata:: vollum.sabr.NU_BOUND
```
