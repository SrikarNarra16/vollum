# Implied volatility

One function inverts a whole chain; three lower-level ones invert prices you already have. All of them agree with the price they invert to within a few units in the last place.

```{eval-rst}
.. automodule:: vollum.iv
   :no-members:
```

```{eval-rst}
.. currentmodule:: vollum
```

## A whole chain

```{eval-rst}
.. autofunction:: implied_vol
```

```{eval-rst}
.. autoclass:: ImpliedVols
```

## Prices you already have

```{eval-rst}
.. autofunction:: implied_vol_black76
```

```{eval-rst}
.. autofunction:: implied_vol_black_scholes
```

```{eval-rst}
.. autofunction:: normalized_implied_vol
```

```{eval-rst}
.. autoclass:: ImpliedVolError
```
