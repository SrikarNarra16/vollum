# Prices and Greeks

Black-76 prices an option on a forward; Black–Scholes prices one on spot with a rate and a dividend yield. Both are vectorized over every argument and return Greeks per unit of the underlying, per unit of volatility and per year.

```{eval-rst}
.. automodule:: vollum.black
   :no-members:
```

```{eval-rst}
.. currentmodule:: vollum
```

## Prices

```{eval-rst}
.. autofunction:: black76_price
```

```{eval-rst}
.. autofunction:: black_scholes_price
```

## Greeks

```{eval-rst}
.. autofunction:: black76_greeks
```

```{eval-rst}
.. autofunction:: black_scholes_greeks
```

```{eval-rst}
.. autoclass:: Greeks
```

## The normalized Black function

```{eval-rst}
.. autofunction:: normalized_black
```

```{eval-rst}
.. autofunction:: normalized_vega
```
