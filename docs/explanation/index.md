# Theory

These pages explain the mathematics behind each step from quotes to a surface, what each
method assumes, and where it comes from. Each ends with its sources. They are written to
be read in order, but each stands on its own.

```{toctree}
:hidden:

implied-volatility
forwards
svi
ssvi
essvi
sabr
density
references
```

| Page | The question it answers |
| --- | --- |
| [Implied volatility](implied-volatility.md) | What number does an option price stand for, and how is it found to the last digit? |
| [Forwards from put–call parity](forwards.md) | Which forward and discount factor do the quotes themselves agree on? |
| [SVI and butterfly arbitrage](svi.md) | How is one expiry's smile described, and when does it imply a negative density? |
| [SSVI and calendar arbitrage](ssvi.md) | How do the smiles of all expiries fit together without contradicting each other? |
| [Extended SSVI](essvi.md) | What if the skew should change from one expiry to the next? |
| [SABR implied volatility](sabr.md) | How do Hagan et al.'s four stochastic volatility parameters generate a smile? |
| [The risk-neutral density](density.md) | What do option prices say about where the underlying will be? |
| [References](references.md) | Every source these pages and the code rely on |

Throughout, {math}`F` is the forward to an expiry, {math}`D` the discount factor,
{math}`T` the time to expiry in years, {math}`k = \ln(K/F)` the log-moneyness of strike
{math}`K`, and {math}`w = \sigma^2 T` the total implied variance.
