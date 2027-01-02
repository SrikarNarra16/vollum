---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# SABR implied volatility

Interest-rate desks and many FX and equity options desks describe a single expiry's
volatility smile with the SABR (*stochastic alpha, beta, rho*) model of Hagan, Kumar,
Lesniewski and Woodward (2002). Unlike SVI, which parameterizes total variance directly,
SABR starts from a diffusion for the forward {math}`F_t` and its stochastic volatility
{math}`\alpha_t`:

$$
\mathrm{d}F_t = \alpha_t\,F_t^\beta\,\mathrm{d}W_t^{(1)}, \qquad
\mathrm{d}\alpha_t = \nu\,\alpha_t\,\mathrm{d}W_t^{(2)}, \qquad
\mathrm{d}\langle W^{(1)}, W^{(2)}\rangle_t = \rho\,\mathrm{d}t.
$$

Each parameter controls one aspect of the smile:

| Parameter | Domain | What it controls |
| --- | --- | --- |
| {math}`\alpha` | {math}`\alpha > 0` | overall level of volatility |
| {math}`\beta` | {math}`0 \le \beta \le 1` | backbone elasticity (0 = normal, 1 = lognormal) |
| {math}`\rho` | {math}`-1 < \rho < 1` | skew between low and high strikes |
| {math}`\nu` | {math}`\nu \ge 0` | curvature (smile convexity from vol of vol) |

## Hagan et al.'s (2002) closed-form formula

Through a singular perturbation expansion in {math}`\nu^2 T`, Hagan et al. (2002)
approximate the Black-76 implied volatility for strike {math}`K > 0` and expiry
{math}`T` years as

$$
\sigma_{\text{SABR}}(F, K, T) =
\frac{\alpha}{(FK)^{(1-\beta)/2}\left[1 + \frac{(1-\beta)^2}{24}\ln^2(F/K) + \frac{(1-\beta)^4}{1920}\ln^4(F/K)\right]}
\,\frac{z}{x(z)}\,\left[1 + \left(\frac{(1-\beta)^2 \alpha^2}{24(FK)^{1-\beta}} + \frac{\rho\beta\nu\alpha}{4(FK)^{(1-\beta)/2}} + \frac{2 - 3\rho^2}{24}\nu^2\right)T\right],
$$

with

$$
z = \frac{\nu}{\alpha}(FK)^{(1-\beta)/2}\ln(F/K), \qquad
x(z) = \ln\!\left(\frac{\sqrt{1 - 2\rho z + z^2} + z - \rho}{1 - \rho}\right).
$$

At the money ({math}`K = F`), {math}`\ln(F/K) = 0` and {math}`z / x(z) \to 1`, reducing
continuously to

$$
\sigma_{\text{ATM}} = \frac{\alpha}{F^{1-\beta}}
\left[1 + \left(\frac{(1-\beta)^2\alpha^2}{24 F^{2-2\beta}} + \frac{\rho\beta\nu\alpha}{4 F^{1-\beta}} + \frac{2 - 3\rho^2}{24}\nu^2\right)T\right].
$$

Near {math}`z = 0`, Vollum evaluates {math}`z / x(z)` with a fourth-order Taylor series so
small strikes near the forward keep full double-precision smoothness.

```{code-cell} ipython3
import numpy as np
import vollum as vl

model = vl.SABR(alpha=0.25, beta=0.7, rho=-0.35, nu=0.45)
strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
model.vol(forward=100.0, strike=strikes, expiry=1.0)
```

## Fitting

Desks rarely fit all four parameters. One expiry barely tells {math}`\beta` apart from
{math}`\rho`, since both tilt the smile, so {math}`\beta` is chosen by convention (0.5
and 1 are common) and {math}`\alpha`, {math}`\rho` and {math}`\nu` are fitted.
{func}`~vollum.fit_sabr` follows West (2005): for any {math}`\rho` and {math}`\nu` it
solves the at-the-money formula above, a cubic in {math}`\alpha`, for its smallest
positive root, so the fitted smile passes exactly through the at-the-money quote. It then
fits {math}`\rho` and {math}`\nu` to the rest of the smile by least squares in implied
volatility, with {math}`|\rho| \le 0.999` and {math}`0 \le \nu \le 10`.

Where no strike sits exactly at the forward, the at-the-money vol is interpolated linearly
in log-moneyness between the nearest quotes on either side. `rmse` and `max_error` are in
volatility units: 0.01 is one vol point.

```{code-cell} ipython3
true = vl.SABR(alpha=2.0, beta=0.5, rho=-0.4, nu=0.7)
strikes = 100.0 * np.exp(np.linspace(-0.4, 0.4, 21))
prices = vl.black76_price(100.0, strikes, 1.0, true.vol(100.0, strikes, 1.0))
chain = vl.OptionChain.from_arrays(
    valuation="2027-01-04",
    expiry="2028-01-04",
    strike=strikes,
    kind="call",
    bid=prices,
    ask=prices,
)
curve = vl.ForwardCurve(
    valuation="2027-01-04",
    expiry=["2028-01-04"],
    forward=[100.0],
    discount=[1.0],
    pairs=[0],
)
smile = vl.fit_sabr(vl.implied_vol(chain, curve, quotes="all"), beta=0.5)
smile
```

On a real chain, {func}`~vollum.forwards` gives the curve and the default
`quotes="otm"` keeps the out-of-the-money side; pass `weights="vega"` or
`weights="spread"` to weight quotes as {func}`~vollum.quote_weights` describes.

## When to use SABR rather than SVI

- **SABR** ties skew and at-the-money level to the forward via {math}`\beta`, so traders
  use it when delta-hedging rates, swaps or FX options where forward dynamics and sticky
  backbone matter, and when pricing single expiries. Its weakness is the asymptotic
  expansion: at low strikes and long expiries, Hagan's formula can imply a negative
  risk-neutral density (Obłój, 2007).
- **[SVI](svi.md) and [SSVI](ssvi.md)** fit equity and index smiles directly in total
  variance across arbitrary wings matching Lee's (2004) moment formula, and SSVI
  eliminates calendar and butterfly arbitrage across the full surface by construction.

## Sources

- Hagan, P. S., Kumar, D., Lesniewski, A. S., and Woodward, D. E. (2002). Managing
  smile risk. *Wilmott Magazine*, 2002(9), 84–108. <https://wilmott.com/?p=3482>
- West, G. (2005). Calibration of the SABR model in illiquid markets. *Applied
  Mathematical Finance*, 12(4), 371–385. <https://doi.org/10.1080/13504860500148672>
- Obłój, J. (2007). Fine-tune your smile: correction to Hagan et al.
  <https://arxiv.org/abs/0708.0998>
- Lee, R. W. (2004). The moment formula for implied volatility at extreme strikes.
  *Mathematical Finance*, 14(3), 469–480.
  <https://doi.org/10.1111/j.0960-1627.2004.00200.x>
