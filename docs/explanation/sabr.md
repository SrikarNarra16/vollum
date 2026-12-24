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
- Obłój, J. (2007). Fine-tune your smile: correction to Hagan et al.
  <https://arxiv.org/abs/0708.0998>
- Lee, R. W. (2004). The moment formula for implied volatility at extreme strikes.
  *Mathematical Finance*, 14(3), 469–480.
  <https://doi.org/10.1111/j.0960-1627.2004.00200.x>
