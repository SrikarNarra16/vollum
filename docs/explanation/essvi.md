---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Extended SSVI

[SSVI](ssvi.md) gives every expiry the same skew {math}`\rho`. Index surfaces rarely
behave that way: the skew is steep at the front and flattens further out, so one shared
{math}`\rho` is a compromise that fits neither end. Hendriks and Martini's (2019)
*extended SSVI* (eSSVI) lets the skew depend on the expiry, and keeps the surface free of
static arbitrage under explicit conditions on each slice and on each pair of
consecutive slices.

## One slice

Each expiry has a slice of three numbers: the at-the-money total variance
{math}`\theta`, its own skew {math}`\rho`, and {math}`\psi = \theta\varphi(\theta)`,
which sets the at-the-money slope of total variance, {math}`\partial_k w(0) = \rho\psi`.
Total variance at log-moneyness {math}`k` is

$$
w(k) = \frac{\theta}{2}\left(1 + \frac{\rho\psi k}{\theta}
    + \sqrt{\left(\frac{\psi k}{\theta} + \rho\right)^2 + 1 - \rho^2}\right),
$$

which is an SSVI smile with {math}`\varphi = \psi/\theta`, and so a raw SVI smile
({meth}`~vollum.ESSVISlice.smile`). Gatheral and Jacquier's (2014) theorem 4.2 keeps it
free of butterfly arbitrage when

$$
\psi < \frac{4}{1 + |\rho|}, \qquad \psi \le 2\sqrt{\frac{\theta}{1 + |\rho|}}.
$$

## Two slices

Far in either wing, {math}`w` grows like {math}`\psi(1 \pm \rho)|k|/2`. For the later
slice never to dip below the earlier one, neither wing slope may fall, and neither may
{math}`\theta` (Hendriks and Martini, 2019, proposition 3.5):

$$
\theta_2 \ge \theta_1, \qquad
\psi_2(1 + \rho_2) \ge \psi_1(1 + \rho_1), \qquad
\psi_2(1 - \rho_2) \ge \psi_1(1 - \rho_1).
$$

These are necessary but not enough. Two slices with the same left wing slope, where the
later one's wing starts lower, cross however much {math}`\theta` rises. The same
proposition makes the conditions sufficient with either of

$$
\frac{\psi_2}{\theta_2} \le \frac{\psi_1}{\theta_1}
\qquad\text{or}\qquad
(\rho_1 - c\rho_2)^2 \le (p - 1)\left(\frac{c^2}{p} - 1\right),
\quad p = \frac{\theta_2}{\theta_1},\ c = \frac{\psi_2}{\psi_1}.
$$

The first says the curvature {math}`\varphi` does not rise with {math}`\theta`, which
holds for both of SSVI's curvature functions; with one {math}`\rho` everywhere and
{math}`\psi = \theta\varphi(\theta)`, eSSVI is SSVI again.
{meth}`~vollum.ESSVISlice.free_of_calendar_arbitrage_before` checks these conditions,
and {meth}`~vollum.ESSVISurface.check_arbitrage` also scans each pair for an actual
crossing.

## The fit, one slice at a time

{func}`~vollum.fit_essvi` follows Corbetta, Cohort, Laachir and Martini (2019): it fits
the earliest expiry first, then each later expiry inside the region the one before it
allows. Each slice is parameterized so that the optimizer cannot leave that region. The
skew is held to the interval where the first butterfly bound can still be met,
{math}`\theta` starts at the least value the other bounds allow, and {math}`\psi` runs
between the wing-slope bound and the smallest of its upper bounds, using the first of
the two sufficient alternatives. Errors are measured in implied volatility, as in
{func}`~vollum.fit_ssvi`.

```{code-cell} ipython3
import datetime as dt

import vollum as vl
from vollum.data import sample_chain

chain = sample_chain().clean(max_age=dt.timedelta(minutes=15))
vols = vl.implied_vol(chain, vl.forwards(chain))
surface = vl.fit_essvi(vols)
print(surface)
```

The sample chain was priced from an SSVI surface, so its skew barely moves and eSSVI fits
it only a little more closely than SSVI does:

```{code-cell} ipython3
round(100 * surface.rmse, 4), round(100 * vl.fit_ssvi(vols).rmse, 4)
```

## Between and beyond the slices

Between two fitted expiries {math}`T_i < t < T_{i+1}`, with
{math}`\lambda = (t - T_i)/(T_{i+1} - T_i)`, the surface interpolates {math}`\theta`,
{math}`\psi` and the product {math}`\rho\psi` linearly in {math}`\lambda` (Corbetta et
al., 2019, section 5.1). Each of the conditions above is kept by this: the wing slopes
and {math}`\theta` are linear and rise, {math}`\psi/\theta` moves monotonically between
its end values, and the butterfly bounds hold along the segment.

Before the first expiry, {math}`\theta` and {math}`\psi` shrink in proportion to time
and {math}`\rho` stays that of the first slice (their section 5.2), so the at-the-money
volatility stays the first one, as in {class}`~vollum.SSVISurface`. Beyond the last,
{math}`\theta` grows in proportion to time, keeping the last at-the-money volatility,
and {math}`\rho` and {math}`\psi` are held (their section 5.3).

## When to reach for it

Use eSSVI when SSVI's single skew is the reason it misses: the front expiries want a
steeper skew than the back ones. It keeps SSVI's guarantees at three numbers per expiry,
against SSVI's one per expiry plus three shared. Because it fits one slice at a time, an
early slice fitted badly limits every later one; check the fit expiry by expiry. A fit of
all slices at once is not offered.

## Sources

- Hendriks, S. and Martini, C. (2019). The extended SSVI volatility surface. *Journal of
  Computational Finance*, 22(5), 25–39. <https://doi.org/10.21314/JCF.2019.365>
- Corbetta, J., Cohort, P., Laachir, I. and Martini, C. (2019). Robust calibration and
  arbitrage-free interpolation of SSVI slices. *Decisions in Economics and Finance*,
  42(2), 665–677. <https://doi.org/10.1007/s10203-019-00249-8>
- Gatheral, J. and Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces.
  *Quantitative Finance*, 14(1), 59–71. <https://doi.org/10.1080/14697688.2013.819986>
