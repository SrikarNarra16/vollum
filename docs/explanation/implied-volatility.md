---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Implied volatility

An option price is a statement about the future, in a unit that is hard to compare from
one strike or expiry to the next. Implied volatility restates it in a common unit: the
volatility that, put into Black's formula, gives back the price.

## Black's formula

Black (1976) priced an option on a forward. A European option with strike {math}`K`,
expiry {math}`T`, forward {math}`F` and discount factor {math}`D` is worth

$$
V = D\,\theta\left[F\,\Phi(\theta d_1) - K\,\Phi(\theta d_2)\right],
\qquad
d_{1,2} = \frac{\ln(F/K)}{\sigma\sqrt{T}} \pm \frac{\sigma\sqrt{T}}{2},
$$

with {math}`\theta = 1` for a call and {math}`-1` for a put, and {math}`\Phi` the
standard normal distribution function. It is the Black and Scholes (1973) and Merton
(1973) formula written in terms of the forward, which is the natural variable for
options on futures, on indexes with dividends, and on anything whose carry you would
rather not forecast. Black–Scholes on spot {math}`S` with rate {math}`r` and dividend
yield {math}`q` is the same formula with {math}`F = S e^{(r-q)T}` and
{math}`D = e^{-rT}`.

## Why the inverse exists

For a call, the price rises strictly with {math}`\sigma`, from the discounted intrinsic
value {math}`D\max(F-K, 0)` as {math}`\sigma \to 0` to {math}`DF` as
{math}`\sigma \to \infty`; vega, its derivative, is positive everywhere. So any price
strictly between those bounds has exactly one implied volatility, and any price outside
them has none. Vollum returns NaN for such a price, or raises
{class}`~vollum.ImpliedVolError` with `on_error="raise"`, and returns 0 for a price
equal to intrinsic value.

## Why it is hard to compute well

Implied volatility has no closed form, so it is found by iteration, and the obvious
iteration, Newton's method on the price, fails exactly where the answer matters most.
Far from the money, vega is tiny, so a Newton step can overshoot by orders of magnitude.
And the price itself is the difference of two nearly equal terms, so written as above it
loses every significant digit for deep out-of-the-money options or short expiries,
leaving nothing to invert.

## Jäckel's method

Jäckel (2015) removes both problems. He writes the undiscounted price as
{math}`\sqrt{FK}\,b(x, s)` with {math}`x = \ln(F/K)` and {math}`s = \sigma\sqrt{T}`,
where

$$
b(x, s) = \Phi\!\left(\frac{x}{s} + \frac{s}{2}\right) e^{x/2}
        - \Phi\!\left(\frac{x}{s} - \frac{s}{2}\right) e^{-x/2}
$$

is the *normalized Black function*. Then:

1. **Out of the money first.** An in-the-money price is turned into the price of the
   out-of-the-money option at the same strike by put–call parity, so the inversion
   only ever sees a time value, never a time value hidden under a large intrinsic one.
2. **No cancellation.** {math}`b` is evaluated in one of four regions, each with a
   formula that keeps full precision there: an asymptotic expansion far out of the
   money, a Taylor expansion for small {math}`s`, scaled complementary error functions
   in between, and plain normal distribution functions near the money.
3. **A guess that is nearly right.** The initial guess comes from one of four rational
   cubic interpolations (Delbourgo and Gregory, 1985) of {math}`b` that match it and its
   slope at the region boundaries.
4. **An objective that is nearly linear.** Householder's third-order method then
   refines the guess on a transformed objective chosen in each region so that the
   iteration converges almost at once. Two iterations reach the accuracy that double
   precision allows.

Vollum runs all of this on whole NumPy arrays, so a chain of ten thousand options is one
call, and finishes any entry whose iterations have not settled by bisection on a bracket
that always contains the root. An answer is never silently wrong.

## How accurate it is

Price a hundred thousand out-of-the-money options, from near the money to strikes seven
times the forward or a seventh of it, and invert the prices:

```{code-cell} ipython3
import numpy as np
import vollum as vl

rng = np.random.default_rng(7)
n = 100_000
forward = 100.0
strike = forward * np.exp(rng.uniform(-2.0, 2.0, n))
years = rng.uniform(1 / 365, 5.0, n)
vol = rng.uniform(0.05, 1.0, n)
kind = np.where(strike >= forward, "call", "put")

price = vl.black76_price(forward, strike, years, vol, kind=kind)
recovered = vl.implied_vol_black76(price, forward, strike, years, kind=kind)

# The deepest prices fall below the smallest normal double, about 1e-308, where
# floating point keeps fewer digits; leave those few out.
priced = price >= np.finfo(float).tiny
error = np.abs(recovered - vol)[priced]
print(f"{priced.sum():,} options, prices down to {price[priced].min():.0e}")
print(f"largest error in volatility: {error.max():.1e}")
```

Every one comes back to within a few parts in {math}`10^{15}`, the deepest out of the
money included. An in-the-money price carries its time value under a
large intrinsic value, so it holds fewer digits of volatility to begin with; that is why
{func}`~vollum.implied_vol` reads volatility from out-of-the-money quotes by default.

## In Vollum

- {func}`~vollum.implied_vol` inverts a whole chain, out-of-the-money quotes by
  default, at the bid, the mid and the ask.
- {func}`~vollum.implied_vol_black76`, {func}`~vollum.implied_vol_black_scholes` and
  {func}`~vollum.normalized_implied_vol` invert prices you already have.
- {func}`~vollum.normalized_black` and {func}`~vollum.normalized_vega` expose the
  normalized function itself.

## Sources

- Black, F. (1976). The pricing of commodity contracts. *Journal of Financial
  Economics*, 3(1–2), 167–179. <https://doi.org/10.1016/0304-405X(76)90024-6>
- Black, F. and Scholes, M. (1973). The pricing of options and corporate liabilities.
  *Journal of Political Economy*, 81(3), 637–654. <https://doi.org/10.1086/260062>
- Delbourgo, R. and Gregory, J. A. (1985). Shape preserving piecewise rational
  interpolation. *SIAM Journal on Scientific and Statistical Computing*, 6(4), 967–976.
  <https://doi.org/10.1137/0906065>
- Jäckel, P. (2015). Let's be rational. *Wilmott*, 2015(75), 40–53.
  <https://doi.org/10.1002/wilm.10395>
- Merton, R. C. (1973). Theory of rational option pricing. *Bell Journal of Economics
  and Management Science*, 4(1), 141–183. <https://doi.org/10.2307/3003143>
