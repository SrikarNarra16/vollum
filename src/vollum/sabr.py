r"""SABR stochastic volatility model: Hagan et al. (2002) implied volatility.

The SABR model drives a forward price :math:`F_t` and its instantaneous stochastic
volatility :math:`\alpha_t` under the forward measure by

.. math::

    \mathrm{d}F_t = \alpha_t\,F_t^\beta\,\mathrm{d}W_t^{(1)}, \qquad
    \mathrm{d}\alpha_t = \nu\,\alpha_t\,\mathrm{d}W_t^{(2)}, \qquad
    \mathrm{d}\langle W^{(1)}, W^{(2)}\rangle_t = \rho\,\mathrm{d}t,

where :math:`\beta \in [0, 1]` sets the backbone elasticity, :math:`\nu \ge 0` is the
volatility of volatility, and :math:`\rho \in (-1, 1)` correlates spot and variance moves
(Hagan et al., 2002).

Its asymptotic expansion gives a closed-form approximation for the Black-76 implied
volatility :math:`\sigma(F, K, T)` at strike :math:`K` and time to expiry :math:`T` in
years. Near the money (:math:`z \to 0`), the ratio :math:`z / x(z)` is :math:`0/0` and is
evaluated via a fourth-order Taylor series in :math:`z` below a threshold where both
branches agree to floating-point rounding.

**Known limitation.** Hagan's expansion is an asymptotic approximation in :math:`\nu^2 T`;
at low strikes and long expiries it can understate or bend the left wing enough to imply
negative call-spread / butterfly density (:func:`vollum.durrleman_g` reveals this).

:func:`fit_sabr` calibrates :math:`\alpha`, :math:`\rho` and :math:`\nu` to one expiry of a
chain with :math:`\beta` fixed, keeping the at-the-money quote exact (West, 2005).

References:
    Hagan, P. S., Kumar, D., Lesniewski, A. S., and Woodward, D. E. (2002). Managing
    smile risk. *Wilmott Magazine*, 2002(9), 84–108. https://wilmott.com/?p=3482

    West, G. (2005). Calibration of the SABR model in illiquid markets. *Applied
    Mathematical Finance*, 12(4), 371–385. https://doi.org/10.1080/13504860500148672

    Obłój, J. (2007). Fine-tune your smile: correction to Hagan et al.
    arXiv:0708.0998. https://arxiv.org/abs/0708.0998
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from vollum._dates import DateLike, as_datetime, iso
from vollum._typing import ArrayLike, FloatArray, as_float_array
from vollum.svi import WeightPreset, quote_weights

if TYPE_CHECKING:
    from vollum.iv import ImpliedVols

__all__ = ["SABR", "SABRSmile", "fit_sabr"]

_Z_SERIES_THRESHOLD = 1e-3
"""Below this |z|, z / x(z) switches from log1p to its fourth-order Taylor series."""

_LOG_FK_SERIES_THRESHOLD = 0.25
"""Below this relative strike distance |F - K|/F, compute ln(F/K) via log1p."""


def _z_over_x(z: FloatArray, rho: float) -> FloatArray:
    """Evaluates z / x(z) accurately across z = 0 without cancellation."""
    a1 = 0.5 * rho
    a2 = (3.0 * rho * rho - 1.0) / 6.0
    a3 = (5.0 * rho**3 - 3.0 * rho) / 8.0
    a4 = (35.0 * rho**4 - 30.0 * rho * rho + 3.0) / 40.0
    c1 = -a1
    c2 = a1 * a1 - a2
    c3 = -(a1**3) + 2.0 * a1 * a2 - a3
    c4 = a1**4 - 3.0 * a1 * a1 * a2 + 2.0 * a1 * a3 + a2 * a2 - a4
    series = 1.0 + z * (c1 + z * (c2 + z * (c3 + z * c4)))

    with np.errstate(divide="ignore", invalid="ignore"):
        sq = np.sqrt(np.maximum(1.0 - 2.0 * rho * z + z * z, 0.0))
        # Rationalize sqrt(1 - 2*rho*z + z^2) - 1 so small z avoids catastrophic cancellation.
        arg = z * (1.0 + (z - 2.0 * rho) / (sq + 1.0)) / (1.0 - rho)
        direct = z / np.log1p(arg)

    return np.asarray(np.where(np.abs(z) < _Z_SERIES_THRESHOLD, series, direct), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class SABR:
    r"""Parameters for the SABR stochastic volatility model.

    Uses the standard Black-76 convention on the forward price :math:`F` with time to
    expiry :math:`T` in years. Note that Hagan et al.'s (2002) formula is an asymptotic
    expansion and can imply negative risk-neutral densities at low strikes and long
    expiries.

    Attributes:
        alpha: Initial volatility scale parameter (:math:`\alpha > 0`).
        beta: CEV elasticity / backbone exponent (:math:`\beta \in [0, 1]`).
        rho: Correlation between forward and volatility shocks (:math:`\rho \in (-1, 1)`).
        nu: Volatility of volatility (:math:`\nu \ge 0`).

    Examples:
        >>> from vollum import SABR
        >>> model = SABR(alpha=0.25, beta=0.7, rho=-0.35, nu=0.45)
        >>> round(float(model.vol(100.0, 100.0, 1.0)), 8)
        0.06355438
    """

    alpha: float
    beta: float
    rho: float
    nu: float

    def __post_init__(self) -> None:
        for name in ("alpha", "beta", "rho", "nu"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"SABR parameter {name} must be finite, not {value}.")
            object.__setattr__(self, name, value)
        if self.alpha <= 0.0:
            raise ValueError(f"SABR parameter alpha must be positive; got {self.alpha}.")
        if not 0.0 <= self.beta <= 1.0:
            raise ValueError(f"SABR parameter beta must be between 0 and 1; got {self.beta}.")
        if not -1.0 < self.rho < 1.0:
            raise ValueError(
                f"SABR parameter rho must be strictly between -1 and 1; got {self.rho}."
            )
        if self.nu < 0.0:
            raise ValueError(f"SABR parameter nu must not be negative; got {self.nu}.")

    def vol(self, forward: ArrayLike, strike: ArrayLike, expiry: ArrayLike) -> FloatArray:
        r"""Black implied vol by Hagan et al. (2002), broadcasting the arguments.

        Args:
            forward: Forward price(s) :math:`F > 0`.
            strike: Option strike(s) :math:`K > 0`.
            expiry: Time(s) to expiry :math:`T \ge 0`, in years.

        Returns:
            Annualized Black-76 implied volatilities as a ``float64`` array with the
            broadcast shape of ``forward``, ``strike``, and ``expiry``. Non-positive
            forwards/strikes or negative expiries produce ``NaN``.
        """
        f, k, t = np.broadcast_arrays(
            as_float_array(forward),
            as_float_array(strike),
            as_float_array(expiry),
        )
        one_minus_beta = 1.0 - self.beta

        with np.errstate(divide="ignore", invalid="ignore"):
            valid = (f > 0.0) & (k > 0.0) & (t >= 0.0)
            fk = np.where(valid, f * k, 1.0)
            fk_pow_half = fk ** (0.5 * one_minus_beta)
            fk_pow_full = fk_pow_half * fk_pow_half

            rel_diff = np.abs(f - k) / np.where(valid, f, 1.0)
            near_log = np.log1p(np.where(valid, (f - k) / k, 0.0))
            far_log = np.log(np.where(valid, f / k, 1.0))
            log_fk = np.where(rel_diff < _LOG_FK_SERIES_THRESHOLD, near_log, far_log)
            log_fk2 = log_fk * log_fk

            denom = fk_pow_half * (
                1.0
                + (one_minus_beta**2 / 24.0) * log_fk2
                + (one_minus_beta**4 / 1920.0) * (log_fk2 * log_fk2)
            )

            z = (self.nu / self.alpha) * fk_pow_half * log_fk
            zx = _z_over_x(z, self.rho)

            time_adj = (
                1.0
                + (
                    (one_minus_beta**2 * self.alpha**2) / (24.0 * fk_pow_full)
                    + (self.rho * self.beta * self.nu * self.alpha) / (4.0 * fk_pow_half)
                    + ((2.0 - 3.0 * self.rho * self.rho) * self.nu * self.nu) / 24.0
                )
                * t
            )

            sigma = (self.alpha / denom) * zx * time_adj

        return np.asarray(np.where(valid, sigma, np.nan), dtype=np.float64)

    def to_dict(self) -> dict[str, float]:
        """The parameters as a dictionary, ready for JSON."""
        return {"alpha": self.alpha, "beta": self.beta, "rho": self.rho, "nu": self.nu}

    @classmethod
    def from_dict(cls, params: dict[str, float]) -> SABR:
        """Rebuild a SABR model from :meth:`to_dict` output."""
        return cls(**{name: params[name] for name in ("alpha", "beta", "rho", "nu")})


# --------------------------------------------------------------------------------------
# Calibration to one expiry
# --------------------------------------------------------------------------------------

RHO_BOUND = 0.999
r"""Largest :math:`|\rho|` that :func:`fit_sabr` tries.

Near :math:`\rho = \pm 1` the function :math:`x(z)` loses precision and the smile's wing
on one side becomes a straight line, so the fit stays a little inside the open interval.
"""

NU_BOUND = 10.0
r"""Largest vol of vol :math:`\nu` that :func:`fit_sabr` tries, per square-root year."""

_RHO_STARTS = (-0.6, 0.0, 0.6)
_NU_STARTS = (0.2, 0.6, 1.5)
_MIN_QUOTES = 3
_ROOT_IMAG_TOLERANCE = 1e-10
_NEWTON_STEPS = 3


@dataclass(frozen=True, slots=True, repr=False)
class SABRSmile:
    r"""A SABR fit to one expiry of a chain, with :math:`\beta` fixed.

    Attributes:
        expiry: The expiry.
        time: Year fraction to it, ACT/365 Fixed, as in :class:`~vollum.SVISmile`.
        forward: The forward the smile is centred on.
        discount: The discount factor to the expiry.
        params: The fitted :class:`SABR` parameters.
        n_quotes: Quotes the fit used.
        rmse: Root-mean-square error of the fitted implied volatility against the
            quotes' mid vols, in volatility units (0.01 is one vol point).
        max_error: Largest absolute error, in the same units.
    """

    expiry: np.datetime64
    time: float
    forward: float
    discount: float
    params: SABR
    n_quotes: int
    rmse: float
    max_error: float

    def vol(self, strike: ArrayLike) -> FloatArray:
        """Fitted Black-76 implied volatility at the given strikes."""
        return self.params.vol(self.forward, strike, self.time)

    def total_variance(self, strike: ArrayLike) -> FloatArray:
        r"""Fitted total implied variance :math:`\sigma^2 T` at the given strikes."""
        vol = self.vol(strike)
        return np.asarray(vol * vol * self.time, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """The fit as plain Python types, ready for JSON."""
        return {
            "expiry": iso(self.expiry),
            "time": self.time,
            "forward": self.forward,
            "discount": self.discount,
            "params": self.params.to_dict(),
            "n_quotes": self.n_quotes,
            "rmse": self.rmse,
            "max_error": self.max_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SABRSmile:
        """Rebuild a fit from :meth:`to_dict` output."""
        return cls(
            expiry=as_datetime(data["expiry"]),
            time=float(data["time"]),
            forward=float(data["forward"]),
            discount=float(data["discount"]),
            params=SABR.from_dict(data["params"]),
            n_quotes=int(data["n_quotes"]),
            rmse=float(data["rmse"]),
            max_error=float(data["max_error"]),
        )

    def __repr__(self) -> str:
        p = self.params
        return (
            f"SABRSmile({iso(self.expiry)}, alpha={p.alpha:.6g}, beta={p.beta:.6g}, "
            f"rho={p.rho:.6g}, nu={p.nu:.6g}; {self.n_quotes} quotes, rmse {self.rmse:.3g})"
        )


def fit_sabr(
    vols: ImpliedVols,
    expiry: DateLike | None = None,
    *,
    beta: float,
    weights: ArrayLike | WeightPreset | None = None,
    formula: Literal["hagan"] = "hagan",
) -> SABRSmile:
    r"""Fit :math:`\alpha`, :math:`\rho` and :math:`\nu` to one expiry with :math:`\beta` fixed.

    Desks choose :math:`\beta` by convention (0.5 and 1 are common) because one expiry
    barely tells it apart from :math:`\rho`. The fit then follows West (2005):

    1. The at-the-money vol :math:`\sigma_{\text{ATM}}` is the mid vol of the quote at the
       forward, or, when no strike sits exactly there, the mid vol interpolated linearly
       in log-moneyness :math:`\ln(K/F)` between the nearest quotes on either side.
    2. For any :math:`\rho` and :math:`\nu`, :math:`\alpha` is the smallest positive real
       root of Hagan et al.'s (2002) at-the-money formula written as a cubic,

       .. math::

           \frac{(1-\beta)^2 T}{24 F^{2-2\beta}}\,\alpha^3
           + \frac{\rho\beta\nu T}{4 F^{1-\beta}}\,\alpha^2
           + \left(1 + \frac{2 - 3\rho^2}{24}\nu^2 T\right)\alpha
           - \sigma_{\text{ATM}} F^{1-\beta} = 0,

       so the fitted smile passes through :math:`\sigma_{\text{ATM}}` exactly
       (:func:`~vollum.sabr.alpha_from_atm`). If the cubic
       has no positive real root, :math:`\alpha` is the bounded one-dimensional solve that
       brings the at-the-money vol closest to the quote.
    3. :math:`\rho \in [-0.999, 0.999]` (:data:`~vollum.sabr.RHO_BOUND`) and
       :math:`\nu \in [0, 10]` (:data:`~vollum.sabr.NU_BOUND`) minimize the weighted sum of squared
       implied-volatility errors :math:`\sum_i w_i (\sigma_{\text{SABR}}(K_i) - \sigma_i)^2`
       by :func:`scipy.optimize.least_squares` on those bounds, started from a small grid
       of nine points; the best result is kept.

    Args:
        vols: Implied vols from :func:`vollum.implied_vol`. Quotes with no mid vol are
            left out.
        expiry: Which expiry to fit. May be left out when ``vols`` has only one.
        beta: The backbone exponent :math:`\beta \in [0, 1]`, held fixed.
        weights: Relative importance of each quote, aligned with ``vols`` (one entry per
            quote across all expiries), or one of the presets ``"equal"``, ``"vega"`` or
            ``"spread"`` from :func:`~vollum.quote_weights`. ``None`` (the default)
            weights all quotes equally in implied volatility. A quote whose weight is
            ``NaN``, zero or infinite is left out of the fit. The at-the-money quote is
            matched exactly whatever the weights.
        formula: The implied-volatility formula. Only ``"hagan"``, Hagan et al.'s (2002)
            expansion as in :meth:`SABR.vol`, for now.

    Returns:
        A :class:`SABRSmile` whose ``rmse`` and ``max_error`` are in volatility units
        (0.01 is one vol point).

    Raises:
        ValueError: if ``beta`` is outside [0, 1], the formula is unknown, the expiry is
            missing, ambiguous or not after the valuation time, fewer than three quotes
            are usable, the quotes do not straddle the forward, or the weights do not
            line up with ``vols``.

    References:
        Hagan, P. S., Kumar, D., Lesniewski, A. S., and Woodward, D. E. (2002). Managing
        smile risk. *Wilmott Magazine*, 2002(9), 84–108. https://wilmott.com/?p=3482

        West, G. (2005). Calibration of the SABR model in illiquid markets. *Applied
        Mathematical Finance*, 12(4), 371–385. https://doi.org/10.1080/13504860500148672

    Examples:
        >>> import numpy as np
        >>> import vollum as vl
        >>> true = vl.SABR(alpha=0.2, beta=0.5, rho=-0.3, nu=0.6)
        >>> strikes = 100.0 * np.exp(np.linspace(-0.4, 0.3, 15))
        >>> prices = vl.black76_price(100.0, strikes, 1.0, true.vol(100.0, strikes, 1.0))
        >>> chain = vl.OptionChain.from_arrays(
        ...     valuation="2027-01-04",
        ...     expiry="2028-01-04",
        ...     strike=strikes,
        ...     kind="call",
        ...     bid=prices,
        ...     ask=prices,
        ... )
        >>> curve = vl.ForwardCurve(
        ...     valuation="2027-01-04",
        ...     expiry=["2028-01-04"],
        ...     forward=[100.0],
        ...     discount=[1.0],
        ...     pairs=[0],
        ... )
        >>> vols = vl.implied_vol(chain, curve, quotes="all")
        >>> smile = vl.fit_sabr(vols, beta=0.5)
        >>> round(smile.params.rho, 6), round(smile.params.nu, 6)
        (-0.3, 0.6)
    """
    beta = float(beta)
    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"beta must be between 0 and 1; got {beta}.")
    if formula != "hagan":
        raise ValueError(f"Unknown SABR formula {formula!r}; use 'hagan'.")
    if expiry is None:
        if vols.expiries.size != 1:
            shown = ", ".join(iso(e) for e in vols.expiries) or "none"
            raise ValueError(f"Say which expiry to fit; these vols have {shown}.")
        when = vols.expiries[0]
    else:
        when = as_datetime(expiry)
    if isinstance(weights, str):
        user: FloatArray | None = quote_weights(vols, cast("WeightPreset", weights))
    elif weights is None:
        user = None
    else:
        user = as_float_array(weights)
    if user is not None and user.shape != (len(vols),):
        raise ValueError(
            f"weights must have one entry per quote in vols, {len(vols)}; got {user.shape}."
        )
    one = vols.select(when)
    t = float(one.time[0])
    if t <= 0.0:
        raise ValueError(f"The expiry {iso(when)} is not after the valuation time.")
    forward = float(one.forward[0])
    k = one.log_moneyness
    sigma = one.vol
    usable = np.isfinite(k) & np.isfinite(sigma) & (sigma > 0.0)
    weight = np.ones(len(one)) if user is None else user[vols.expiry == when]
    usable &= np.isfinite(weight) & (weight > 0.0)
    n = int(np.count_nonzero(usable))
    if n < _MIN_QUOTES:
        raise ValueError(
            f"SABR needs at least {_MIN_QUOTES} quotes with a vol on {iso(when)}; got {n}."
        )
    atm = _atm_vol(k[usable], sigma[usable])
    params = _fit(
        one.strike[usable],
        sigma[usable],
        weight[usable] / float(np.mean(weight[usable])),
        forward,
        t,
        beta,
        atm,
    )
    error = params.vol(forward, one.strike[usable], t) - sigma[usable]
    return SABRSmile(
        expiry=when,
        time=t,
        forward=forward,
        discount=float(one.discount[0]),
        params=params,
        n_quotes=n,
        rmse=float(np.sqrt(np.mean(error * error))),
        max_error=float(np.max(np.abs(error))),
    )


def _atm_vol(k: FloatArray, sigma: FloatArray) -> float:
    """Mid vol at the forward, interpolated linearly in log-moneyness if need be."""
    at = k == 0.0
    if np.any(at):
        return float(np.mean(sigma[at]))
    below, above = k < 0.0, k > 0.0
    if not (np.any(below) and np.any(above)):
        raise ValueError(
            "The quotes must have strikes on both sides of the forward to find the "
            "at-the-money vol."
        )
    k_lo = float(np.max(k[below]))
    k_hi = float(np.min(k[above]))
    s_lo = float(np.mean(sigma[k == k_lo]))
    s_hi = float(np.mean(sigma[k == k_hi]))
    return s_lo + (s_hi - s_lo) * (0.0 - k_lo) / (k_hi - k_lo)


def _atm_coefficients(
    forward: float, t: float, beta: float, rho: float, nu: float
) -> tuple[float, float, float, float]:
    """Coefficients of the at-the-money formula as a cubic in alpha, times F^(1-beta)."""
    fb = forward ** (1.0 - beta)
    return (
        (1.0 - beta) ** 2 * t / (24.0 * fb * fb),
        rho * beta * nu * t / (4.0 * fb),
        1.0 + (2.0 - 3.0 * rho * rho) * nu * nu * t / 24.0,
        fb,
    )


def alpha_from_atm(
    atm_vol: float, forward: float, time: float, beta: float, rho: float, nu: float
) -> float:
    r""":math:`\alpha` that gives the at-the-money vol ``atm_vol`` for the other parameters.

    The smallest positive real root of the cubic in :func:`fit_sabr`, polished by Newton
    steps, or, where the cubic has none, the :math:`\alpha` that brings Hagan et al.'s
    (2002) at-the-money vol closest to ``atm_vol``.

    Args:
        atm_vol: The at-the-money Black-76 vol to match, above zero.
        forward: The forward, above zero.
        time: Time to expiry in years, zero or more.
        beta: The backbone exponent in [0, 1].
        rho: The correlation in (-1, 1).
        nu: The vol of vol, zero or more.

    Returns:
        :math:`\alpha > 0`.

    Examples:
        >>> from vollum.sabr import SABR, alpha_from_atm
        >>> alpha = alpha_from_atm(0.2, 100.0, 2.0, 0.5, -0.4, 0.8)
        >>> round(float(SABR(alpha, 0.5, -0.4, 0.8).vol(100.0, 100.0, 2.0)), 14)
        0.2
    """
    a3, a2, a1, fb = _atm_coefficients(forward, time, beta, rho, nu)
    target = atm_vol * fb
    coefficients = np.array([a3, a2, a1, -target])
    while coefficients.size > 2 and coefficients[0] == 0.0:
        coefficients = coefficients[1:]
    roots = np.roots(coefficients)
    real = roots.real[np.abs(roots.imag) <= _ROOT_IMAG_TOLERANCE * np.abs(roots)]
    positive = real[real > 0.0]
    if positive.size:
        alpha = float(np.min(positive))
        for _ in range(_NEWTON_STEPS):
            value = ((a3 * alpha + a2) * alpha + a1) * alpha - target
            slope = (3.0 * a3 * alpha + 2.0 * a2) * alpha + a1
            if slope == 0.0:
                break
            alpha -= value / slope
        if alpha > 0.0:
            return alpha

    def miss(alpha: float) -> float:
        return (((a3 * alpha + a2) * alpha + a1) * alpha - target) ** 2

    found = minimize_scalar(
        miss, bounds=(1e-8 * target, 10.0 * target), method="bounded", options={"xatol": 1e-14}
    )
    return float(found.x)


def _fit(
    strike: FloatArray,
    sigma: FloatArray,
    weight: FloatArray,
    forward: float,
    t: float,
    beta: float,
    atm: float,
) -> SABR:
    """Least squares over (rho, nu) with alpha from the at-the-money cubic."""
    sw = np.sqrt(weight)

    def model(x: FloatArray) -> SABR:
        rho, nu = float(x[0]), float(x[1])
        return SABR(alpha_from_atm(atm, forward, t, beta, rho, nu), beta, rho, nu)

    def residuals(x: FloatArray) -> FloatArray:
        return np.asarray(sw * (model(x).vol(forward, strike, t) - sigma), dtype=np.float64)

    best: tuple[float, FloatArray] | None = None
    for rho0 in _RHO_STARTS:
        for nu0 in _NU_STARTS:
            found = least_squares(
                residuals,
                np.array([rho0, nu0]),
                bounds=([-RHO_BOUND, 0.0], [RHO_BOUND, NU_BOUND]),
                method="trf",
                xtol=1e-15,
                ftol=1e-15,
                gtol=1e-15,
                max_nfev=2_000,
            )
            cost = float(found.cost)
            if best is None or cost < best[0]:
                best = (cost, np.asarray(found.x, dtype=np.float64))
    if best is None:  # pragma: no cover (the grid of starts is never empty)
        raise RuntimeError("no starting point")
    return model(best[1])
