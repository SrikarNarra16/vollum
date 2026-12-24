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

References:
    Hagan, P. S., Kumar, D., Lesniewski, A. S., and Woodward, D. E. (2002). Managing
    smile risk. *Wilmott Magazine*, 2002(9), 84–108. https://wilmott.com/?p=3482

    Obłój, J. (2007). Fine-tune your smile: correction to Hagan et al.
    arXiv:0708.0998. https://arxiv.org/abs/0708.0998
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from vollum._typing import ArrayLike, FloatArray, as_float_array

__all__ = ["SABR"]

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
