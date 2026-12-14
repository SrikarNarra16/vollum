"""Dates, times and year fractions.

Vollum measures time to expiry as ACT/365 Fixed: the number of days (to the second)
between the valuation time and the expiry, divided by 365. Dates without a time of day
are read as midnight. Times with a time zone are converted to UTC and the zone is
dropped, so every date in Vollum is a naive ``datetime64[s]`` in UTC.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import numpy.typing as npt

from vollum._typing import ArrayLike, FloatArray  # noqa: TC001 (aliases used at runtime)

type DatetimeArray = npt.NDArray[np.datetime64]
"""A NumPy array of ``datetime64[s]``."""

type DateLike = str | dt.date | np.datetime64
"""An ISO 8601 string such as ``"2027-03-19"``, a :class:`datetime.date` or
:class:`datetime.datetime` (pandas ``Timestamp`` included), or a ``numpy.datetime64``."""

SECONDS_PER_YEAR = 365.0 * 86_400.0
"""Seconds in an ACT/365 Fixed year."""

_UNIT = "datetime64[s]"


def as_datetime(value: DateLike) -> np.datetime64:
    """Return ``value`` as a ``datetime64[s]`` scalar.

    Raises:
        TypeError: if ``value`` is not a date or a time.
        ValueError: if it is a string that is not an ISO 8601 date, or NaT.
    """
    if isinstance(value, dt.datetime) and value.tzinfo is not None:
        value = value.astimezone(dt.UTC).replace(tzinfo=None)
    given: object = value  # the annotation is a promise callers may not keep
    if isinstance(given, bool | int | float | np.number):
        raise TypeError(f"Expected a date or a time, not the number {given!r}.")
    if not isinstance(given, str | dt.date | np.datetime64):
        raise TypeError(f"Expected a date or a time, not {type(given).__name__}.")
    if isinstance(given, np.datetime64) and np.isnat(given):
        raise ValueError("A date is required, not NaT.")
    try:
        out = np.datetime64(value, "s")
    except ValueError as exc:
        raise ValueError(f"Cannot read {value!r} as a date; use ISO 8601, 2027-03-19.") from exc
    if np.isnat(out):
        raise ValueError("A date is required, not NaT.")
    return out


def as_datetime_array(values: ArrayLike | DateLike) -> DatetimeArray:
    """Return ``values`` as a one-dimensional ``datetime64[s]`` array.

    Accepts ``datetime64`` arrays of any unit, ISO 8601 strings and Python dates or
    times, with or without a time zone. Missing values become NaT.

    Raises:
        TypeError: if the values are numbers rather than dates.
    """
    arr = np.asarray(values, dtype=None if _is_array_like(values) else object)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.dtype.kind == "M":
        return arr.astype(_UNIT).ravel()
    if arr.dtype.kind in {"U", "S"}:
        return arr.astype(_UNIT).ravel()
    if arr.dtype.kind == "O":
        flat = arr.ravel()
        out = np.empty(flat.shape, dtype=_UNIT)
        for i, v in enumerate(flat):
            out[i] = np.datetime64("NaT", "s") if _is_missing(v) else as_datetime(v)
        return out
    raise TypeError(
        f"Expected dates or times, not an array of {arr.dtype}. Year fractions are worked "
        "out from dates, so pass the expiry dates themselves."
    )


def year_fraction(start: np.datetime64, end: DatetimeArray) -> FloatArray:
    """ACT/365 Fixed year fractions from ``start`` to each entry of ``end``."""
    seconds = (end - start) / np.timedelta64(1, "s")
    return np.asarray(seconds, dtype=np.float64) / SECONDS_PER_YEAR


def iso(value: np.datetime64) -> str:
    """Format a date as ``2027-03-19``, or with its time when it has one."""
    if value == value.astype("datetime64[D]"):
        return str(value.astype("datetime64[D]"))
    return str(value)


def _is_array_like(values: object) -> bool:
    return not isinstance(values, dt.date)  # NumPy cannot hold a date as a datetime64


def _is_missing(value: object) -> bool:
    # None, NaN, NaT and pandas' NaT are the missing values a data frame can hold; the
    # last three are the values that are not equal to themselves.
    return value is None or bool(value != value)  # noqa: PLR0124
