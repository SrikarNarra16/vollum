r"""Option chains: quotes in, bad quotes out, and a record of what was removed.

An :class:`OptionChain` is one snapshot of European option quotes on one underlying:
an expiry, a strike, a kind (call or put), a bid and an ask for every quote, and the
valuation time they were taken at. It is built from any data frame that Narwhals
supports (pandas, Polars and PyArrow among them) or from plain arrays, and everything
downstream works on its NumPy arrays.

:meth:`OptionChain.clean` removes the quotes that would mislead a fit, and keeps a
:class:`CleaningReport` that says which ones went and why. Nothing is removed silently.

Examples:
    >>> import vollum as vl
    >>> chain = vl.OptionChain.from_arrays(
    ...     valuation="2027-01-15",
    ...     expiry=["2027-03-19"] * 4,
    ...     strike=[4800.0, 4800.0, 4900.0, 4900.0],
    ...     kind=["call", "put", "call", "put"],
    ...     bid=[180.0, 150.0, 0.0, 215.0],
    ...     ask=[184.0, 154.0, 128.0, 210.0],
    ... )
    >>> clean = chain.clean()
    >>> print(clean.report)
    Kept 2 of 4 quotes. Dropped 2:
      1 crossed (bid above ask)
      1 zero bid
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal

import narwhals as nw
import numpy as np
import numpy.typing as npt

from vollum._dates import (
    DateLike,
    DatetimeArray,
    as_datetime,
    as_datetime_array,
    iso,
    year_fraction,
)
from vollum._typing import (
    ArrayLike,
    BoolArray,
    FloatArray,
    IntArray,
    OptionKind,
    as_float_array,
    option_sign,
    read_only,
)

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping

    from narwhals.typing import IntoDataFrame

__all__ = ["REASONS", "Backend", "CleaningReport", "OptionChain", "Reason"]

type Backend = Literal["pandas", "polars", "pyarrow"]
"""The data frame libraries :meth:`OptionChain.to_frame` can return."""

type Reason = Literal["invalid", "expired", "crossed", "zero_bid", "stale", "duplicate"]

REASONS: Final[tuple[Reason, ...]] = (
    "invalid",
    "expired",
    "crossed",
    "zero_bid",
    "stale",
    "duplicate",
)
"""Why :meth:`OptionChain.clean` drops a quote, in the order the checks are applied.

A quote that fails several checks is reported under the first:

- ``"invalid"``: a missing or non-finite strike, ask or expiry, a strike or ask that is
  not positive, or a negative bid.
- ``"expired"``: the expiry is at or before the valuation time.
- ``"crossed"``: the bid is above the ask. A locked quote, bid equal to ask, is kept.
- ``"zero_bid"``: the bid is zero or missing. Nobody will buy the option, so its ask
  is an upper bound and its mid is not a price.
- ``"stale"``: the quote was last updated more than ``max_age`` before the newest
  quote in the chain, or has no update time. Checked only when ``max_age`` is given.
- ``"duplicate"``: a second quote for the same expiry, strike and kind. The first is
  kept.
"""

_REASON_TEXT: Final[dict[Reason, str]] = {
    "invalid": "invalid (missing, non-finite or non-positive values)",
    "expired": "expired",
    "crossed": "crossed (bid above ask)",
    "zero_bid": "zero bid",
    "stale": "stale",
    "duplicate": "duplicate",
}

_COLUMNS: Final = ("expiry", "strike", "kind", "bid", "ask", "updated")
_REQUIRED: Final = ("expiry", "strike", "kind", "bid", "ask")


@dataclass(frozen=True, slots=True, repr=False)
class CleaningReport:
    """What :meth:`OptionChain.clean` removed from a chain, and why.

    Attributes:
        n_quotes: Quotes in the chain before cleaning.
        rows: Row of each dropped quote in the data the chain was built from, in
            ascending order.
        reasons (numpy.ndarray): Why each quote in ``rows`` was dropped, one of
            :data:`REASONS`.
    """

    n_quotes: int
    rows: IntArray
    reasons: npt.NDArray[np.str_]

    def __post_init__(self) -> None:
        object.__setattr__(self, "rows", read_only(np.asarray(self.rows, dtype=np.int64)))
        object.__setattr__(self, "reasons", read_only(np.asarray(self.reasons, dtype=str)))
        if self.rows.shape != self.reasons.shape or self.rows.ndim != 1:
            raise ValueError("rows and reasons need one entry per dropped quote.")
        unknown = sorted(set(self.reasons.tolist()) - set(REASONS))
        if unknown:
            raise ValueError(
                f"Unknown reason {', '.join(map(repr, unknown))}; the reasons are "
                f"{', '.join(REASONS)}."
            )

    @property
    def n_dropped(self) -> int:
        """Number of quotes dropped."""
        return int(self.rows.size)

    @property
    def n_kept(self) -> int:
        """Number of quotes kept."""
        return self.n_quotes - self.n_dropped

    @property
    def counts(self) -> dict[Reason, int]:
        """Number of quotes dropped for each reason, in the order of :data:`REASONS`."""
        return {reason: int(np.count_nonzero(self.reasons == reason)) for reason in REASONS}

    def dropped(self, reason: Reason) -> IntArray:
        """Rows dropped for one reason.

        Examples:
            >>> report = CleaningReport(10, [2, 5, 7], ["crossed", "zero_bid", "crossed"])
            >>> report.dropped("crossed")
            array([2, 7])
        """
        if reason not in REASONS:
            raise ValueError(f"reason must be one of {', '.join(REASONS)}; got {reason!r}.")
        return np.asarray(self.rows[self.reasons == reason], dtype=np.int64)

    def to_dict(self) -> dict[str, Any]:
        """The report as plain Python types, ready for JSON."""
        return {
            "n_quotes": self.n_quotes,
            "n_kept": self.n_kept,
            "counts": dict(self.counts),
            "rows": self.rows.tolist(),
            "reasons": self.reasons.tolist(),
        }

    def __str__(self) -> str:
        head = f"Kept {self.n_kept:,} of {self.n_quotes:,} quotes."
        if self.n_dropped == 0:
            return head + " Dropped none."
        counts = [(n, reason) for reason, n in self.counts.items() if n]
        width = len(f"{max(n for n, _ in counts):,}")
        lines = [f"  {n:>{width},} {_REASON_TEXT[reason]}" for n, reason in counts]
        return "\n".join([f"{head} Dropped {self.n_dropped:,}:", *lines])

    def __repr__(self) -> str:
        return f"CleaningReport(n_quotes={self.n_quotes}, n_dropped={self.n_dropped})"


@dataclass(frozen=True, slots=True, repr=False)
class OptionChain:
    """A snapshot of European option quotes on one underlying.

    Build one with :meth:`from_frame` or :meth:`from_arrays`. The attributes are
    one-dimensional NumPy arrays of equal length, one entry per quote, and are read-only.

    Attributes:
        valuation: When the quotes were taken.
        expiry: Expiry of each option, as ``datetime64[s]``.
        strike: Strikes.
        kind: ``+1.0`` for a call, ``-1.0`` for a put, as the pricing functions accept.
        bid: Bid prices. NaN where there is no bid.
        ask: Ask prices.
        updated: When each quote last changed, or ``None`` if the data had no such
            column.
        row: Position of each quote in the data the chain was built from, so results
            can be matched back to it after cleaning.
        report: What :meth:`clean` removed, or ``None`` if the chain has not been
            cleaned.
    """

    valuation: np.datetime64
    expiry: DatetimeArray
    strike: FloatArray
    kind: FloatArray
    bid: FloatArray
    ask: FloatArray
    updated: DatetimeArray | None = None
    row: IntArray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    report: CleaningReport | None = None

    def __post_init__(self) -> None:
        n = np.shape(self.strike)[0] if np.ndim(self.strike) == 1 else -1
        arrays: dict[str, npt.NDArray[Any]] = {
            "expiry": np.asarray(self.expiry, dtype="datetime64[s]"),
            "strike": np.asarray(self.strike, dtype=np.float64),
            "kind": np.asarray(self.kind, dtype=np.float64),
            "bid": np.asarray(self.bid, dtype=np.float64),
            "ask": np.asarray(self.ask, dtype=np.float64),
        }
        if self.updated is not None:
            arrays["updated"] = np.asarray(self.updated, dtype="datetime64[s]")
        row = np.asarray(self.row, dtype=np.int64)
        arrays["row"] = np.arange(n, dtype=np.int64) if row.size == 0 and n > 0 else row
        for name, arr in arrays.items():
            if arr.ndim != 1 or arr.shape[0] != n:
                raise ValueError(
                    f"Every column must be one-dimensional with one entry per quote; "
                    f"{name} has shape {arr.shape}, strike has {np.shape(self.strike)}."
                )
            object.__setattr__(self, name, read_only(arr))
        if not np.all(np.abs(arrays["kind"]) == 1.0):
            raise ValueError("kind must be +1 (call) or -1 (put).")
        object.__setattr__(self, "valuation", as_datetime(self.valuation))

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_arrays(
        cls,
        *,
        valuation: DateLike,
        expiry: ArrayLike,
        strike: ArrayLike,
        kind: OptionKind,
        bid: ArrayLike,
        ask: ArrayLike,
        updated: ArrayLike | None = None,
    ) -> OptionChain:
        """Build a chain from arrays, lists or scalars that broadcast together.

        Args:
            valuation: When the quotes were taken.
            expiry: Expiry dates (or times). See :data:`vollum._dates.DateLike`.
            strike: Strikes.
            kind: ``"call"`` or ``"put"`` (or ``"c"``, ``"p"``, in any case), or
                ``+1`` and ``-1``.
            bid: Bids. NaN for no bid.
            ask: Asks.
            updated: When each quote last changed. Optional.

        Returns:
            A new chain. The inputs are copied.
        """
        columns = np.broadcast_arrays(
            as_datetime_array(expiry).reshape(np.shape(expiry)),
            as_float_array(strike),
            option_sign(kind),
            as_float_array(bid),
            as_float_array(ask),
        )
        exp_b, strike_b, kind_b, bid_b, ask_b = (np.array(c).ravel() for c in columns)
        upd = None
        if updated is not None:
            upd_arr = as_datetime_array(updated).reshape(np.shape(updated))
            upd = np.array(np.broadcast_to(upd_arr, columns[0].shape)).ravel()
        return cls(
            valuation=as_datetime(valuation),
            expiry=exp_b,
            strike=strike_b,
            kind=kind_b,
            bid=bid_b,
            ask=ask_b,
            updated=upd,
        )

    @classmethod
    def from_frame(
        cls,
        frame: IntoDataFrame,
        *,
        valuation: DateLike,
        columns: Mapping[str, str] | None = None,
    ) -> OptionChain:
        """Build a chain from a pandas, Polars or PyArrow table.

        Any eager frame that `Narwhals <https://narwhals-dev.github.io/narwhals/>`_
        supports works.

        Args:
            frame: The quotes, one row per option.
            valuation: When the quotes were taken.
            columns: Column names, if they differ from the defaults ``expiry``,
                ``strike``, ``kind``, ``bid``, ``ask`` and ``updated``. For example
                ``{"expiry": "expiration", "kind": "option_type"}``. The ``updated``
                column is optional.

        Returns:
            A new chain. ``row`` holds each quote's position in ``frame``.

        Raises:
            KeyError: if a required column is missing.

        Examples:
            >>> import pandas as pd
            >>> import vollum as vl
            >>> df = pd.DataFrame(
            ...     {
            ...         "expiration": pd.to_datetime(["2027-03-19", "2027-03-19"]),
            ...         "strike": [4800.0, 4800.0],
            ...         "type": ["C", "P"],
            ...         "bid": [180.0, 150.0],
            ...         "ask": [184.0, 154.0],
            ...     }
            ... )
            >>> chain = vl.OptionChain.from_frame(
            ...     df, valuation="2027-01-15", columns={"expiry": "expiration", "kind": "type"}
            ... )
            >>> chain
            OptionChain(2 quotes, 1 expiry on 2027-03-19, valuation 2027-01-15)
        """
        names = {name: name for name in _COLUMNS}
        if columns is not None:
            unknown = sorted(set(columns) - set(_COLUMNS))
            if unknown:
                raise ValueError(
                    f"columns maps unknown field(s) {', '.join(map(repr, unknown))}; "
                    f"the fields are {', '.join(_COLUMNS)}."
                )
            names.update(columns)
        df = nw.from_native(frame, eager_only=True)
        missing = [names[c] for c in _REQUIRED if names[c] not in df.columns]
        if missing:
            raise KeyError(
                f"The frame has no column {', '.join(map(repr, missing))}. Pass "
                f"columns={{...}} to name the columns it has: {', '.join(df.columns)}."
            )
        has_updated = names["updated"] in df.columns

        def numbers(name: str) -> FloatArray:
            return np.asarray(df[names[name]].to_numpy(), dtype=np.float64)

        return cls(
            valuation=as_datetime(valuation),
            expiry=_datetime_column(df[names["expiry"]]),
            strike=numbers("strike"),
            kind=option_sign(df[names["kind"]].to_numpy()),
            bid=numbers("bid"),
            ask=numbers("ask"),
            updated=_datetime_column(df[names["updated"]]) if has_updated else None,
        )

    def to_frame(self, backend: Backend = "pandas") -> Any:  # noqa: ANN401 (the backend's frame)
        """The chain as a pandas, Polars or PyArrow data frame.

        Columns are ``expiry``, ``strike``, ``kind`` (``"call"`` or ``"put"``), ``bid``,
        ``ask``, ``updated`` if the chain has it, and ``row``.
        """
        data: dict[str, npt.NDArray[Any]] = {
            "expiry": _frame_dates(self.expiry),
            "strike": self.strike,
            "kind": np.where(self.kind > 0.0, "call", "put"),
            "bid": self.bid,
            "ask": self.ask,
        }
        if self.updated is not None:
            data["updated"] = _frame_dates(self.updated)
        data["row"] = self.row
        return nw.from_dict(data, backend=backend).to_native()

    # ------------------------------------------------------------------ views

    def __len__(self) -> int:
        return int(self.strike.size)

    @property
    def time(self) -> FloatArray:
        """Year fraction to each expiry, ACT/365 Fixed."""
        return year_fraction(self.valuation, self.expiry)

    @property
    def mid(self) -> FloatArray:
        """Mid prices, ``(bid + ask) / 2``."""
        return 0.5 * (self.bid + self.ask)

    @property
    def spread(self) -> FloatArray:
        """Bid–ask spreads, ``ask - bid``."""
        return self.ask - self.bid

    @property
    def expiries(self) -> DatetimeArray:
        """The distinct expiries, earliest first."""
        return np.unique(self.expiry[~np.isnat(self.expiry)])

    def select(self, expiry: DateLike) -> OptionChain:
        """The quotes for one expiry.

        Raises:
            ValueError: if no quote has that expiry.
        """
        when = as_datetime(expiry)
        mask = self.expiry == when
        if not np.any(mask):
            raise ValueError(
                f"No quote expires on {iso(when)}. The expiries are {_list_dates(self.expiries)}."
            )
        return self._take(mask)

    def _take(self, index: BoolArray | IntArray) -> OptionChain:
        return OptionChain(
            valuation=self.valuation,
            expiry=self.expiry[index],
            strike=self.strike[index],
            kind=self.kind[index],
            bid=self.bid[index],
            ask=self.ask[index],
            updated=None if self.updated is None else self.updated[index],
            row=self.row[index],
            report=self.report,
        )

    def __repr__(self) -> str:
        exp = self.expiries
        if exp.size == 0:
            span = "no expiries"
        elif exp.size == 1:
            span = f"1 expiry on {iso(exp[0])}"
        else:
            span = f"{exp.size} expiries from {iso(exp[0])} to {iso(exp[-1])}"
        n = len(self)
        noun = "quote" if n == 1 else "quotes"
        return f"OptionChain({n:,} {noun}, {span}, valuation {iso(self.valuation)})"

    # ------------------------------------------------------------------ cleaning

    def clean(self, *, max_age: dt.timedelta | np.timedelta64 | None = None) -> OptionChain:
        """Drop quotes that would mislead a fit, and record which went and why.

        The checks, and the order they are applied in, are listed under
        :data:`REASONS`. Cleaning a cleaned chain again adds to the same report, so the
        report always describes the chain as it was built.

        Args:
            max_age: Drop quotes last updated more than this long before the newest
                quote in the chain, and quotes with no update time. Needs an
                ``updated`` column. ``None`` (the default) keeps quotes of any age,
                since what counts as stale depends on the market.

        Returns:
            A new chain with the remaining quotes, in their original order, and its
            :attr:`report`.

        Raises:
            ValueError: if ``max_age`` is given but the chain has no update times, or
                is negative.
        """
        reason_code = self._reason_codes(max_age)
        kept = reason_code < 0
        dropped_rows = self.row[~kept]
        dropped_reasons = np.asarray(REASONS)[reason_code[~kept]]
        n_quotes = len(self)
        if self.report is not None:
            n_quotes = self.report.n_quotes
            dropped_rows = np.concatenate([self.report.rows, dropped_rows])
            dropped_reasons = np.concatenate([self.report.reasons, dropped_reasons])
        order = np.argsort(dropped_rows, kind="stable")
        report = CleaningReport(n_quotes, dropped_rows[order], dropped_reasons[order])
        out = self._take(kept)
        object.__setattr__(out, "report", report)
        return out

    def _reason_codes(self, max_age: dt.timedelta | np.timedelta64 | None) -> IntArray:
        """Index into :data:`REASONS` of the first check each quote fails, or -1."""
        k, bid, ask = self.strike, self.bid, self.ask
        with np.errstate(invalid="ignore"):
            invalid = (
                ~np.isfinite(k)
                | ~np.isfinite(ask)
                | np.isnat(self.expiry)
                | (k <= 0.0)
                | (ask <= 0.0)
                | (bid < 0.0)
                | np.isinf(bid)
            )
            expired = self.expiry <= self.valuation
            crossed = bid > ask
            zero_bid = ~(bid > 0.0)
        stale = np.zeros(len(self), dtype=bool)
        if max_age is not None:
            if self.updated is None:
                raise ValueError(
                    "max_age needs the time each quote was updated, and this chain has "
                    "none. Build it with an 'updated' column, or leave max_age out."
                )
            age_limit = np.timedelta64(max_age).astype("timedelta64[s]")
            if age_limit < np.timedelta64(0, "s"):
                raise ValueError("max_age must not be negative.")
            known = ~np.isnat(self.updated)
            newest = self.updated[known].max() if np.any(known) else None
            stale = ~known if newest is None else ~known | (newest - self.updated > age_limit)
        code = np.select(
            [invalid, expired, crossed, zero_bid, stale],
            [0, 1, 2, 3, 4],
            default=-1,
        )
        code[_later_duplicates(self, code < 0)] = 5
        return code


# ---------------------------------------------------------------------- helpers


def _later_duplicates(chain: OptionChain, candidates: BoolArray) -> BoolArray:
    """Candidates that repeat the expiry, strike and kind of an earlier candidate."""
    idx = np.flatnonzero(candidates)
    out = np.zeros(len(chain), dtype=bool)
    if idx.size < 2:
        return out
    exp = chain.expiry[idx].astype(np.int64)
    k, kind = chain.strike[idx], chain.kind[idx]
    order = np.lexsort((idx, kind, k, exp))
    same = (
        (exp[order][1:] == exp[order][:-1])
        & (k[order][1:] == k[order][:-1])
        & (kind[order][1:] == kind[order][:-1])
    )
    out[idx[order][1:][same]] = True
    return out


def _datetime_column(series: nw.Series[Any]) -> DatetimeArray:
    dtype = series.dtype
    if isinstance(dtype, nw.Datetime) and dtype.time_zone is not None:
        series = series.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
    return as_datetime_array(series.to_numpy())


def _frame_dates(dates: DatetimeArray) -> DatetimeArray:
    # Microseconds: the finest unit that pandas, Polars and PyArrow all accept.
    return dates.astype("datetime64[us]")


def _list_dates(dates: DatetimeArray, limit: int = 6) -> str:
    shown = [iso(d) for d in dates[:limit]]
    if dates.size > limit:
        shown.append(f"and {dates.size - limit} more")
    return ", ".join(shown) if shown else "none"
