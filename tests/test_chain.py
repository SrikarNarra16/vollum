"""Option chains: construction, frames, dates and quote cleaning."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from hypothesis import given
from hypothesis import strategies as st

import vollum as vl
from vollum._dates import as_datetime, as_datetime_array, iso, year_fraction
from vollum.chain import REASONS


def _chain(**overrides: object) -> vl.OptionChain:
    columns: dict[str, object] = {
        "valuation": "2027-01-15",
        "expiry": "2027-03-19",
        "strike": [4800.0, 4900.0, 5000.0, 5100.0],
        "kind": ["call", "put", "c", "P"],
        "bid": [10.0, 12.0, 14.0, 16.0],
        "ask": [11.0, 13.0, 15.0, 17.0],
    }
    columns.update(overrides)
    return vl.OptionChain.from_arrays(**columns)  # type: ignore[arg-type]


# --- Dates -----------------------------------------------------------------------------


def test_dates_are_read_from_strings_dates_and_numpy() -> None:
    want = np.datetime64("2027-03-19T00:00:00", "s")
    assert as_datetime("2027-03-19") == want
    assert as_datetime(dt.date(2027, 3, 19)) == want
    assert as_datetime(dt.datetime(2027, 3, 19)) == want
    assert as_datetime(np.datetime64("2027-03-19T00:00:00.000000123")) == want


def test_aware_times_are_converted_to_utc() -> None:
    est = dt.timezone(dt.timedelta(hours=-5))
    aware = dt.datetime(2027, 3, 19, 15, 0, tzinfo=est)
    assert as_datetime(aware) == np.datetime64("2027-03-19T20:00:00", "s")


@pytest.mark.parametrize("value", [1, 2.5, True, np.float64(3.0)])
def test_numbers_are_not_dates(value: object) -> None:
    with pytest.raises(TypeError, match="not the number"):
        as_datetime(value)  # type: ignore[arg-type]


def test_bad_dates_say_what_is_expected() -> None:
    with pytest.raises(ValueError, match="ISO 8601"):
        as_datetime("19/03/2027")
    with pytest.raises(ValueError, match="NaT"):
        as_datetime(np.datetime64("NaT", "ns"))
    with pytest.raises(TypeError, match="list"):
        as_datetime([2027, 3, 19])  # type: ignore[arg-type]


def test_date_arrays_keep_missing_values_as_nat() -> None:
    out = as_datetime_array(["2027-03-19", None, float("nan"), pd.NaT, dt.date(2027, 6, 18)])
    assert out.dtype == np.dtype("datetime64[s]")
    assert np.isnat(out).tolist() == [False, True, True, True, False]
    nanoseconds = np.array(["2027-03-19"], dtype="datetime64[ns]")
    assert as_datetime_array(nanoseconds).dtype == np.dtype("datetime64[s]")
    assert as_datetime_array(dt.date(2027, 3, 19)).shape == (1,)
    with pytest.raises(TypeError, match="Year fractions"):
        as_datetime_array([1.0, 2.0])


def test_year_fractions_are_act_365_fixed() -> None:
    start = np.datetime64("2027-01-15", "s")
    end = as_datetime_array(["2027-01-15", "2028-01-15", "2027-01-16T12:00"])
    np.testing.assert_allclose(year_fraction(start, end), [0.0, 1.0, 1.5 / 365.0])
    assert iso(start) == "2027-01-15"
    assert iso(np.datetime64("2027-01-15T09:30:00", "s")) == "2027-01-15T09:30:00"


# --- Construction ----------------------------------------------------------------------


def test_from_arrays_broadcasts_scalars() -> None:
    chain = _chain()
    assert len(chain) == 4
    assert chain.kind.tolist() == [1.0, -1.0, 1.0, -1.0]
    assert chain.expiry.dtype == np.dtype("datetime64[s]")
    assert chain.row.tolist() == [0, 1, 2, 3]
    np.testing.assert_array_equal(chain.mid, [10.5, 12.5, 14.5, 16.5])
    np.testing.assert_array_equal(chain.spread, [1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(chain.time, 63.0 / 365.0)
    assert repr(chain) == "OptionChain(4 quotes, 1 expiry on 2027-03-19, valuation 2027-01-15)"


def test_columns_are_read_only() -> None:
    chain = _chain()
    with pytest.raises(ValueError, match="read-only"):
        chain.bid[0] = 0.0
    with pytest.raises(AttributeError):
        chain.bid = np.zeros(4)  # type: ignore[misc]


def test_select_and_expiries() -> None:
    chain = _chain(expiry=["2027-03-19", "2027-06-18", "2027-03-19", "2027-06-18"])
    assert [iso(e) for e in chain.expiries] == ["2027-03-19", "2027-06-18"]
    june = chain.select("2027-06-18")
    assert june.row.tolist() == [1, 3]
    assert "2 expiries from 2027-03-19 to 2027-06-18" in repr(chain)
    with pytest.raises(ValueError, match="2027-03-19, 2027-06-18"):
        chain.select("2027-09-17")


def test_empty_chain_repr() -> None:
    chain = _chain(strike=[], kind=[], bid=[], ask=[], expiry=np.array([], "datetime64[s]"))
    assert len(chain) == 0
    assert repr(chain) == "OptionChain(0 quotes, no expiries, valuation 2027-01-15)"


def test_columns_must_line_up() -> None:
    with pytest.raises(ValueError, match="one entry per quote"):
        vl.OptionChain(
            valuation=np.datetime64("2027-01-15"),
            expiry=np.array(["2027-03-19"], dtype="datetime64[s]"),
            strike=np.array([1.0, 2.0]),
            kind=np.array([1.0, 1.0]),
            bid=np.array([1.0, 1.0]),
            ask=np.array([2.0, 2.0]),
        )
    with pytest.raises(ValueError, match=r"\+1 \(call\) or -1 \(put\)"):
        vl.OptionChain(
            valuation=np.datetime64("2027-01-15"),
            expiry=np.array(["2027-03-19"], dtype="datetime64[s]"),
            strike=np.array([1.0]),
            kind=np.array([0.0]),
            bid=np.array([1.0]),
            ask=np.array([2.0]),
        )
    with pytest.raises(ValueError, match="'call' or 'put'"):
        _chain(kind="straddle")


# --- Frames ----------------------------------------------------------------------------


def _frame_data() -> dict[str, list[object]]:
    return {
        "expiry": [dt.datetime(2027, 3, 19), dt.datetime(2027, 3, 19), dt.datetime(2027, 6, 18)],
        "strike": [4900.0, 4900.0, 5000.0],
        "kind": ["call", "put", "call"],
        "bid": [100.0, 80.0, None],
        "ask": [101.0, 81.0, 150.0],
    }


@pytest.mark.parametrize(
    "make",
    [
        pd.DataFrame,
        pl.DataFrame,
        pa.table,
    ],
    ids=["pandas", "polars", "pyarrow"],
)
def test_from_frame_reads_every_backend(make: object) -> None:
    frame = make(_frame_data())  # type: ignore[operator]
    chain = vl.OptionChain.from_frame(frame, valuation="2027-01-15")
    assert len(chain) == 3
    assert chain.kind.tolist() == [1.0, -1.0, 1.0]
    assert np.isnan(chain.bid[2])
    assert chain.updated is None
    assert [iso(e) for e in chain.expiries] == ["2027-03-19", "2027-06-18"]


@pytest.mark.parametrize("backend", ["pandas", "polars", "pyarrow"])
def test_to_frame_round_trips(backend: vl.chain.Backend) -> None:
    chain = _chain(updated=["2027-01-14T15:59:00", None, "2027-01-14T15:58:00", "2027-01-14"])
    frame = chain.to_frame(backend)
    back = vl.OptionChain.from_frame(frame, valuation=chain.valuation)
    for name in ("expiry", "strike", "kind", "bid", "ask", "updated"):
        np.testing.assert_array_equal(getattr(back, name), getattr(chain, name))


def test_from_frame_renames_columns_and_converts_time_zones() -> None:
    frame = pl.DataFrame(
        {
            "Expiration": [dt.datetime(2027, 3, 19, 21, 0)],
            "K": [4900.0],
            "CP": ["C"],
            "Bid": [1.0],
            "Ask": [2.0],
            "ts": [dt.datetime(2027, 1, 14, 15, 0)],
        }
    ).with_columns(pl.col("ts").dt.replace_time_zone("America/New_York"))
    chain = vl.OptionChain.from_frame(
        frame,
        valuation="2027-01-15",
        columns={
            "expiry": "Expiration",
            "strike": "K",
            "kind": "CP",
            "bid": "Bid",
            "ask": "Ask",
            "updated": "ts",
        },
    )
    assert chain.updated is not None
    assert chain.updated[0] == np.datetime64("2027-01-14T20:00:00", "s")


def test_from_frame_names_missing_columns() -> None:
    frame = pd.DataFrame({"expiry": ["2027-03-19"], "strike": [1.0], "bid": [1.0]})
    with pytest.raises(KeyError, match="'kind', 'ask'"):
        vl.OptionChain.from_frame(frame, valuation="2027-01-15")
    with pytest.raises(ValueError, match="unknown field"):
        vl.OptionChain.from_frame(frame, valuation="2027-01-15", columns={"spot": "S"})


def test_from_frame_reads_string_dates() -> None:
    frame = pd.DataFrame(
        {"expiry": ["2027-03-19"], "strike": [1.0], "kind": ["put"], "bid": [1.0], "ask": [2]}
    )
    chain = vl.OptionChain.from_frame(frame, valuation="2027-01-15")
    assert chain.expiry[0] == np.datetime64("2027-03-19", "s")


# --- Cleaning --------------------------------------------------------------------------


def test_each_reason_is_found() -> None:
    chain = vl.OptionChain.from_arrays(
        valuation="2027-01-15",
        expiry=[
            "2027-03-19",
            "2027-01-15",
            "2027-03-19",
            "2027-03-19",
            "2027-03-19",
            "2027-03-19",
            "2027-03-19",
        ],
        strike=[-1.0, 5000.0, 5000.0, 5100.0, 5200.0, 5300.0, 5300.0],
        kind="call",
        bid=[1.0, 1.0, 3.0, 0.0, 1.0, 1.0, 1.0],
        ask=[2.0, 2.0, 2.0, 1.0, 2.0, 2.0, 2.0],
        updated=["2027-01-14T16:00"] * 4
        + ["2027-01-13T16:00", "2027-01-14T16:00", "2027-01-14T16:00"],
    )
    clean = chain.clean(max_age=dt.timedelta(hours=1))
    report = clean.report
    assert report is not None
    assert report.reasons.tolist() == list(REASONS)
    assert report.rows.tolist() == [0, 1, 2, 3, 4, 6]
    assert clean.row.tolist() == [5]
    assert report.n_quotes == 7
    assert report.n_kept == 1
    assert report.n_dropped == 6
    assert report.counts == dict.fromkeys(REASONS, 1)


def test_first_failed_check_wins() -> None:
    # crossed and zero bid: counted as crossed, because the crossed check comes first.
    chain = _chain(bid=[np.nan, -1.0, 0.0, 16.0], ask=[11.0, 13.0, -1.0, 17.0])
    report = chain.clean().report
    assert report is not None
    assert dict(zip(report.rows.tolist(), report.reasons.tolist(), strict=True)) == {
        0: "zero_bid",
        1: "invalid",
        2: "invalid",
    }


def test_duplicates_keep_the_first_clean_quote() -> None:
    chain = _chain(strike=5000.0, kind="call", bid=[20.0, 10.0, 11.0, 12.0], ask=19.0)
    clean = chain.clean()
    assert clean.row.tolist() == [1]
    assert clean.report is not None
    assert clean.report.counts["duplicate"] == 2
    assert clean.report.counts["crossed"] == 1


def test_cleaning_again_adds_to_the_same_report() -> None:
    chain = _chain(bid=[10.0, 0.0, 14.0, 16.0], updated=["2027-01-14T16:00"] * 3 + ["2027-01-13"])
    once = chain.clean()
    twice = once.clean(max_age=np.timedelta64(1, "h"))
    assert twice.report is not None
    assert twice.report.n_quotes == 4
    assert twice.report.rows.tolist() == [1, 3]
    assert twice.report.reasons.tolist() == ["zero_bid", "stale"]
    assert twice.row.tolist() == [0, 2]
    assert twice.select("2027-03-19").report is twice.report


def test_quotes_with_no_update_time_are_stale() -> None:
    chain = _chain(updated=["2027-01-14T16:00", None, None, None])
    clean = chain.clean(max_age=dt.timedelta(days=1))
    assert clean.row.tolist() == [0]
    every_missing = _chain(updated=[None] * 4).clean(max_age=dt.timedelta(days=1))
    assert len(every_missing) == 0


def test_max_age_needs_update_times() -> None:
    with pytest.raises(ValueError, match="updated"):
        _chain().clean(max_age=dt.timedelta(hours=1))
    with pytest.raises(ValueError, match="negative"):
        _chain(updated="2027-01-14").clean(max_age=dt.timedelta(hours=-1))


def test_report_reads_well() -> None:
    report = vl.CleaningReport(4, [1, 3], ["crossed", "zero_bid"])
    assert str(report) == (
        "Kept 2 of 4 quotes. Dropped 2:\n  1 crossed (bid above ask)\n  1 zero bid"
    )
    assert repr(report) == "CleaningReport(n_quotes=4, n_dropped=2)"
    assert report.to_dict() == {
        "n_quotes": 4,
        "n_kept": 2,
        "counts": {**dict.fromkeys(REASONS, 0), "crossed": 1, "zero_bid": 1},
        "rows": [1, 3],
        "reasons": ["crossed", "zero_bid"],
    }
    assert report.dropped("crossed").tolist() == [1]
    assert str(vl.CleaningReport(3, [], [])) == "Kept 3 of 3 quotes. Dropped none."
    with pytest.raises(ValueError, match="reason must be one of"):
        report.dropped("wide")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown reason"):
        vl.CleaningReport(1, [0], ["wide"])
    with pytest.raises(ValueError, match="one entry per dropped quote"):
        vl.CleaningReport(2, [0, 1], ["crossed"])


quote = st.tuples(
    st.sampled_from(["2027-01-15", "2027-03-19", "2027-06-18"]),
    st.sampled_from([4900.0, 5000.0, -1.0, float("nan")]),
    st.sampled_from(["call", "put"]),
    st.one_of(st.floats(-1.0, 30.0), st.just(float("nan"))),
    st.one_of(st.floats(-1.0, 30.0), st.just(float("inf"))),
)


@given(st.lists(quote, max_size=40))
def test_cleaning_partitions_the_quotes(quotes: list[tuple[str, float, str, float, float]]) -> None:
    columns = list(zip(*quotes, strict=True)) if quotes else [[], [], [], [], []]
    chain = vl.OptionChain.from_arrays(
        valuation="2027-01-15",
        expiry=np.array(columns[0], dtype="datetime64[s]"),
        strike=columns[1],
        kind=list(columns[2]) or np.empty(0),
        bid=columns[3],
        ask=columns[4],
    )
    clean = chain.clean()
    report = clean.report
    assert report is not None
    kept, dropped = set(clean.row.tolist()), set(report.rows.tolist())
    assert kept.isdisjoint(dropped)
    assert kept | dropped == set(range(len(chain)))
    # What is kept is usable, unique, and survives a second cleaning untouched.
    assert np.all((clean.bid > 0.0) & (clean.bid <= clean.ask) & (clean.strike > 0.0))
    assert np.all(clean.expiry > clean.valuation)
    keys = set(zip(clean.expiry.tolist(), clean.strike.tolist(), clean.kind.tolist(), strict=True))
    assert len(keys) == len(clean)
    again = clean.clean()
    assert again.row.tolist() == clean.row.tolist()
    assert again.report is not None
    assert again.report.rows.tolist() == report.rows.tolist()
