---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Read a chain from a data frame

Vollum reads quotes from any eager data frame that
[Narwhals](https://narwhals-dev.github.io/narwhals/) supports, which includes pandas,
Polars and PyArrow, without importing any of them itself. Everything after
{meth}`~vollum.OptionChain.from_frame` works the same whichever you start from.

## The columns Vollum looks for

One row per option, with these columns:

| Column | Holds | Required |
| --- | --- | --- |
| `expiry` | the expiry date, or date and time | yes |
| `strike` | the strike | yes |
| `kind` | `"call"` or `"put"`, or `"C"` and `"P"`, in any case; or +1 and −1 | yes |
| `bid`, `ask` | the quoted prices, in the same units as the strike | yes |
| `updated` | when the quote last changed, for dropping stale quotes | no |

Dates may be datetimes, dates, or ISO strings. Times with a time zone are converted to
UTC. The valuation time, when the quotes were taken, is passed separately.

## From pandas

If your columns have other names, map Vollum's names to yours with `columns`:

```{code-cell} ipython3
import pandas as pd
import vollum as vl

quotes = pd.DataFrame(
    {
        "expiration": ["2027-03-19"] * 4,
        "strike": [4800.0, 4800.0, 4900.0, 4900.0],
        "type": ["C", "P", "C", "P"],
        "bid": [180.0, 150.0, 128.0, 196.0],
        "ask": [184.0, 154.0, 131.5, 200.0],
    }
)
chain = vl.OptionChain.from_frame(
    quotes, valuation="2027-01-15T16:00", columns={"expiry": "expiration", "kind": "type"}
)
chain
```

## From Polars

The same call takes a Polars frame. Here the sample chain makes the trip out and back:

```{code-cell} ipython3
import polars as pl
from vollum.data import SAMPLE_VALUATION, sample_chain

frame = sample_chain().to_frame("polars")
print(type(frame).__name__, frame.shape)
vl.OptionChain.from_frame(frame, valuation=SAMPLE_VALUATION)
```

## From PyArrow

```{code-cell} ipython3
import pyarrow as pa

table = pa.Table.from_pandas(quotes)
vl.OptionChain.from_frame(
    table, valuation="2027-01-15T16:00", columns={"expiry": "expiration", "kind": "type"}
)
```

## From plain arrays

If the quotes are not in a frame at all, {meth}`~vollum.OptionChain.from_arrays` takes
one array per column:

```{code-cell} ipython3
vl.OptionChain.from_arrays(
    valuation="2027-01-15T16:00",
    expiry=["2027-03-19", "2027-03-19"],
    strike=[4800.0, 4800.0],
    kind=["call", "put"],
    bid=[180.0, 150.0],
    ask=[184.0, 154.0],
)
```

## Back out to a frame

Chains and implied vols go back to whichever library you use. The `row` column is each
quote's position in the frame the chain was built from, so results line up with your
own data even after cleaning.

```{code-cell} ipython3
clean = sample_chain().clean()
vols = vl.implied_vol(clean, vl.forwards(clean))
vols.to_frame("polars").select("expiry", "strike", "kind", "vol", "row").head(5)
```
