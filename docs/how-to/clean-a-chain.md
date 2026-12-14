---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Clean a chain

A fit is only as good as the quotes it sees. A crossed quote, a strike nobody bids for or
a price left over from the morning pulls a smile out of shape without any error to warn
you. {meth}`~vollum.OptionChain.clean` removes those quotes and keeps a record of each
one, so you can always see what went and why.

## Clean with the defaults

```{code-cell} ipython3
from vollum.data import sample_chain

chain = sample_chain()
clean = chain.clean()
print(clean.report)
```

Nothing is removed silently. The checks run in a fixed order, and a quote that fails
several is counted once, under the first:

| Reason | The quote is dropped when |
| --- | --- |
| `invalid` | a strike, ask or expiry is missing or not finite, a strike or ask is not positive, or a bid is negative |
| `expired` | the expiry is at or before the valuation time |
| `crossed` | the bid is above the ask (a locked quote, bid equal to ask, is kept) |
| `zero_bid` | the bid is zero or missing, so the mid is not a price anyone would trade at |
| `stale` | the quote is older than `max_age`, checked only when you give it |
| `duplicate` | a second quote for the same expiry, strike and kind (the first is kept) |

## Drop stale quotes

What counts as stale depends on the market, so Vollum keeps quotes of any age unless you
say otherwise. Give `max_age` to drop quotes last updated more than that long before the
newest quote in the chain. The chain needs an `updated` column for this.

```{code-cell} ipython3
import datetime as dt

fresh = chain.clean(max_age=dt.timedelta(minutes=15))
print(fresh.report)
```

## See which quotes went

The report holds the row of each dropped quote in the data the chain was built from, so
you can go back to your own table and look. {meth}`~vollum.CleaningReport.dropped`
returns the rows for one reason, and {attr}`~vollum.CleaningReport.counts` gives the
tally by reason.

```{code-cell} ipython3
fresh.report.counts
```

```{code-cell} ipython3
stale_rows = fresh.report.dropped("stale")
chain.to_frame().iloc[stale_rows][["expiry", "strike", "kind", "bid", "ask", "updated"]]
```

Cleaning a chain that is already clean adds to the same report, so the report always
describes the chain as it was first built.

## Keep the report with your results

{meth}`~vollum.CleaningReport.to_dict` turns the report into plain Python types, ready to
write to JSON next to a fitted surface. Besides the counts it holds every dropped row and
its reason.

```{code-cell} ipython3
import json

record = fresh.report.to_dict()
print(json.dumps({key: record[key] for key in ("n_quotes", "n_kept", "counts")}, indent=2))
```
