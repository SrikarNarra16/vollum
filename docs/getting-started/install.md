# Install

Vollum needs Python 3.12 or later, NumPy 2.1, SciPy 1.14 and Narwhals 2.0. It has
no other requirements, and it builds no extensions, so it installs the same way on
Linux, macOS and Windows.

```sh
pip install vollum
```

Charts need Matplotlib, which Vollum leaves out unless you ask for it:

```sh
pip install "vollum[plot]"
```

With [uv](https://docs.astral.sh/uv/), use `uv add vollum` or `uv add "vollum[plot]"`.

## Data frames

Vollum reads option chains from pandas, Polars and PyArrow through
[Narwhals](https://narwhals-dev.github.io/narwhals/), so it works with whichever of
them you already have and requires none of them. See
[Read a chain from a data frame](../how-to/read-data-frames.md).

## Check that it works

```python
import vollum

print(vollum.__version__)
```

## From source

To work on Vollum itself, clone the repository and let uv set everything up:

```sh
git clone https://github.com/SrikarNarra16/vollum.git
cd vollum
uv sync
```

The [contributing guide](../contributing/index.md) explains the checks every change runs.
