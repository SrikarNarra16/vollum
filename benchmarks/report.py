"""Write the numbers on the docs' benchmark page.

Times Vollum's implied volatility, Black-76 prices, SVI and SSVI fits, and compares the
first two with vollib and QuantLib where those are installed. Each time is the median of
several runs after a warm-up. The machine, the versions and the date are written with the
results, because a timing means little without them::

    uv run --with vollib --with QuantLib python benchmarks/report.py

writes ``docs/benchmarks/results.md``, which the benchmark page includes. Neither
comparison library is a dependency of Vollum; the script skips any that is missing.
"""

from __future__ import annotations

import datetime as dt
import os
import platform
import statistics
import time
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

import vollum as vl
from vollum.data import sample_chain

if TYPE_CHECKING:
    from collections.abc import Callable

OUT = Path(__file__).resolve().parents[1] / "docs" / "benchmarks" / "results.md"
N = 10_000
RATE = 0.04

type Row = tuple[str, str, str, str]


def median_seconds(func: Callable[[], object], runs: int = 7) -> float:
    """Median wall time of ``runs`` calls, after one call to warm up."""
    func()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        func()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def human(seconds: float) -> str:
    """A time in the unit that reads best."""
    if seconds < 1e-3:
        return f"{seconds * 1e6:,.0f} µs"
    if seconds < 1:
        return f"{seconds * 1e3:,.1f} ms"
    return f"{seconds:,.2f} s"


def cpu() -> str:
    """The processor's name, as the operating system reports it."""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def version(dist: str) -> str | None:
    """An installed distribution's version, or None."""
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


class Options:
    """Ten thousand out-of-the-money options of the kind a real chain holds.

    Strikes sit between three standard deviations below the forward and two and a half
    above it, so every price is one a market would quote. Puts below the forward, calls
    above it.
    """

    def __init__(self) -> None:
        rng = np.random.default_rng(2027)
        self.forward = 4812.5
        self.years = rng.uniform(7 / 365, 2.0, N)
        self.vol = rng.uniform(0.08, 0.6, N)
        z = rng.uniform(-3.0, 2.5, N)
        self.strike = self.forward * np.exp(z * self.vol * np.sqrt(self.years))
        self.kind = np.where(self.strike >= self.forward, "call", "put")
        self.discount = np.exp(-RATE * self.years)
        self.price = self.black76(self.vol)

    def black76(self, vol: np.ndarray) -> np.ndarray:
        """Vollum's vectorized Black-76 prices."""
        return vl.black76_price(
            self.forward, self.strike, self.years, vol, discount=self.discount, kind=self.kind
        )

    def implied_vol(self) -> np.ndarray:
        """Vollum's vectorized implied volatility."""
        return vl.implied_vol_black76(
            self.price,
            self.forward,
            self.strike,
            self.years,
            discount=self.discount,
            kind=self.kind,
        )

    def rows(self) -> zip[tuple[Any, ...]]:
        """One tuple per option, for libraries that price one option per call."""
        return zip(
            self.kind, self.strike, self.years, self.vol, self.price, self.discount, strict=True
        )


def compare(o: Options) -> tuple[list[Row], list[Row]]:
    """Implied-vol and pricing rows for Vollum and whichever comparison libraries load."""
    iv: list[Row] = [("Implied vol, 10,000 options", "Vollum", *timed(o.implied_vol, o))]
    vollum_px = human(median_seconds(lambda: o.black76(o.vol)))
    px: list[Row] = [("Black-76 price, 10,000 options", "Vollum", vollum_px, "")]

    if version("vollib"):
        from vollib.black import black  # noqa: PLC0415
        from vollib.black.implied_volatility import implied_volatility  # noqa: PLC0415

        flag = {"call": "c", "put": "p"}

        def vollib_iv() -> np.ndarray:
            return np.array(
                [
                    implied_volatility(p, o.forward, k, RATE, t, flag[c])
                    for c, k, t, _, p, _ in o.rows()
                ]
            )

        def vollib_px() -> list[float]:
            return [black(flag[c], o.forward, k, t, RATE, s) for c, k, t, s, _, _ in o.rows()]

        iv.append(("", "vollib, one option per call", *timed(vollib_iv, o, 3)))
        px.append(("", "vollib, one option per call", human(median_seconds(vollib_px, 3)), ""))

    if version("QuantLib"):
        import QuantLib as ql  # noqa: N813, PLC0415

        side = {"call": ql.Option.Call, "put": ql.Option.Put}

        def quantlib_iv() -> np.ndarray:
            # Ask for the same accuracy Vollum gives; QuantLib's default stops at 1e-6.
            return np.array(
                [
                    ql.blackFormulaImpliedStdDev(
                        side[c], k, o.forward, p, d, 0.0, ql.nullDouble(), 1e-12, 1000
                    )
                    / np.sqrt(t)
                    for c, k, t, _, p, d in o.rows()
                ]
            )

        def quantlib_px() -> list[float]:
            return [
                ql.blackFormula(side[c], k, o.forward, s * np.sqrt(t), d)
                for c, k, t, s, _, d in o.rows()
            ]

        iv.append(("", "QuantLib, one option per call", *timed(quantlib_iv, o, 3)))
        px.append(("", "QuantLib, one option per call", human(median_seconds(quantlib_px, 3)), ""))
    return iv, px


def timed(func: Callable[[], np.ndarray], o: Options, runs: int = 7) -> tuple[str, str]:
    """Median time, and the largest gap between the recovered and the true volatility."""
    error = float(np.max(np.abs(func() - o.vol)))
    return human(median_seconds(func, runs)), f"{error:.0e}"


def fits() -> list[Row]:
    """SVI and SSVI fits on the sample chain, and the whole pipeline."""
    chain = sample_chain().clean()
    vols = vl.implied_vol(chain, vl.forwards(chain))
    expiries = vols.expiries

    def svi_all() -> list[vl.SVISmile]:
        return [vl.fit_svi(vols, e) for e in expiries]

    def pipeline() -> vl.SSVISurface:
        c = sample_chain().clean()
        return vl.fit_ssvi(vl.implied_vol(c, vl.forwards(c)))

    per_expiry = median_seconds(svi_all, 5) / expiries.size
    return [
        ("SVI fit, one expiry of the sample chain", "Vollum", human(per_expiry), ""),
        (
            "SSVI fit, all six expiries",
            "Vollum",
            human(median_seconds(lambda: vl.fit_ssvi(vols), 5)),
            "",
        ),
        ("Sample chain to fitted surface", "Vollum", human(median_seconds(pipeline, 5)), ""),
    ]


def main() -> None:
    """Run everything and write the results page fragment."""
    iv, px = compare(Options())
    rows = iv + px + fits()
    versions = {"Vollum": vl.__version__, "NumPy": np.__version__, "SciPy": version("scipy")}
    versions |= {name: version(name) for name in ("vollib", "lets_be_rational", "QuantLib")}
    listed = ", ".join(f"{name} {v}" for name, v in versions.items() if v)
    machine = f"{cpu()}, {os.cpu_count()} logical cores, {platform.system()} {platform.release()}"
    lines = [
        (
            f"Run on {dt.datetime.now(dt.UTC):%B %-d, %Y}, on {machine}, "
            f"with Python {platform.python_version()} and {listed}."
        ),
        "",
        "| Task | Library | Median time | Largest vol error |",
        "| --- | --- | ---: | ---: |",
        *(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows),
        "",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
