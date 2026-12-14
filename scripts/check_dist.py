"""Check a built wheel and sdist before they go to PyPI.

Run it with the interpreter of a fresh environment that has only the wheel installed,
from outside the repository, so the import cannot pick up ``src/``::

    python scripts/check_dist.py dist/ 0.1.0

It checks that both files are there and named for the version, that the wheel holds
the type marker, the sample data and the chart style, that the sdist holds the tests,
and that the installed package runs the sample chain to a surface free of arbitrage.
It needs no third-party package beyond Vollum's own dependencies.
"""

from __future__ import annotations

import sys
import tarfile
import zipfile
from pathlib import Path


def fail(message: str) -> None:
    """Print the problem and stop."""
    print(f"FAIL: {message}")
    raise SystemExit(1)


def main(dist: Path, version: str) -> None:
    """Run every check on the files in ``dist`` for ``version``."""
    wheels = sorted(dist.glob(f"vollum-{version}-py3-none-any.whl"))
    sdists = sorted(dist.glob(f"vollum-{version}.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        found = ", ".join(p.name for p in dist.iterdir()) or "nothing"
        fail(f"expected one wheel and one sdist for {version} in {dist}; found {found}")

    names = set(zipfile.ZipFile(wheels[0]).namelist())
    for needed in ("vollum/py.typed", "vollum/data/sample_chain.csv"):
        if needed not in names:
            fail(f"{wheels[0].name} has no {needed}")
    if not any(n.startswith("vollum/plot/") and n.endswith(".mplstyle") for n in names):
        fail(f"{wheels[0].name} has no chart style")
    if any(n.startswith(("tests/", "docs/", "benchmarks/")) for n in names):
        fail(f"{wheels[0].name} holds files that belong only in the sdist")

    with tarfile.open(sdists[0]) as sdist:
        members = sdist.getnames()
    root = f"vollum-{version}"
    for needed in ("tests/conftest.py", "LICENSE", "CHANGELOG.md", "CITATION.cff"):
        if f"{root}/{needed}" not in members:
            fail(f"{sdists[0].name} has no {needed}")

    import vollum as vl  # noqa: PLC0415 - only after the files are known good
    from vollum.data import sample_chain  # noqa: PLC0415

    if vl.__version__ != version:
        fail(f"installed vollum says {vl.__version__}, not {version}")
    if "site-packages" not in (vl.__file__ or ""):
        fail(f"vollum was imported from {vl.__file__}, not from the installed wheel")
    chain = sample_chain().clean()
    surface = vl.fit_ssvi(vl.implied_vol(chain, vl.forwards(chain)))
    if not surface.check_arbitrage().ok:
        fail("the sample chain's surface failed its arbitrage check")
    print(f"vollum {version}: {wheels[0].name} and {sdists[0].name} look right.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        fail("usage: check_dist.py DIST_DIR VERSION")
    main(Path(sys.argv[1]), sys.argv[2])
