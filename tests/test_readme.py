"""The README's examples run, and print what the README says they print."""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import matplotlib as mpl

README = Path(__file__).resolve().parents[1] / "README.md"
BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)


def _printed(code: str) -> list[str]:
    """The comment lines that follow each print() call, which show its output."""
    out: list[str] = []
    lines = code.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("print("):
            for follow in lines[i + 1 :]:
                if follow == "#":  # a blank line in the output
                    out.append("")
                elif follow.startswith("# "):
                    out.append(follow[2:])
                else:
                    break
    return out


def test_readme_examples_run_and_print_what_they_promise() -> None:
    blocks = BLOCK.findall(README.read_text(encoding="utf-8"))
    assert len(blocks) >= 4
    namespace: dict[str, object] = {}
    printed = io.StringIO()
    mpl.use("Agg")
    with contextlib.redirect_stdout(printed):
        for code in blocks:
            exec(compile(code, str(README), "exec"), namespace)
    promised = [line for code in blocks for line in _printed(code)]
    assert printed.getvalue().splitlines() == promised


def test_readme_banner_shows_the_newest_release() -> None:
    """The banner's edition follows the changelog; re-render the art when it changes."""
    root = README.parent
    changelog = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    newest = re.search(r"^## (\d+)\.(\d+)\.\d+\s*$", changelog, re.MULTILINE)
    assert newest is not None
    for name in ("hero-light.svg", "hero-dark.svg"):
        svg = (root / "assets" / "readme" / name).read_text(encoding="utf-8")
        edition = re.search(r'<svg data-edition="([^"]+)"', svg)
        assert edition is not None, name
        assert edition[1] == f"{newest[1]}.{newest[2]}", (
            f"{name} shows edition {edition[1]}; run scripts/render_readme_art.py"
        )
