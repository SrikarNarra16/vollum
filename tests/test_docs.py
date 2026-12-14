"""The documentation keeps up with the code.

These read the files under ``docs/`` and are skipped where those files are absent, as
in an sdist, which ships the tests but not the docs.
"""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import pytest

import vollum
import vollum.data

DOCS = Path(__file__).resolve().parents[1] / "docs"
THEME_CSS = DOCS / "_theme" / "vollum" / "static" / "vollum.css"
TOKENS_CSS = DOCS / "design" / "tokens.css"
PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)

pytestmark = pytest.mark.skipif(not DOCS.joinpath("conf.py").exists(), reason="no docs here")


def _documented() -> set[str]:
    """Every name an autodoc directive in the API reference documents."""
    names: set[str] = set()
    for page in (DOCS / "reference").glob("*.md"):
        text = page.read_text(encoding="utf-8")
        for target in re.findall(r"^\.\. auto(?:function|class|data):: (\S+)", text, re.MULTILINE):
            names.add(target.rsplit(".", 1)[-1])
        for members in re.findall(r"^\s+:members: (.+)$", text, re.MULTILINE):
            names.update(m.strip() for m in members.split(","))
        if re.search(r"^\.\. automodule:: vollum\.data\n\s+:members:\s*$", text, re.MULTILINE):
            names.update(vollum.data.__all__)
    return names


@pytest.mark.parametrize(
    "public",
    [
        pytest.param(sorted(set(vollum.__all__) - {"__version__"}), id="vollum"),
        pytest.param(sorted(vollum.data.__all__), id="vollum.data"),
    ],
)
def test_every_public_name_is_in_the_api_reference(public: list[str]) -> None:
    missing = sorted(set(public) - _documented())
    assert not missing, f"not in docs/reference: {', '.join(missing)}"


def test_every_plot_name_is_in_the_api_reference() -> None:
    plot = pytest.importorskip("vollum.plot")
    missing = sorted(set(plot.__all__) - _documented())
    assert not missing, f"not in docs/reference/plot.md: {', '.join(missing)}"


def test_theme_night_colors_match_the_tokens() -> None:
    tokens = TOKENS_CSS.read_text(encoding="utf-8")
    night = {
        name: value.upper()
        for name, value in re.findall(
            r"--vl-([a-z-]+):\s*#[0-9A-Fa-f]{6};\s*/\*[^*]*?night (#[0-9A-Fa-f]{6})", tokens
        )
    }
    assert {"paper", "ink", "oxblood", "brass", "prussian", "signal"} <= night.keys()
    theme = THEME_CSS.read_text(encoding="utf-8")
    toggle = r':root\[data-theme="dark"\] \{(.*?)\}'
    system = r':root:not\(\[data-theme="light"\]\) \{(.*?)\}'
    blocks = re.findall(f"{toggle}|{system}", theme, re.DOTALL)
    assert len(blocks) == 2, (
        "the theme should set night colors for the toggle and the system setting"
    )
    for block in blocks:
        given = {
            n: v.upper()
            for n, v in re.findall(r"--vl-([a-z-]+):\s*(#[0-9A-Fa-f]{6})", "".join(block))
        }
        for name, value in night.items():
            assert given.get(name) == value, (
                f"--vl-{name} at night is {given.get(name)}, tokens say {value}"
            )


@pytest.mark.parametrize(
    "page", ["index.md", "getting-started/install.md", "guide/surface-from-scratch.md"]
)
def test_plain_code_blocks_run(page: str) -> None:
    """Pages show some code without running it in the build; it must still work."""
    blocks = PYTHON_BLOCK.findall(DOCS.joinpath(page).read_text(encoding="utf-8"))
    assert blocks, f"{page} has no python block"
    namespace: dict[str, object] = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for code in blocks:
            exec(compile(code, str(DOCS / page), "exec"), namespace)


def test_the_front_page_example_shows_a_true_result() -> None:
    """The front page's last line says ``True`` in a comment; it must be."""
    code = PYTHON_BLOCK.findall((DOCS / "index.md").read_text(encoding="utf-8"))[0]
    *body, last = code.strip().splitlines()
    assert last.split("#")[1].strip().startswith("True")
    namespace: dict[str, object] = {}
    exec(compile("\n".join(body), "index.md", "exec"), namespace)
    assert eval(last.split("#")[0], namespace) is True
