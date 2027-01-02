"""Put the website and the docs together for GitHub Pages.

The website in ``site/`` becomes the front page, and the Sphinx build moves under
``docs/``. Every page the docs used to serve at the top level gets a small page in
its old place that sends the reader on to its new address, anchors included, so
links already shared keep working::

    python scripts/build_site.py docs/_build/html _site

The website's fonts, favicon and artwork are copied from where the repository
already keeps them (the docs theme and ``assets/readme``), so they are never
committed twice.
"""

from __future__ import annotations

import html
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FONT_FILES = (
    "SourceSerif4-Regular.woff2",
    "SourceSerif4-It.woff2",
    "SourceSerif4-Semibold.woff2",
    "SourceSerif4Subhead-Semibold.woff2",
    "SourceSerif4Subhead-It.woff2",
    "IBMPlexSans-Regular.woff2",
    "IBMPlexSans-Medium.woff2",
    "IBMPlexMono-Regular.woff2",
    "LICENSE-IBMPlex.txt",
    "LICENSE-SourceSerif4.md",
)
ART = tuple(
    f"{name}-{edition}.svg"
    for name in ("pipeline", "calendar", "accuracy")
    for edition in ("light", "dark")
)
SITE_FILES = ("index.html", "site.css", "site.js", "fx.js", "vollum-math.js")

REDIRECT = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Moved to {target}</title>
<meta name="robots" content="noindex">
<link rel="canonical" href="{target}">
<meta http-equiv="refresh" content="0; url={target}">
<script>location.replace({target_js} + location.search + location.hash);</script>
</head>
<body>
<p>This page has moved to <a href="{target}">{target}</a>.</p>
</body>
</html>
"""


def redirect(old: str) -> str:
    """The page left at ``old`` (a path under the site root) for its new home in docs/."""
    depth = old.count("/")
    target = "../" * depth + "docs/" + old
    escaped = html.escape(target, quote=True)
    return REDIRECT.format(target=escaped, target_js=repr(target).replace("<", "\\x3c"))


def build(docs: Path, out: Path, root: Path = ROOT) -> list[str]:
    """Assemble the site in ``out`` and return the old addresses that now redirect."""
    if not (docs / "index.html").is_file():
        raise SystemExit(f"{docs} holds no built docs (no index.html)")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(docs, out / "docs")
    for name in SITE_FILES:
        shutil.copy2(root / "site" / name, out / name)
    (out / "assets" / "fonts").mkdir(parents=True)
    (out / "assets" / "art").mkdir()
    fonts = root / "docs" / "_theme" / "vollum" / "static" / "fonts"
    for name in FONT_FILES:
        shutil.copy2(fonts / name, out / "assets" / "fonts" / name)
    for name in ART:
        shutil.copy2(root / "assets" / "readme" / name, out / "assets" / "art" / name)
    shutil.copy2(fonts.parent / "favicon.svg", out / "assets" / "favicon.svg")
    shutil.copy2(root / "assets" / "social-preview.png", out / "assets" / "social-preview.png")

    moved = []
    for page in sorted(docs.rglob("*.html")):
        old = page.relative_to(docs).as_posix()
        internal = old.startswith(("_static/", "_sources/", "_images/"))
        if internal or (out / old).exists():
            continue  # build internals, and the front page itself
        (out / old).parent.mkdir(parents=True, exist_ok=True)
        (out / old).write_text(redirect(old), encoding="utf-8")
        moved.append(old)
    if (docs / "objects.inv").is_file():
        # for intersphinx users of the old root
        shutil.copy2(docs / "objects.inv", out / "objects.inv")
    return moved


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python scripts/build_site.py DOCS_HTML OUT")
    done = build(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"Site in {sys.argv[2]}: docs under docs/, {len(done)} old addresses redirected.")
