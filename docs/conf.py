"""Sphinx configuration for Vollum's documentation.

Build with ``uv run --group docs sphinx-build -W -n -b html docs docs/_build/html``.
Every code cell on every page runs during the build, so the docs never show output
the library no longer gives.
"""

from __future__ import annotations

import datetime as dt
import os
import sys
from pathlib import Path

import vollum

DOCS = Path(__file__).resolve().parent
EXT = DOCS / "_ext"
sys.path.insert(0, str(EXT))
# The kernel that runs the code cells inherits this, so a hidden cell can import the
# chart helper in docs/_ext.
os.environ["PYTHONPATH"] = os.pathsep.join(
    p for p in (str(EXT), os.environ.get("PYTHONPATH", "")) if p
)
os.environ.setdefault("MPLBACKEND", "Agg")

# -- project ---------------------------------------------------------------------------
project = "Vollum"
author = "Srikar Narra"
copyright = f"2026–{max(2026, dt.date.today().year)}, Srikar Narra"  # noqa: RUF001 - en dash
release = vollum.__version__
version = ".".join(release.split(".")[:2])

# -- extensions ------------------------------------------------------------------------
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "myst_nb",
    "vollum_docs",
]

source_suffix = {".md": "myst-nb", ".ipynb": "myst-nb", ".rst": "restructuredtext"}
root_doc = "index"
exclude_patterns = [
    "_build",
    "_ext",
    "_theme",
    "benchmarks/results.md",
    "design/README.md",
    "**.ipynb_checkpoints",
]
nitpicky = True
nitpick_ignore_regex = [
    # NumPy's typing aliases have no page of their own in NumPy's inventory.
    (r"py:.*", r"numpy\.typing\..*"),
    (r"py:.*", r"np\..*"),
    (r"py:.*", r"npt\..*"),
    # Type aliases private to Vollum, documented where they are used.
    (
        r"py:.*",
        r"(vollum\.)?(_typing\.)?(FloatArray|BoolArray|IntArray|ArrayLike|DateLike|Kind|Kinds)",
    ),
    (r"py:.*", r"(vollum\.)?_typing\..*"),
    (r"py:.*", r"Axes"),
    (r"py:.*", r"Axes3D"),
    (r"py:.*", r"Figure"),
    (r"py:.*", r"IntoDataFrame.*|IntoFrame.*|nw\..*|narwhals\..*"),
    (r"py:class", r"Final"),
    # Type aliases for arguments, explained in the API reference's introduction.
    (
        r"py:.*",
        r"(vollum\.(_dates|chain|ssvi|svi|iv)\.)?(DatetimeArray|DateLike|Backend|Reason|Quotes|PhiKind|Phi|WeightPreset)",
    ),
    # The standard library's datetime module, imported as dt for annotations.
    (r"py:class", r"dt\..*"),
    (r"py:class", r"numpy\._typing\..*"),
]

# -- autodoc and napoleon --------------------------------------------------------------
autodoc_member_order = "bysource"
autodoc_typehints = "signature"
autodoc_typehints_format = "short"
autodoc_preserve_defaults = True
autodoc_class_signature = "separated"
autodoc_default_options = {"members": True, "show-inheritance": False}
python_use_unqualified_type_names = True
python_maximum_signature_line_length = 72
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_rtype = False
napoleon_use_ivar = False
napoleon_attr_annotations = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
}
if os.environ.get("VOLLUM_DOCS_OFFLINE"):
    # No network: other projects' inventories can't be fetched. CI builds online.
    intersphinx_mapping = {}
    nitpick_ignore_regex += [
        (r"py:.*", r"(numpy|scipy|matplotlib|datetime|pathlib|collections)\..*")
    ]
intersphinx_timeout = 30

# -- MyST and notebooks ----------------------------------------------------------------
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist", "attrs_inline"]
myst_heading_anchors = 3
myst_footnote_transition = False
nb_execution_mode = "force"
nb_execution_raise_on_error = True
nb_execution_timeout = 300
nb_execution_show_tb = True
nb_merge_streams = True
nb_output_stderr = "remove-warn"
nb_mime_priority_overrides = [("html", "text/html", 0)]

# -- math ------------------------------------------------------------------------------
# Formulas are drawn by KaTeX, served from the site with its fonts, so no page calls a
# script or font service. Sphinx writes each formula in \( \) or \[ \]; the loader
# below draws them and adds the script and style sheet only on pages that have math.
mathjax_path = "katex/vollum-math.js"
mathjax3_config = None

# -- HTML ------------------------------------------------------------------------------
html_theme = "vollum"
html_theme_path = ["_theme"]
html_title = "Vollum"
html_short_title = "Vollum"
html_baseurl = "https://srikarnarra16.github.io/vollum/docs/"
html_static_path = ["design/tokens.css"]
html_extra_path = []
html_favicon = "_theme/vollum/static/favicon.svg"
html_copy_source = False
html_show_sourcelink = False
html_show_sphinx = False
html_last_updated_fmt = None
html_permalinks_icon = "¶"
html_context = {
    "github_url": "https://github.com/SrikarNarra16/vollum",
    "nav": [
        ("Guide", "getting-started/quickstart"),
        ("Theory", "explanation/index"),
        ("API", "reference/index"),
        ("Benchmarks", "benchmarks"),
        ("Contribute", "contributing/index"),
    ],
}
pygments_style = "vollum_docs.PlainStyle"

# -- other builders --------------------------------------------------------------------
linkcheck_ignore = [r"https://doi\.org/.*", r"https://www\.jstor\.org/.*"]
