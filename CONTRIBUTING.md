# Contributing to Vollum

Thank you for being here. Vollum grows one small, real piece at a time, and a
first pull request is welcome whether you are a quant, a student or someone
who simply likes careful numerical code.

## Set up in one command

You need [uv](https://docs.astral.sh/uv/) and Git. Then:

```sh
git clone https://github.com/SrikarNarra16/vollum.git
cd vollum
uv sync
```

`uv sync` installs a supported Python if you lack one, creates `.venv` and
installs Vollum with every development tool.

## The four checks

Every pull request runs these in CI on Linux, macOS and Windows, with Python
3.12, 3.13 and 3.14. Run them before you push:

```sh
uv run pytest                 # tests, doctests and coverage (95% or more)
uv run ruff check .           # lint
uv run ruff format --check .  # formatting
uv run mypy                   # strict types
```

`uv run pre-commit install` runs lint, formatting and types on every commit.

For the long property-test run that CI does, set
`HYPOTHESIS_PROFILE=ci` before `uv run pytest`.

## The docs

The documentation site is built with Sphinx from `docs/`, and every code cell in
it runs on each build, so an example that breaks fails the build. Warnings and
broken references fail it too. To build it and open it:

```sh
uv run --group docs sphinx-build -W -n -b html docs docs/_build/html
open docs/_build/html/index.html   # or xdg-open on Linux, start on Windows
```

Theory pages go in `docs/explanation/`, task-shaped guides in `docs/how-to/`.
Each page has one job; say it in the first paragraph.

## What a good pull request looks like

- **One change.** A bug fix, a model, a plot. Not several at once, and never
  one change split across several pull requests.
- **A test that would have failed without it.** For numerical code, test
  against a value you can cite: a textbook table, a paper, or an
  arbitrary-precision reference with `mpmath`. Say where the value comes from
  in a comment.
- **Accuracy you can state.** If a function is accurate to a relative error of
  1e-12, the test says so. Tolerances come from the problem's conditioning,
  never from whatever made the test pass.
- **Docstrings in Google style,** with units, the convention for rates and
  time, and a reference for any formula that is not textbook.
- **A changelog line** under "Unreleased" in `CHANGELOG.md`, written for users.

## How review works

You get a first review within 48 hours. Suggestions come as concrete diffs
you can accept with one click where possible. Sound work is merged the same
week. If a review is slow, say so in the pull request; that is a bug in the
process, not a burden on you.

## Picking an issue

Issues labelled `good first issue` each state the goal, the files to touch,
the test to write, a paper or book to read, and a rough time estimate. Comment
on one to claim it, so two people don't do the same work. If it has been
claimed for a week with no activity, it is fair to ask whether you can take it.

Want to add a model? Open a "New model" issue first, so we can agree the
interface before you write the code.

## Docs, charts and the design language

Vollum's pages, charts and README follow one design language, kept in
[`docs/design/`](https://github.com/SrikarNarra16/vollum/tree/main/docs/design). In short:

- Charts use `vollum.plot.style()`. A title states the finding in a sentence
  ("The smile steepens into the March expiry"), lines are labelled where they
  end rather than in a legend box, the model is oxblood, the market is ink,
  and red only ever means something failed.
- Colors and fonts come from `docs/design/tokens.css`. If you need a new one,
  add it there first; a test checks that the Python copy agrees.
- Write like a desk note: plain, specific, no hype, no emoji, no all-caps.
  American spelling in code and docs.

## License

By contributing you agree that your work is released under the
[BSD 3-Clause license](https://github.com/SrikarNarra16/vollum/blob/main/LICENSE), the same as the rest of Vollum.

## Code of conduct

Everyone taking part follows the [code of conduct](https://github.com/SrikarNarra16/vollum/blob/main/CODE_OF_CONDUCT.md).
