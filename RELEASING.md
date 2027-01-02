# Releasing Vollum

A release is a GitHub release. Publishing one runs `.github/workflows/release.yml`,
which checks that the tag matches the package version, builds the sdist and wheel,
checks them, installs the wheel on its own and runs it, and then uploads both to PyPI
through trusted publishing. No PyPI token exists anywhere.

The same build and checks run on every pull request that touches the package, and
stop before the upload, so a release starts from a build that has already passed.

## Once, before the first release

1. **PyPI.** Sign in at [pypi.org](https://pypi.org), open *Your account* and then
   *Publishing*, and add a pending publisher for a GitHub project: project name
   `vollum`, owner `SrikarNarra16`, repository `vollum`, workflow `release.yml`,
   environment `pypi`. The first upload then creates the project.
2. **The `pypi` environment.** In the repository's *Settings*, under *Environments*,
   create one named `pypi`. Requiring a reviewer there means every upload waits for
   a click, which is a good guard against a release published by mistake.
3. **GitHub Pages.** Under *Settings*, then *Pages*, set the source to *GitHub
   Actions*. The next push to `main` deploys the website to
   <https://srikarnarra16.github.io/vollum/> and the docs under it at
   <https://srikarnarra16.github.io/vollum/docs/>, the addresses on the PyPI page. To
   deploy without a push, open *Actions*, then *Docs*, then *Run workflow* on
   `main`.
4. **A DOI, if wanted.** Turn the repository on at [Zenodo](https://zenodo.org)
   before publishing the release; Zenodo archives each release from then on and
   gives it a DOI to add to `CITATION.cff` and the README.

## Each release

1. In one pull request, set `__version__` in `src/vollum/__init__.py` and
   `version` in `CITATION.cff` to the new version, and move the changelog's
   *Unreleased* entries under a heading for it. Merge it once every check passes.
2. On GitHub, draft a new release from `main` with a new tag `v` plus the version,
   for example `v0.1.0`. Title it *Vollum 0.1.0* and paste that version's changelog
   section as the notes. Publish it.
3. Watch the *Release* workflow. If the tag and the version differ it stops before
   building, and nothing reaches PyPI; delete the release and the tag, fix, and
   start again.
4. Check the result: the project page on PyPI, and
   `pip install vollum==0.1.0` in a fresh environment.
5. Open the next cycle: set the version to the next one with `.dev0` on the end,
   for example `0.2.0.dev0`, and start a new *Unreleased* section in the changelog.
   Then run `uv run --group art python scripts/render_readme_art.py` (fonts as in
   `assets/fonts/README.md`) so the README banner shows the new edition; a test
   fails until it does.

PyPI never accepts the same version twice, so a mistake found after upload is fixed
with a new patch release, not by replacing files.
