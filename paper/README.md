# Build the wold technical report

From the source tree, with Python and uv:

```sh
uv run --locked python scripts/paper.py
uv run --locked pytest -q tests/test_provenance.py
```

This rebuilds `methods.md` and the public provenance tables from the chapters, frozen scorecards and code records. The full command-line inventory is available separately through `wold provenance`.

For the PDF, install Pandoc 3 and XeLaTeX with the `needspace` package (for example via TeX Live). Then run:

```sh
uv run --locked python scripts/render_paper.py
```

The files in `output/pdf/` are the main report PDF, the BibTeX bibliography built from `references.csv`, and a supplement with the full text, appendices, frozen scores, gap register and published figure and provenance data. The figure assets are already present. To edit the architecture diagram, update its SVG source and render it with `rsvg-convert --zoom 2 --output paper/figures/architecture.png paper/figures/architecture.svg`.

Appendix D gives the figure-by-figure input requirements and the access boundary for the frozen observational checks.

## Licence

The report, its supplement and its figures are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figures drawn from others' data keep the credits in their captions. The code is under Apache 2.0.
