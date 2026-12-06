# Technical report

- `report.tex` is the LaTeX source.
- `report.pdf` is the compiled 12-page report.
- `figures/` contains the images referenced by the LaTeX source.

To rebuild the PDF, install a LaTeX distribution with `pdflatex`, then run:

```bash
pdflatex -interaction=nonstopmode report.tex
pdflatex -interaction=nonstopmode report.tex
```

Run the commands from this `docs/` directory. The second pass resolves the table of contents and cross-references.
