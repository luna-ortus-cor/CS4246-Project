# Final report and presentation

| Folder | Contents |
|---|---|
| `report/` | LaTeX report: `main.tex` plus one file per section in `report/sections/`; `main.pdf` is the current build |
| `slides/` | Presentation slides (dry run 9 Nov, presentation week of 10 Nov) |
| `figures/` | Figures shared by report and slides, built by `make_figures.py` from `results/` |

**Editing the report.** Each section file starts with an `% OWNER:` line; edit your own sections
to avoid conflicts. Red margin notes and `[TODO: ...]` items mark what each owner should check;
set `\draftfalse` in `main.tex` to hide them for submission.

**Build.** `cd final_report/report && latexmk -pdf main.tex`, or upload the whole `final_report/`
folder to Overleaf with `report/main.tex` as the main file.

**Figures.** `uv run --with matplotlib python final_report/figures/make_figures.py` rebuilds every
figure and `figures/results_summary.csv` from `results/`. Change numbers in the results files,
never by hand in the figures.

**Limits (guidelines).** At most 10 pages excluding title page and references, single column,
12 pt, 1-inch margins, Vancouver references. The current body runs from page 1 to page 9.
