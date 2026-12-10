# bioRxiv manuscript

Final English-language manuscript: **`main.pdf`**.

## Build

```bash
cd paper
bash build.sh          # pdflatex + bibtex + pdflatex x2
```

Requires a TeX distribution (TeX Live) with `pdflatex` and `bibtex`.

## Files

| File | Content |
|---|---|
| `main.tex` | preamble, title, abstract, section includes, back matter |
| `abstract.tex` | abstract |
| `intro.tex`, `results.tex`, `discussion.tex`, `methods.tex` | manuscript sections |
| `refs-intro.bib`, `refs-discussion.bib`, `core_extra.bib` | verified bibliographies |
| `merge_refs.py` | merges the bibliographies into `refs.bib` |
| `make_figs.py` | generates all figures (PDF + PNG previews) into `figs/` |
| `figs/` | vector figures included by the manuscript |

## Reproducing the figures

```bash
PYTHONPATH=. .venv/bin/python paper/make_figs.py
```

## Before submission

Fill in the placeholders in `main.tex`:
- author name and affiliation (`Ivan [Surname]`, `[Affiliation]`, `[email]`);
- the repository URL in *Data and code availability*.

## Notes

- The manuscript omits the non-physiological (5--20 m/s) speed runs; the
  speed analysis is restricted to 0.1--0.5 m/s (Fig. S2b).
- Long et al. is cited as *Nat. Commun.* **16**:356 (2025),
  DOI 10.1038/s41467-024-54699-9.
