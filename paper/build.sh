#!/usr/bin/env bash
# Build the bioRxiv manuscript (PDF) from LaTeX.
set -euo pipefail
cd "$(dirname "$0")"

# Merge any subagent-produced bib files into refs.bib (idempotent).
python3 merge_refs.py || true

pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
bibtex main > /dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null
echo "Built $(pwd)/main.pdf"
