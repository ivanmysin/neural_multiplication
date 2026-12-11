#!/usr/bin/env bash
# End-to-end reproducible pipeline for the manuscript:
# validation -> trajectory -> input tuning -> analytic reference ->
# conjunctive-cell simulation -> physiological-speed sweep -> figures ->
# manuscript figures.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
export PYTHONPATH=.

echo "[1/8] validate the physiological Fokker-Planck model"
"$PY" fp/validate_physio.py

echo "[2/8] generate the ratinabox foraging trajectory (600 s)"
"$PY" sim/trajectory.py

echo "[3/8] article-based product-of-marginals reference"
"$PY" -m sim.run_analytic

echo "[4/8] conjunctive-cell Fokker-Planck simulation on the trajectory"
"$PY" sim/fp_sim.py

echo "[5/8] physiological-speed sweep (0.1/0.25/0.5 m/s)"
"$PY" sim/fp_speed_sweep.py

echo "[6/8] simulation figures"
"$PY" sim/plot_trajectory.py
"$PY" sim/make_figures.py
"$PY" sim/plot_fp.py
"$PY" sim/plot_speed.py

echo "[7/8] manuscript figures"
"$PY" paper/make_figs.py

echo "[8/8] done. Outputs: data/, figures/, paper/figs/. Manuscript: paper/main.pdf"
