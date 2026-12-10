#!/usr/bin/env bash
# End-to-end reproducible simulation pipeline for the manuscript:
# validation -> trajectory -> input tuning -> analytic reference ->
# conjunctive-cell simulation -> physiological-speed sweep -> figures.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
export PYTHONPATH=.

echo "[1/7] validate the physiological Fokker-Planck model"
"$PY" fp/validate_physio.py

echo "[2/7] generate the ratinabox foraging trajectory (600 s)"
"$PY" sim/trajectory.py

echo "[3/7] article-based product-of-marginals reference"
"$PY" -m sim.run_analytic

echo "[4/7] conjunctive-cell Fokker-Planck simulation on the trajectory"
"$PY" sim/fp_sim.py

echo "[5/7] physiological-speed sweep (0.1/0.25/0.5 m/s)"
"$PY" sim/fp_speed_sweep.py

echo "[6/7] figures"
"$PY" sim/plot_trajectory.py
"$PY" sim/make_figures.py
"$PY" sim/plot_fp.py
"$PY" sim/plot_speed.py

echo "[7/7] done. Outputs: data/, figures/. Manuscript: paper/main.pdf"
