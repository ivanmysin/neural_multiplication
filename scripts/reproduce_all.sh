#!/usr/bin/env bash
# Полный воспроизводимый прогон: валидация FP -> траектория -> входы ->
# статейная аппроксимация -> FP-симуляция -> рисунки.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
export PYTHONPATH=.

echo "[1/6] валидация физиологической FP-модели"
"$PY" fp/validate_physio.py

echo "[2/6] траектория ratinabox (600 с)"
"$PY" sim/trajectory.py

echo "[3/6] статейная аппроксимация (product of marginals)"
"$PY" -m sim.run_analytic

echo "[4/6] FP-симуляция конъюнктивных клеток"
"$PY" sim/fp_sim.py

echo "[5/6] рисунки: траектория, tuning-кривые, статейные карты, FP vs analytic"
"$PY" sim/plot_trajectory.py
"$PY" sim/make_figures.py
"$PY" sim/plot_fp.py

echo "[6/6] готово. См. data/fp_metrics.json, figures/fp_vs_analytic.png"
