#!/usr/bin/env bash
# Полный воспроизводимый прогон: валидация FP -> траектория -> входы ->
# статейная аппроксимация -> FP-симуляция -> рисунки.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
export PYTHONPATH=.

echo "[1/7] валидация физиологической FP-модели"
"$PY" fp/validate_physio.py

echo "[2/7] траектория ratinabox (600 с)"
"$PY" sim/trajectory.py

echo "[3/7] статейная аппроксимация (product of marginals)"
"$PY" -m sim.run_analytic

echo "[4/7] FP-симуляция конъюнктивных клеток"
"$PY" sim/fp_sim.py

echo "[5/7] скоростной анализ (5/10/20 м/с)"
"$PY" sim/fp_speed_sweep.py

echo "[6/7] рисунки: траектория, tuning, статейные карты, FP, скорость"
"$PY" sim/plot_trajectory.py
"$PY" sim/make_figures.py
"$PY" sim/plot_fp.py
"$PY" sim/plot_speed.py

echo "[7/7] готово. См. data/fp_metrics.json, figures/fp_vs_analytic.png"
