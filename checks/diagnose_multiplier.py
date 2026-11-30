"""Диагностика: поведение множителя при текущих параметрах (без оптимизации).

Показывает readout E vs целевое произведение по сегментам — стартовая точка
для оптимизации. Использует compiled evaluate для скорости.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from multiplier.config import MultiplierConfig
from multiplier.task import make_task, von_mises_tuning, linear_distance_tuning
from multiplier.optimize import build_problem, evaluate_product

neuraltide.config.set_dtype(tf.float64)

cfg = MultiplierConfig(dt=0.1)
fA = von_mises_tuning(0.0, 2.0)
fB = linear_distance_tuning(1.0)
pairs = [[t, d] for t in [0, 90, 180, 270] for d in [0.3, 0.7, 1.0]]
task = make_task(pairs, fA, fB, dt=cfg.dt, hold_ms=100.0,
                 n_A=cfg.n_A, n_B=cfg.n_B, n_E=cfg.n_E)

problem, space, network = build_problem(cfg, task, compiled=True)
m = evaluate_product(problem, task)
print("pair (theta, d) | target_product | E_readout")
for (x, y), p, t in zip(task.pairs, m["pred_seg"], m["targ_seg"]):
    print(f"  ({x:5.0f},{y:4.2f})   |   {t:8.3f}     |  {p:8.3f}")
print(f"corr={m['corr']:.4f} R2={m['r2']:.4f} rmse={m['rmse']:.4f}")
print(f"loss={problem.evaluate().loss:.4f}")
