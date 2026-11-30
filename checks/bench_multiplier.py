"""Compiled-mode speed only (eager gradient through tf.scan is pathologically slow)."""

import time

import numpy as np
import tensorflow as tf

import neuraltide.config
from multiplier.config import MultiplierConfig
from multiplier.task import make_task, von_mises_tuning, linear_distance_tuning
from multiplier.optimize import build_problem

neuraltide.config.set_dtype(tf.float64)
fA = von_mises_tuning(0.0, 2.0)
fB = linear_distance_tuning(1.0)


def bench(dt, n_theta, n_d, hold_ms, label):
    cfg = MultiplierConfig(dt=dt)
    pairs = [[t, d] for t in np.linspace(0, 360, n_theta, endpoint=False)
             for d in np.linspace(0.2, 1.0, n_d)]
    task = make_task(pairs, fA, fB, dt=dt, hold_ms=hold_ms,
                     n_A=cfg.n_A, n_B=cfg.n_B, n_E=cfg.n_E)
    prob, space, net = build_problem(cfg, task, compiled=True)
    n_steps = task.t_seq.shape[1]
    t0 = time.perf_counter(); ev = prob.evaluate(); t_first = time.perf_counter() - t0
    t0 = time.perf_counter(); ev = prob.evaluate(); t_eval = time.perf_counter() - t0
    t0 = time.perf_counter(); ev, g = prob.value_and_gradient(); t_grad = time.perf_counter() - t0
    t0 = time.perf_counter(); ev, g = prob.value_and_gradient(); t_grad2 = time.perf_counter() - t0
    print(f"{label}: steps={n_steps} pairs={len(pairs)} "
          f"first={t_first:.2f}s eval={t_eval:.2f}s grad={t_grad:.2f}s grad2={t_grad2:.2f}s "
          f"loss={ev.loss:.4f}", flush=True)


bench(0.1, 2, 1, 40.0, "compiled-small")
bench(0.1, 4, 2, 80.0, "compiled-mod  ")
