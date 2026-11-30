"""Compare integrator/mode gradient speed (compiled) on a small task."""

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
pairs = [[0.0, 0.5], [120.0, 0.9]]


def bench(integrator, mode, dt=0.1, hold_ms=40.0):
    cfg = MultiplierConfig(dt=dt, integrator=integrator, integration_mode=mode)
    task = make_task(pairs, fA, fB, dt=dt, hold_ms=hold_ms,
                     n_A=cfg.n_A, n_B=cfg.n_B, n_E=cfg.n_E)
    prob, space, net = build_problem(cfg, task, compiled=True)
    n = task.t_seq.shape[1]
    prob.evaluate()                      # compile forward
    prob.value_and_gradient()            # compile gradient
    t0 = time.perf_counter(); ev, g = prob.value_and_gradient(); tg = time.perf_counter() - t0
    t0 = time.perf_counter(); ev = prob.evaluate(); te = time.perf_counter() - t0
    print(f"{integrator:5s}/{mode:7s} steps={n} eval={te:.2f}s grad={tg:.2f}s "
          f"loss={ev.loss:.4f}", flush=True)


for integ, mode in [("rk4", "network"), ("euler", "network"),
                    ("euler", "split"), ("heun", "network"), ("heun", "split")]:
    bench(integ, mode)
