"""Compare analytic gradient (value_and_gradient) vs central finite differences."""

import numpy as np
import tensorflow as tf

import neuraltide.config
from multiplier.config import MultiplierConfig
from multiplier.network import build_multiplier_network
from multiplier.task import make_task, von_mises_tuning, linear_distance_tuning
from multiplier.objective import ProductObjective
from neuraltide.optimization import CalibrationProblem, ParameterSpace

neuraltide.config.set_dtype(tf.float64)

cfg = MultiplierConfig(dt=0.1, integrator="euler")
graph, network = build_multiplier_network(cfg)
fA = von_mises_tuning(0.0, 2.0)
fB = linear_distance_tuning(1.0)
task = make_task([[0.0, 0.6]], fA, fB, dt=cfg.dt, hold_ms=30.0,
                 n_A=cfg.n_A, n_B=cfg.n_B, n_E=cfg.n_E)
inputs = graph.pack_inputs({"A": tf.constant(task.rates_A), "B": tf.constant(task.rates_B)})
obj = ProductObjective(task.target, task.mask, int(round(1000 / 30 / cfg.dt)))
space = ParameterSpace.from_network(network)
problem = CalibrationProblem(network, space, task.t_seq, inputs=inputs, objective=obj)

phi0 = np.asarray(problem.pack())
ev, g = problem.value_and_gradient(phi0)
g = np.asarray(g)
print(f"loss={ev.loss:.6f}, n_params={len(phi0)}")
print(f"{'name':32s} {'analytic':>14s} {'FD':>14s} {'rel_err':>10s}")
names = space.trainable_names
for i in range(len(phi0)):
    h = 1e-6 * max(1.0, abs(phi0[i]))
    p_plus = phi0.copy(); p_plus[i] += h
    p_minus = phi0.copy(); p_minus[i] -= h
    fp = problem.evaluate(p_plus).loss
    fm = problem.evaluate(p_minus).loss
    fd = (fp - fm) / (2 * h)
    rel = abs(g[i] - fd) / max(abs(fd), 1e-12)
    print(f"{names[i]:32s} {g[i]:14.6e} {fd:14.6e} {rel:10.3e}")
