"""Диагностика: частоты E при разных (A,B) с физиологическим Mg-блоком."""

import numpy as np
import tensorflow as tf

import neuraltide.config
from multiplier.config import MultiplierConfig
from multiplier.network import build_multiplier_network
from multiplier.objective import moving_average

neuraltide.config.set_dtype(tf.float64)

cfg = MultiplierConfig(dt=0.1, integrator="euler", E_B_override=2.73)
cfg.g_EE = 0.05
cfg.g_PvE = 0.1
graph, network = build_multiplier_network(cfg)

# steady-state protocol: each (A,B) held 200 ms, no gamma
cases = [(0, 0), (60, 0), (0, 60), (15, 15), (30, 30), (60, 60), (60, 15), (15, 60)]
dt = cfg.dt
hold = int(200 / dt)
T = hold * len(cases)
t = np.arange(T) * dt
a = np.zeros(T)
b = np.zeros(T)
for i, (A, B) in enumerate(cases):
    a[i * hold:(i + 1) * hold] = A
    b[i * hold:(i + 1) * hold] = B
inputs = graph.pack_inputs({
    "A": tf.constant(a[None, :, None], dtype=tf.float64),
    "B": tf.constant(b[None, :, None], dtype=tf.float64),
})
t_seq = tf.constant(t[None, :, None], dtype=tf.float64)
out = network(t_seq, inputs=inputs)
r = out.firing_rates["E"].numpy()[0, :, 0]
v = out.final_state[0][1].numpy()[0, 0]  # not per-segment; diagnostic only
w = int(round(1000 / 30 / dt))

print(f"{'A':>4} {'B':>4} | {'r_E (Hz)':>10} | {'A*B/100':>8}")
for i, (A, B) in enumerate(cases):
    seg = r[i * hold:(i + 1) * hold]
    steady = seg[-int(hold * 0.4):].mean()
    print(f"{A:4d} {B:4d} | {steady:10.3f} | {A*B/100:8.3f}")
