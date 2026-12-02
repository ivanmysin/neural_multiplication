"""Итоговый анализ: конъюнктивная (2D) селективность множителя.

Операциональное определение конъюнктивной клетки: ответ на conjunktion (A,B)
значимо больше, чем на каждый вход по отдельности, и это не объясняется
аддитивностью. Метрики:
  - conj_index = r(BOTH) / (r(A only) + r(B only) + eps)  ( >1 = супрааддитивность)
  - corr / R2 с A*B
Использует лучший forward-режим (gBE=2, gAE=5) на градуированной f-I по входу.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations import IzhikevichMeanField
from neuraltide.synapses import NMDASynapse, StaticSynapse

neuraltide.config.set_dtype(tf.float64)
DT = 0.1
HOLD = int(250 / DT)

# Тестируем пары, включая «только A», «только B», «оба»
A_LV = [0.0, 20.0, 40.0, 60.0, 80.0]
B_LV = [0.0, 20.0, 40.0, 60.0, 80.0]
CASES = [(a, b) for a in A_LV for b in B_LV]
TARGET = np.array([a * b for a, b in CASES], dtype=float)


def ones(n):
    return np.ones((n, 1)).tolist()


def build(gbe=2.0, gae=5.0, Iext=0.0):
    pop = IzhikevichMeanField(dt=DT, params={
        "V_rest": -66.5467924517774, "V_T": -32.89007207235856,
        "V_peak": 13.4, "V_reset": -51.2,
        "Cm": 157.0, "K": 0.20529689869515144,
        "A": 0.0002, "B": 2.73, "W_jump": 19.0,
        "Delta_I": 2.0, "I_ext": Iext,
    })
    g = NetworkGraph(dt=DT)
    g.declare_input("A", 1)
    g.declare_input("B", 1)
    g.add_population("E", pop)
    g.add_synapse("B->E", StaticSynapse(
        n_pre=1, n_post=1, dt=DT,
        params={"gsyn_max": gbe, "pconn": ones(1), "e_r": 1.68}), src="B", tgt="E")
    g.add_synapse("A->E", NMDASynapse(
        n_pre=1, n_post=1, dt=DT,
        params={"gsyn_max_nmda": gae, "tau1_nmda": 2.0, "tau2_nmda": 20.0,
                "Mgb": 1.0, "av_nmda": 0.06, "pconn_nmda": ones(1),
                "e_r_nmda": 1.68, "v_ref": 0.0}), src="A", tgt="E")
    g.validate()
    return g, NetworkRNN(g, integrator=EulerIntegrator(), integration_mode="network")


def evaluate(gbe=2.0, gae=5.0, Iext=0.0):
    g, net = build(gbe, gae, Iext)
    T = HOLD * len(CASES)
    a = np.zeros(T); b = np.zeros(T)
    for i, (A, B) in enumerate(CASES):
        a[i * HOLD:(i + 1) * HOLD] = A
        b[i * HOLD:(i + 1) * HOLD] = B
    inp = g.pack_inputs({
        "A": tf.constant(a[None, :, None], dtype=tf.float64),
        "B": tf.constant(b[None, :, None], dtype=tf.float64)})
    ts = tf.constant((np.arange(T) * DT)[None, :, None], dtype=tf.float64)

    @tf.function(reduce_retracing=True)
    def go():
        return net(ts, inputs=inp, training=False).firing_rates["E"]

    r = go().numpy()[0, :, 0]
    return np.array([r[i * HOLD:(i + 1) * HOLD][-int(HOLD * 0.4):].mean()
                     for i in range(len(CASES))])


vals = evaluate()
X = TARGET
y = vals
nA, nB = len(A_LV), len(B_LV)
grid = y.reshape(nA, nB)

print("Матрица r_E (строки A, столбцы B):")
print("        B=" + " ".join(f"{b:7.0f}" for b in B_LV))
for i, a in enumerate(A_LV):
    print(f"  A={a:4.0f}: " + " ".join(f"{grid[i, j]:7.2f}" for j in range(nB)))

corr = float(np.corrcoef(X, y)[0, 1])
gain = float((X @ y) / (X @ X + 1e-12))
r2 = 1 - np.sum((y - gain * X) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12)

# Конъюнктивный индекс: диагональные (оба высоки) vs осевые (только один)
conj = []
for i in range(1, nA):
    for j in range(1, nB):
        both = grid[i, j]
        a_only = grid[i, 0]
        b_only = grid[0, j]
        conj.append(both / (a_only + b_only + 1e-9))
conj = np.array(conj)

print(f"\ncorr(r_E, A*B) = {corr:.4f}")
print(f"R2 (single gain) = {r2:.4f}")
print(f"conj_index (BOTH/(A+B)): median={np.median(conj):.3f}, "
      f"mean={conj.mean():.3f}, >1 fraction={np.mean(conj > 1):.2f}")
print("  (conj_index > 1 => супрааддитивность = конъюнктивность;")
print("   = 1 => чисто аддитивно; < 1 => суббаддитивно)")
