"""Чистый тест: r_E как функция входной частоты (синаптический драйв, не I_ext).

Одна популяция IzhikevichMeanField, постоянный вход через StaticSynapse.
Сканируем входную частоту -> выходную. Монотонно/градуировано?
Тест в размерном режиме (hippocampome) и безразмерном.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations import IzhikevichMeanField
from neuraltide.synapses import StaticSynapse

neuraltide.config.set_dtype(tf.float64)
DT = 0.1
HOLD = int(200 / DT)
RATES = [0, 10, 20, 30, 40, 60, 80, 100, 150]


def ones(n):
    return np.ones((n, 1)).tolist()


def run_dim(g_in):
    pop = IzhikevichMeanField(dt=DT, params={
        "V_rest": -66.5467924517774, "V_T": -32.89007207235856,
        "V_peak": 13.4, "V_reset": -51.2,
        "Cm": 157.0, "K": 0.20529689869515144,
        "A": 0.0002, "B": 2.73, "W_jump": 19.0,
        "Delta_I": 10.0, "I_ext": 0.0,
    })
    g = NetworkGraph(dt=DT)
    g.declare_input("in", 1)
    g.add_population("E", pop)
    g.add_synapse("in->E", StaticSynapse(
        n_pre=1, n_post=1, dt=DT,
        params={"gsyn_max": g_in, "pconn": ones(1), "e_r": 1.68}), src="in", tgt="E")
    net = NetworkRNN(g, integrator=EulerIntegrator(), integration_mode="network")

    T = HOLD * len(RATES)
    r_in = np.repeat(np.array(RATES, dtype=float), HOLD)
    inp = g.pack_inputs({"in": tf.constant(r_in[None, :, None], dtype=tf.float64)})
    ts = tf.constant((np.arange(T) * DT)[None, :, None], dtype=tf.float64)
    r = net(ts, inputs=inp).firing_rates["E"].numpy()[0, :, 0]
    return [float(r[i * HOLD:(i + 1) * HOLD][-int(HOLD * 0.4):].mean())
            for i in range(len(RATES))]


print("Размерный режим (MEC LV, B=2.73), скан входной частоты:")
print("  g_in | " + " ".join(f"{x:6.0f}" for x in RATES))
for g_in in [0.5, 1.0, 2.0, 4.0]:
    out = run_dim(g_in)
    print(f"  {g_in:4.1f} | " + " ".join(f"{x:6.1f}" for x in out))
print("  (числа = r_E в Гц для входной частоты из шапки)")
