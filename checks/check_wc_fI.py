"""Решающий тест: градуирована ли f-I у Wilson-Cowan и даёт ли она произведение.

1) f-I кривая WC (без входов, скан I_ext) — монотонна/градуирована?
2) С гейтированной проводимостью через activity E: I_gate = g_AE*A*E (собственный
   синапс, зависящий от E) — но проще проверить линейную аддитивную модель и
   показать, что произведение НЕ воспроизводится без гейта (контроль).
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations import WilsonCowan
from neuraltide.synapses import SecondOrderSynapse

neuraltide.config.set_dtype(tf.float64)
DT = 0.1
HOLD = int(200 / DT)


def ones(n):
    return np.ones((n, 1)).tolist()


# 1) f-I кривая
print("WC f-I (a=4, theta=1, w=0):")
for theta in [0.5, 1.0, 1.5]:
    rs = []
    for Ie in [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]:
        pop = WilsonCowan(dt=DT, params={
            "tau": 10.0, "a": 4.0, "theta": theta, "w": 0.0,
            "I_ext": Ie, "max_rate": 100.0,
        })
        g = NetworkGraph(dt=DT)
        g.add_population("E", pop)
        # need an input synapse? NetworkRNN may require it; use declare_input with 0
        g.declare_input("zero", 1)
        g.add_synapse("z->E", SecondOrderSynapse(
            n_pre=1, n_post=1, dt=DT,
            params={"gsyn_max": 0.0, "tau1": 1.0, "tau2": 3.0,
                    "pconn": ones(1), "e_r": 1.0}), src="zero", tgt="E")
        net = NetworkRNN(g, integrator=EulerIntegrator())
        ts = tf.constant((np.arange(HOLD) * DT)[None, :, None], dtype=tf.float64)
        inp = g.pack_inputs({"zero": tf.zeros([1, HOLD, 1], dtype=tf.float64)})
        r = net(ts, inputs=inp).firing_rates["E"].numpy()[0, :, 0]
        rs.append(float(r[-int(HOLD * 0.4):].mean()))
    print(f"  theta={theta}: " + " ".join(f"{x:6.1f}" for x in rs) + " Hz")
print("  I_ext:        " + " ".join(f"{x:6.1f}" for x in [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]))
