"""f-I кривая при положительном B (стабильная адаптация) — проверка монотонности."""

import numpy as np
import tensorflow as tf

import neuraltide.config
from multiplier.config import MultiplierConfig
from multiplier.network import build_multiplier_network

neuraltide.config.set_dtype(tf.float64)
DT = 0.1
HOLD = int(150 / DT)
IEXTS = [0, 20, 40, 60, 80, 100, 120, 140]


def fI(B, wj, di):
    rs = []
    for Ie in IEXTS:
        cfg = MultiplierConfig(dt=DT, integrator="euler")
        cfg.g_BE = 0.0; cfg.g_AE_nmda = 0.0; cfg.g_EE = 0.0
        cfg.g_EPv = 0.0; cfg.g_PvE = 0.0
        cfg.E_neuron["B"] = {"value": B, "trainable": False}
        cfg.E_neuron["W_jump"] = {"value": wj, "trainable": False}
        cfg.E_neuron["Delta_I"] = {"value": di, "trainable": False}
        cfg.E_neuron["I_ext"] = {"value": Ie, "trainable": False}
        graph, net = build_multiplier_network(cfg)
        ts = tf.constant((np.arange(HOLD) * DT)[None, :, None], dtype=tf.float64)
        inp = graph.pack_inputs({
            "A": tf.zeros([1, HOLD, 1], dtype=tf.float64),
            "B": tf.zeros([1, HOLD, 1], dtype=tf.float64),
        })
        out = net(ts, inputs=inp)
        r = out.firing_rates["E"].numpy()[0, :, 0]
        rs.append(float(r[-int(HOLD * 0.4):].mean()))
    return rs


print("I_ext:              " + " ".join(f"{x:6.0f}" for x in IEXTS))
for label, B, wj, di in [
    ("B=-16 hippokamp ", -16.14, 19.0, 0.5),
    ("B=+2.73         ", 2.73, 19.0, 0.5),
    ("B=+2.73 wj=0    ", 2.73, 0.0, 0.5),
    ("B=+2.73 wj=2    ", 2.73, 2.0, 0.5),
    ("B=+2.73 wj=0 dI2", 2.73, 0.0, 2.0),
]:
    rs = fI(B, wj, di)
    print(f"{label} " + " ".join(f"{x:6.2f}" for x in rs) + "  Hz")
