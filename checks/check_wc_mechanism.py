"""Проверка глубже: строим множитель на градуированной f-I.

Ключевой вопрос: можно ли получить произведение, если f-I линейна?
Здесь — ДВА механизма на WC:
 (A) аддитивный (A и B просто складываются) — контроль, произведение НЕ выйдет;
 (B) гейтированный: NMDA от A, Mg-блок по активности E (подкласс WC с v_mean=E).
Показывает, что на градуированной f-I гейтинг даёт произведение, а аддитивность — нет.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations import WilsonCowan
from neuraltide.synapses import NMDASynapse, SecondOrderSynapse

neuraltide.config.set_dtype(tf.float64)
DT = 0.1
HOLD = int(250 / DT)


class WilsonCowanVGated(WilsonCowan):
    """WC + v_mean = E (нормированная активность) для NMDA Mg-блока."""

    def observables(self, state):
        base = super().observables(state)
        base["v_mean"] = state[0]  # E in [0,1] -> gate
        return base


CASES = [(a, b) for a in np.linspace(0, 60, 5) for b in np.linspace(0, 60, 5)]
TARGET = np.array([a * b for a, b in CASES], dtype=float)


def ones(n):
    return np.ones((n, 1)).tolist()


def build(mode, gae=6.0, theta=1.0, gbe=1.0, av=6.0, vref=0.3, Mgb=1.0):
    g = NetworkGraph(dt=DT)
    g.declare_input("A", 1)
    g.declare_input("B", 1)
    cls = WilsonCowanVGated if mode == "gated" else WilsonCowan
    E = cls(dt=DT, params={
        "tau": 10.0, "a": 4.0, "theta": theta, "w": 0.0,
        "I_ext": 0.0, "max_rate": 100.0,
    })
    g.add_population("E", E)
    if mode == "additive":
        for nm, src, gmax in [("B->E", "B", gbe), ("A->E", "A", gae)]:
            g.add_synapse(nm, SecondOrderSynapse(
                n_pre=1, n_post=1, dt=DT,
                params={"gsyn_max": gmax, "tau1": 1.0, "tau2": 3.0,
                        "pconn": ones(1), "e_r": 1.0}), src=src, tgt="E")
    else:  # gated: B->E AMPA, A->E NMDA (gate on E)
        g.add_synapse("B->E", SecondOrderSynapse(
            n_pre=1, n_post=1, dt=DT,
            params={"gsyn_max": gbe, "tau1": 1.0, "tau2": 3.0,
                    "pconn": ones(1), "e_r": 1.0}), src="B", tgt="E")
        g.add_synapse("A->E", NMDASynapse(
            n_pre=1, n_post=1, dt=DT,
            params={"gsyn_max_nmda": gae, "tau1_nmda": 2.0, "tau2_nmda": 20.0,
                    "Mgb": Mgb, "av_nmda": av, "pconn_nmda": ones(1),
                    "e_r_nmda": 1.0, "v_ref": vref}), src="A", tgt="E")
    g.validate()
    return g, NetworkRNN(g, integrator=EulerIntegrator())


def evaluate(mode, **kw):
    g, net = build(mode, **kw)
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
    vals = np.array([r[i * HOLD:(i + 1) * HOLD][-int(HOLD * 0.4):].mean()
                     for i in range(len(CASES))])
    return vals


def stats(vals):
    X = TARGET; y = vals
    gain = float((X @ y) / (X @ X + 1e-12))
    pred = gain * X
    r2 = 1 - np.sum((y - pred) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12)
    corr = float(np.corrcoef(X, y)[0, 1]) if np.std(y) > 1e-12 else 0.0
    zero = [i for i, (a, b) in enumerate(CASES) if a == 0 or b == 0]
    return corr, r2, float(np.mean(y[zero])), float(y.max())


print("=== A) АДДИТИВНЫЙ контроль (A+B складываются) ===")
for gbe, gae in [(1, 3), (1, 6), (2, 6)]:
    v = evaluate("additive", gbe=gbe, gae=gae)
    c, r2, base, mx = stats(v)
    print(f"  gBE={gbe} gAE={gae}: corr={c:.3f} R2={r2:.3f} base={base:.2f} max={mx:.2f}")

print("=== B) ГЕЙТИРОВАННЫЙ (NMDA, gate=E) ===")
for gbe, gae, av, vref in [(1, 6, 6, 0.3), (2, 6, 6, 0.3), (1, 10, 6, 0.5),
                           (2, 10, 8, 0.5), (0.5, 10, 6, 0.5)]:
    v = evaluate("gated", gbe=gbe, gae=gae, av=av, vref=vref)
    c, r2, base, mx = stats(v)
    print(f"  gBE={gbe} gAE={gae} av={av} vref={vref}: corr={c:.3f} R2={r2:.3f} "
          f"base={base:.2f} max={mx:.2f}")
