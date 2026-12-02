"""Гейт на размерной Ижикевич-популяции, но правильные масштабы проводимостей.

f-I по синаптическому входу градуирована (check_rate_drive.py). Проверяем
произведение: B->E AMPA (субпорог), A->E NMDA (гейт), сканируем (A,B).
"""

import itertools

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
CASES = [(a, b) for a in np.linspace(0, 80, 5) for b in np.linspace(0, 80, 5)]
TARGET = np.array([a * b for a, b in CASES], dtype=float)


def ones(n):
    return np.ones((n, 1)).tolist()


def build(gbe, gae, Mgb, av, vref, Iext=0.0):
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
                "Mgb": Mgb, "av_nmda": av, "pconn_nmda": ones(1),
                "e_r_nmda": 1.68, "v_ref": vref}), src="A", tgt="E")
    g.validate()
    return g, NetworkRNN(g, integrator=EulerIntegrator(), integration_mode="network")


def evaluate(gbe, gae, Mgb, av, vref, Iext=0.0):
    g, net = build(gbe, gae, Mgb, av, vref, Iext)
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


def stats(vals):
    X = TARGET; y = vals
    if not np.all(np.isfinite(y)):
        return None
    gain = float((X @ y) / (X @ X + 1e-12))
    pred = gain * X
    r2 = 1 - np.sum((y - pred) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12)
    corr = float(np.corrcoef(X, y)[0, 1]) if np.std(y) > 1e-12 else 0.0
    zero = [i for i, (a, b) in enumerate(CASES) if a == 0 or b == 0]
    return corr, r2, float(np.mean(y[zero])), float(y.max())


best = None
print(f"{'gBE':>5} {'gAE':>5} {'Mgb':>5} {'av':>4} {'vref':>5} {'Ie':>4} | {'corr':>6} {'R2':>6} {'base':>6} {'max':>6}")
for gbe, gae, Mgb, av, vref in itertools.product(
    [1.0, 2.0, 4.0], [5.0, 10.0, 20.0], [1.0, 3.0], [0.06, 0.15], [0.0, 0.3]
):
    st = stats(evaluate(gbe, gae, Mgb, av, vref))
    if st is None:
        continue
    c, r2, base, mx = st
    print(f"{gbe:5.1f} {gae:5.0f} {Mgb:5.1f} {av:4.2f} {vref:5.1f} {0:4.0f} | "
          f"{c:6.3f} {r2:6.3f} {base:6.2f} {mx:6.2f}", flush=True)
    if mx > 1.0:
        key = (r2, -base)
        if best is None or key > best[0]:
            best = (key, gbe, gae, Mgb, av, vref, c, r2, base, mx)

if best:
    _, gbe, gae, Mgb, av, vref, c, r2, base, mx = best
    print(f"\nBEST: gBE={gbe} gAE={gae} Mgb={Mgb} av={av} vref={vref} -> "
          f"corr={c:.3f} R2={r2:.3f} base={base:.2f} max={mx:.2f}")
else:
    print("no finite config")
