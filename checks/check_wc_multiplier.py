"""Wilson-Cowan множитель: чистый NMDA-гейтинг, база подавлена.

Проверяет гипотезу: с градуированной f-I (сигмоида) NMDA-гейтинг даёт
произведение r_E ∝ A*B при базе ~0. Подбирает параметры forward-only.
"""

import itertools

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations import WilsonCowan
from neuraltide.synapses import NMDASynapse, SecondOrderSynapse

neuraltide.config.set_dtype(tf.float64)

DT = 0.1
HOLD = int(200 / DT)
PEAK_A = 60.0


def make_cases(nA=5, nB=5, peak=60.0):
    A = np.linspace(0, peak, nA)
    B = np.linspace(0, peak, nB)
    return [(a, b) for a in A for b in B]


CASES = make_cases()
TARGET = np.array([a * b for a, b in CASES], dtype=float)


def ones(n):
    return np.ones((n, 1)).tolist()


def build(gbe, gae, theta, wrec, nmda_vref=0.0, nmda_av=0.06):
    g = NetworkGraph(dt=DT)
    g.declare_input("A", 1)
    g.declare_input("B", 1)
    E = WilsonCowan(dt=DT, params={
        "tau": 10.0, "a": 4.0, "theta": theta, "w": wrec,
        "I_ext": 0.0, "max_rate": 100.0,
    })
    g.add_population("E", E)
    g.add_synapse("B->E", SecondOrderSynapse(
        n_pre=1, n_post=1, dt=DT,
        params={"gsyn_max": gbe, "tau1": 1.0, "tau2": 3.0,
                "pconn": ones(1), "e_r": 1.0},
    ), src="B", tgt="E")
    g.add_synapse("A->E", NMDASynapse(
        n_pre=1, n_post=1, dt=DT,
        params={"gsyn_max_nmda": gae, "tau1_nmda": 2.0, "tau2_nmda": 40.0,
                "Mgb": 1.0, "av_nmda": nmda_av, "pconn_nmda": ones(1),
                "e_r_nmda": 1.0, "v_ref": nmda_vref},
    ), src="A", tgt="E")
    g.validate()
    return g, NetworkRNN(g, integrator=EulerIntegrator())


def eval_cfg(gbe, gae, theta, wrec, vref=0.0, av=0.06):
    g, net = build(gbe, gae, theta, wrec, vref, av)
    T = HOLD * len(CASES)
    a = np.zeros(T); b = np.zeros(T)
    for i, (A, B) in enumerate(CASES):
        a[i * HOLD:(i + 1) * HOLD] = A
        b[i * HOLD:(i + 1) * HOLD] = B
    inp = g.pack_inputs({
        "A": tf.constant(a[None, :, None], dtype=tf.float64),
        "B": tf.constant(b[None, :, None], dtype=tf.float64),
    })
    ts = tf.constant((np.arange(T) * DT)[None, :, None], dtype=tf.float64)

    @tf.function(reduce_retracing=True)
    def go():
        return net(ts, inputs=inp, training=False).firing_rates["E"]

    r = go().numpy()[0, :, 0]
    return np.array([r[i * HOLD:(i + 1) * HOLD][-int(HOLD * 0.4):].mean()
                     for i in range(len(CASES))])


def score(vals):
    X = TARGET; y = vals
    gain = float((X @ y) / (X @ X + 1e-12))
    pred = gain * X
    r2 = 1 - np.sum((y - pred) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12)
    corr = float(np.corrcoef(X, y)[0, 1]) if np.std(y) > 1e-12 else 0.0
    zero = [i for i, (a, b) in enumerate(CASES) if a == 0 or b == 0]
    base = float(np.mean(y[zero]))
    return corr, r2, base, float(y.max()), gain


print(f"{'gBE':>4} {'gAE':>4} {'theta':>5} {'w':>4} {'vref':>4} | {'corr':>6} {'R2':>6} {'base':>6} {'max':>6}")
best = None
for gbe, gae, theta, wrec, vref in itertools.product(
    [0.5, 1.0, 2.0, 3.0], [3.0, 6.0, 10.0], [1.0, 1.5, 2.0], [0.0, 0.4], [0.0, 0.3]
):
    try:
        vals = eval_cfg(gbe, gae, theta, wrec, vref)
    except Exception:
        continue
    if not np.all(np.isfinite(vals)):
        continue
    corr, r2, base, mx, gain = score(vals)
    print(f"{gbe:4.1f} {gae:4.0f} {theta:5.2f} {wrec:4.1f} {vref:4.1f} | "
          f"{corr:6.3f} {r2:6.3f} {base:6.2f} {mx:6.2f}", flush=True)
    if mx > 1.0:
        key = (r2, -base)
        if best is None or key > best[0]:
            best = (key, gbe, gae, theta, wrec, vref, corr, r2, base, mx, gain)

if best:
    _, gbe, gae, theta, wrec, vref, corr, r2, base, mx, gain = best
    print(f"\nBEST: gBE={gbe}, gAE={gae}, theta={theta}, w={wrec}, vref={vref} -> "
          f"corr={corr:.3f} R2={r2:.3f} base={base:.2f} max={mx:.2f} gain={gain:.5f}")
