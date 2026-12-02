"""Forward-only скан режима (compiled): (I_ext, g_BE, g_AE) -> качество умножения."""

import itertools

import numpy as np
import tensorflow as tf

import neuraltide.config
from multiplier.config import MultiplierConfig
from multiplier.network import build_multiplier_network

neuraltide.config.set_dtype(tf.float64)

DT = 0.1
HOLD = int(150 / DT)
PEAK_A, PEAK_B = 60.0, 60.0
A_vals = np.linspace(0.0, PEAK_A, 5)
B_vals = np.linspace(0.0, PEAK_B, 5)
CASES = [(a, b) for a in A_vals for b in b_vals] if False else [(a, b) for a in A_vals for b in B_vals]
TARGET = np.array([a * b for a, b in CASES])


def build_inputs(graph, cfg):
    T = HOLD * len(CASES)
    a = np.zeros(T); b = np.zeros(T)
    for i, (A, B) in enumerate(CASES):
        a[i * HOLD:(i + 1) * HOLD] = A
        b[i * HOLD:(i + 1) * HOLD] = B
    return graph.pack_inputs({
        "A": tf.constant(a[None, :, None], dtype=tf.float64),
        "B": tf.constant(b[None, :, None], dtype=tf.float64),
    })


def make_eval(cfg):
    graph, net = build_multiplier_network(cfg)
    inputs = build_inputs(graph, cfg)
    T = HOLD * len(CASES)
    ts = tf.constant((np.arange(T) * DT)[None, :, None], dtype=tf.float64)

    @tf.function(reduce_retracing=True)
    def run():
        return net(ts, inputs=inputs, training=False).firing_rates["E"]

    return run


def score(vals):
    X = TARGET.ravel()
    y = vals
    gain = float((X @ y) / (X @ X + 1e-12))
    pred = gain * X
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2) + 1e-12
    r2 = 1 - ss_res / ss_tot
    corr = float(np.corrcoef(X, y)[0, 1]) if np.std(y) > 1e-12 else 0.0
    zero_idx = [i for i, (a, b) in enumerate(CASES) if a == 0 or b == 0]
    baseline = float(np.mean(vals[zero_idx]))
    return corr, r2, baseline, float(vals.max()), gain, vals


print(f"{'I_ext':>6} {'g_BE':>5} {'g_AE':>5} | {'corr':>6} {'R2':>6} {'base':>6} {'max':>6}")
best = None
for I_ext, g_BE, g_AE in itertools.product(
    [10.0, 30.0, 60.0, 100.0], [1.0, 2.0, 3.0], [30.0, 60.0, 100.0, 200.0]
):
    cfg = MultiplierConfig(dt=DT, integrator="euler", E_B_override=2.73)
    cfg.g_BE, cfg.g_AE_nmda = g_BE, g_AE
    cfg.g_EE = 0.0; cfg.g_EPv = 0.0; cfg.g_PvE = 0.0
    cfg.E_neuron["Delta_I"] = {"value": 0.5, "trainable": False}
    cfg.E_neuron["I_ext"] = {"value": I_ext, "trainable": False}
    try:
        run = make_eval(cfg)
        r = run().numpy()[0, :, 0]
    except Exception as e:  # noqa: BLE001
        print(f"{I_ext:6.0f} {g_BE:5.1f} {g_AE:5.0f} | FAIL {type(e).__name__}")
        continue
    if not np.all(np.isfinite(r)):
        continue
    vals = np.array([
        r[i * HOLD:(i + 1) * HOLD][-int(HOLD * 0.4):].mean() for i in range(len(CASES))
    ])
    corr, r2, base, mx, gain, _ = score(vals)
    print(f"{I_ext:6.0f} {g_BE:5.1f} {g_AE:5.0f} | {corr:6.3f} {r2:6.3f} "
          f"{base:6.2f} {mx:6.2f}", flush=True)
    if mx > 1.0:
        key = (r2, -base)
        if best is None or key > best[0]:
            best = (key, I_ext, g_BE, g_AE, corr, r2, base, mx, gain)

if best:
    _, I_ext, g_BE, g_AE, corr, r2, base, mx, gain = best
    print(f"\nBEST: I_ext={I_ext}, g_BE={g_BE}, g_AE={g_AE} -> R2={r2:.3f} "
          f"corr={corr:.3f} base={base:.2f} max={mx:.2f} gain={gain:.4f}")
