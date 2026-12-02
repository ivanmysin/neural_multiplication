"""Скан режима вокруг рабочей точки I_ext (градуированный участок f-I)."""

import itertools

import numpy as np
import tensorflow as tf

import neuraltide.config
from multiplier.config import MultiplierConfig
from multiplier.network import build_multiplier_network

neuraltide.config.set_dtype(tf.float64)

DT = 0.1
HOLD = int(150 / DT)
A_vals = np.linspace(0.0, 80.0, 5)
B_vals = np.linspace(0.0, 80.0, 5)
CASES = [(a, b) for a in A_vals for b in B_vals]
TARGET = np.array([a * b for a, b in CASES])


def run_cfg(cfg):
    graph, net = build_multiplier_network(cfg)
    T = HOLD * len(CASES)
    a = np.zeros(T); b = np.zeros(T)
    for i, (A, B) in enumerate(CASES):
        a[i * HOLD:(i + 1) * HOLD] = A
        b[i * HOLD:(i + 1) * HOLD] = B
    inputs = graph.pack_inputs({
        "A": tf.constant(a[None, :, None], dtype=tf.float64),
        "B": tf.constant(b[None, :, None], dtype=tf.float64),
    })
    ts = tf.constant((np.arange(T) * DT)[None, :, None], dtype=tf.float64)

    @tf.function(reduce_retracing=True)
    def go():
        return net(ts, inputs=inputs, training=False).firing_rates["E"]

    r = go().numpy()[0, :, 0]
    return np.array([r[i * HOLD:(i + 1) * HOLD][-int(HOLD * 0.4):].mean()
                     for i in range(len(CASES))])


def score(vals):
    X = TARGET.ravel(); y = vals
    gain = float((X @ y) / (X @ X + 1e-12))
    pred = gain * X
    r2 = 1 - np.sum((y - pred) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12)
    corr = float(np.corrcoef(X, y)[0, 1]) if np.std(y) > 1e-12 else 0.0
    zero_idx = [i for i, (a, b) in enumerate(CASES) if a == 0 or b == 0]
    return corr, r2, float(np.mean(vals[zero_idx])), float(vals.max())


print(f"{'I_ext':>6} {'g_BE':>5} {'g_AE':>5} {'dI':>4} | {'corr':>6} {'R2':>6} {'base':>6} {'max':>6}")
best = None
for I_ext, g_BE, g_AE, di in itertools.product(
    [80.0, 95.0, 110.0, 120.0], [1.0, 2.0, 4.0], [40.0, 80.0, 150.0], [0.5, 2.0]
):
    cfg = MultiplierConfig(dt=DT, integrator="euler", E_B_override=2.73)
    cfg.g_BE, cfg.g_AE_nmda = g_BE, g_AE
    cfg.g_EE = 0.0; cfg.g_EPv = 0.0; cfg.g_PvE = 0.0
    cfg.E_neuron["Delta_I"] = {"value": di, "trainable": False}
    cfg.E_neuron["I_ext"] = {"value": I_ext, "trainable": False}
    try:
        vals = run_cfg(cfg)
    except Exception as e:  # noqa: BLE001
        continue
    if not np.all(np.isfinite(vals)):
        continue
    corr, r2, base, mx = score(vals)
    print(f"{I_ext:6.0f} {g_BE:5.1f} {g_AE:5.0f} {di:4.1f} | {corr:6.3f} {r2:6.3f} "
          f"{base:6.2f} {mx:6.2f}", flush=True)
    if mx > 1.0 and base < 0.3 * mx:
        key = (r2, -base)
        if best is None or key > best[0]:
            best = (key, I_ext, g_BE, g_AE, di, corr, r2, base, mx)

if best:
    _, I_ext, g_BE, g_AE, di, corr, r2, base, mx = best
    print(f"\nBEST: I_ext={I_ext}, g_BE={g_BE}, g_AE={g_AE}, dI={di} -> "
          f"R2={r2:.3f} corr={corr:.3f} base={base:.2f} max={mx:.2f}")
else:
    print("\nNo configuration with base < 0.3*max and max>1 Hz")
