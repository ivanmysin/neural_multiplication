"""Йенсен-разрыв при больших sigma БЕЗ NaN: малый dt (устойчивая FP-схема).

BrunelFokkerPlanck считает субшаги по sigma_ext в __init__, поэтому при dt=0.1
схема устойчива и для sigma=5..8. Смотрим |<B(V)> - B(<V>)| и вклад в частоту.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations.brunel_fp import BrunelFokkerPlanck

neuraltide.config.set_dtype(tf.float64)
DT = 0.1
HOLD = int(600 / DT)


def block(x, Mgb, av, vref=0.0):
    return 1.0 / (1.0 + Mgb * tf.exp(-av * (x - vref)))


def jensen_sigma(sigma, av=0.3, mu0=8.0, Mgb=1.0):
    """Один прогон: считаем <B(V)> по P и B(<V>)."""
    pop = BrunelFokkerPlanck(dt=DT, params={
        "tau_m": 20.0, "v_theta": 20.0, "v_reset": 10.0,
        "tau_rp": 2.0, "mu_0": mu0, "sigma_ext": sigma,
    }, grid_size=250, v_min=-60.0)
    state = pop.get_initial_state()
    integ = EulerIntegrator()
    zero = tf.zeros([1, 1], dtype=tf.float64)
    syn = {"I_syn": zero, "g_syn": zero}
    for _ in range(HOLD):
        state, _ = integ.step(pop, state, syn)
    P = state[0].numpy()[0]
    pr = float(state[1].numpy()[0, 0])
    V = pop._v_grid.numpy()[0]
    dV = pop.dV
    mass = P.sum() * dV + pr
    vmean = (V * P).sum() * dV / max(mass, 1e-12)
    std = np.sqrt((((V - vmean) ** 2) * P).sum() * dV / max(mass, 1e-12))
    Bv = 1.0 / (1.0 + Mgb * np.exp(-av * V))
    B_dist = (P * Bv).sum() * dV / max(mass, 1e-12)
    B_mean = 1.0 / (1.0 + Mgb * np.exp(-av * vmean))
    r = 1000.0 * float(pop.get_firing_rate(state).numpy()[0, 0]) / 1000.0
    return vmean, std, B_dist, B_mean, r, np.isfinite(P).all()


print(f"{'sigma':>5} {'<V>':>7} {'std':>6} {'<B(V)>':>8} {'B(<V>)':>8} {'ratio':>6} {'r(Hz)':>7} finite")
for sigma in [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]:
    for av in [0.3]:
        v, s, bd, bm, r, fin = jensen_sigma(sigma, av)
        print(f"{sigma:5.1f} {v:7.2f} {s:6.2f} {bd:8.4f} {bm:8.4f} "
              f"{bd/max(bm,1e-12):6.3f} {r:7.2f} {fin}")

print("\nТо же, крутой блок av=1.0:")
for sigma in [3.0, 4.0, 5.0, 6.0, 7.0]:
    v, s, bd, bm, r, fin = jensen_sigma(sigma, av=1.0)
    print(f"{sigma:5.1f} {v:7.2f} {s:6.2f} {bd:8.4f} {bm:8.4f} "
          f"{bd/max(bm,1e-12):6.3f} {r:7.2f} {fin}")
