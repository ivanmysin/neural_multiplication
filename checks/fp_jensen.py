"""Йенсен-разрыв: <B(V)> по распределению vs B(<V>).

Brunel FP даёт P(V) на сетке. Считаем:
  <B>   = ∫ P(V) B(V) dV / ∫ P(V) dV      (правильно: матожидание проводимости)
  B(<V>)= B(∫ V P dV / ∫ P dV)            (неверно: блок от среднего)
для разных режимов (mu_0) и разных крутизн блока (av).
Показывает, что <B> != B(<V>) и насколько.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations.brunel_fp import BrunelFokkerPlanck

neuraltide.config.set_dtype(tf.float64)
DT = 0.5
HOLD = int(1200 / DT)


def final_distribution(mu0, sigma=3.0):
    pop = BrunelFokkerPlanck(dt=DT, params={
        "tau_m": 20.0, "v_theta": 20.0, "v_reset": 10.0,
        "tau_rp": 2.0, "mu_0": float(mu0), "sigma_ext": sigma,
    }, grid_size=300, v_min=-60.0)
    state = pop.get_initial_state()
    zero = tf.zeros([1, 1], dtype=tf.float64)
    syn = {"I_syn": zero, "g_syn": zero}
    integ = EulerIntegrator()
    for _ in range(HOLD):
        state, _ = integ.step(pop, state, syn)
    P = state[0].numpy()[0]
    pr = float(state[1].numpy()[0, 0])
    V = pop._v_grid.numpy()[0]
    dV = pop.dV
    return V, P, pr, dV


def block(V, av, vref, Mgb):
    return 1.0 / (1.0 + Mgb * np.exp(-av * (V - vref)))


print("Распределение P(V) и Йенсен-разрыв для разных mu_0:")
print(f"{'mu0':>4} | {'<V>':>7} {'std(V)':>7} | "
      f"{'<B> av=.06':>10} {'B(<V>)':>8} {'ratio':>6} | "
      f"{'<B> av=.3':>9} {'B(<V>)':>8} {'ratio':>6}")
for mu0 in [10, 12, 14, 16, 18]:
    V, P, pr, dV = final_distribution(mu0)
    mass = P.sum() * dV + pr
    vmean = (V * P).sum() * dV / mass
    vvar = (((V - vmean) ** 2) * P).sum() * dV / mass
    row = [f"{mu0:4d}", f"{vmean:7.2f}", f"{np.sqrt(vvar):7.2f}"]
    for av in [0.062, 0.3]:
        B = block(V, av, 0.0, 1.0)
        B_mean_dist = (P * B).sum() * dV / mass          # <B(V)>
        B_at_mean = block(np.array([vmean]), av, 0.0, 1.0)[0]  # B(<V>)
        ratio = B_mean_dist / max(B_at_mean, 1e-12)
        row += [f"{B_mean_dist:10.4f}" if av == 0.062 else f"{B_mean_dist:9.4f}",
                f"{B_at_mean:8.4f}", f"{ratio:6.3f}"]
    print(" | ".join(row))

print("\n(ratio = <B>/B(<V>); 1.000 => среднее достаточно; !=1 => нужен учёт распределения)")
