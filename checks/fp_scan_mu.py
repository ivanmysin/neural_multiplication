"""Прямой скан mu_0 у BrunelFokkerPlanck (без синапсов).

Чистый дрейф μ: смотрим f-I и v_mean. Опорные: tau=20, theta=20, v_r=10,
tau_rp=2, sigma=3. Аналитика Brunel (2000) для сравнения.
"""

import numpy as np
import tensorflow as tf
from scipy.integrate import quad
from scipy.special import erfcx

import neuraltide.config
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations.brunel_fp import BrunelFokkerPlanck

neuraltide.config.set_dtype(tf.float64)
DT = 0.5
HOLD = int(1000 / DT)
MU0 = [6, 8, 10, 12, 14, 16, 18, 20, 22, 24]


def analytic_nu(mu0, sigma=3.0, tau=20.0, tau_rp=2.0):
    y_r = (10.0 - mu0) / sigma
    y_th = (20.0 - mu0) / sigma
    integral, _ = quad(lambda u: erfcx(-u), y_r, y_th, epsabs=1e-12)
    denom = tau_rp + tau * np.sqrt(np.pi) * integral
    return 1000.0 / denom if denom > 0 else np.inf


print(f"{'mu_0':>5} | {'r_sim':>9} | {'r_analyt':>9} | {'v_mean':>8}")
for mu0 in MU0:
    pop = BrunelFokkerPlanck(dt=DT, params={
        "tau_m": 20.0, "v_theta": 20.0, "v_reset": 10.0,
        "tau_rp": 2.0, "mu_0": float(mu0), "sigma_ext": 3.0,
    }, grid_size=200, v_min=-60.0)
    state = pop.get_initial_state()
    zero = tf.zeros([1, 1], dtype=tf.float64)
    syn = {"I_syn": zero, "g_syn": zero}
    integ = EulerIntegrator()
    rs, vms = [], []
    for k in range(HOLD):
        st, _ = integ.step(pop, state, syn)
        state = st
        if k > HOLD * 0.6:
            rs.append(float(pop.get_firing_rate(state).numpy()[0, 0]))
            ob = pop.observables(state)
            vms.append(float(ob["v_mean"].numpy()[0, 0]))
    print(f"{mu0:5d} | {np.mean(rs):9.2f} | {analytic_nu(mu0):9.2f} | {np.mean(vms):8.2f}")
