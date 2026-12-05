"""Лёгкая проверка корректного фрейма: одна матрица r(s_A,I_B), M_eff=21.5.

Быстро: малая сетка, короткий горизонт, одна конфигурация. Отвечает на вопрос
«меняется ли конъюнктивная структура при физиологически корректном M_eff».
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations.brunel_fp import BrunelFokkerPlanck

neuraltide.config.set_dtype(tf.float64)
DT = 0.5
HOLD = 600
V_L = -70.0
MGB_EFF = (1.0 / 3.57) * np.exp(-0.062 * V_L)   # 21.49


class GatedFP(BrunelFokkerPlanck):
    def __init__(self, *a, g_ae=6.0, Mgb=MGB_EFF, av=0.062, mode="distribution", **kw):
        super().__init__(*a, **kw)
        self.g_ae, self.Mgb, self.av, self.mode = g_ae, Mgb, av, mode

    def _bm(self, P):
        dV = tf.constant(self.dV, dtype=tf.float64)
        V = self._v_grid
        mass = tf.maximum(tf.reduce_sum(P, axis=-1, keepdims=True) * dV, 1e-9)
        vmean = tf.reduce_sum(V * P, axis=-1, keepdims=True) * dV / mass
        Bv = 1.0 / (1.0 + self.Mgb * tf.exp(-self.av * V))
        Bm = (1.0 / (1.0 + self.Mgb * tf.exp(-self.av * vmean)) if self.mode == "mean"
              else tf.reduce_sum(P * Bv, axis=-1, keepdims=True) * dV / mass)
        return vmean, Bm

    def derivatives(self, state, total_synaptic_input):
        P, _pr, nu_buf = state
        I_syn = total_synaptic_input["I_syn"]
        s_A = total_synaptic_input["g_syn"]
        _, Bm = self._bm(P)
        I_tot = I_syn + self.g_ae * s_A * Bm
        dV = tf.constant(self.dV, dtype=tf.float64)
        h = tf.constant(self._dt_sub, dtype=tf.float64)
        dt = tf.constant(self.dt, dtype=tf.float64)
        tau = tf.cast(self.tau_m[0], tf.float64)
        mu = tf.cast(self.mu_0[0], tf.float64) + tf.cast(I_tot[:, 0], tf.float64)
        nu_del = nu_buf[:, 0:1]
        Pw, acc = P, tf.zeros_like(nu_del)
        for _ in range(self._n_sub):
            Pw, nu_s = self._euler_substep(Pw, mu, tau, nu_del, dV, h)
            Pw = tf.maximum(Pw, 0.0)
            acc += nu_s * h
        nu_now = acc / dt
        return [(Pw - P) / dt, nu_now - nu_del,
                (tf.concat([nu_buf[:, 1:], nu_now], axis=1) - nu_buf) / dt]


def matrix(av, mu0=10.0, g_ae=6.0, mode="distribution"):
    pop = GatedFP(dt=DT, params={"tau_m": 20.0, "v_theta": 20.0, "v_reset": 10.0,
                                 "tau_rp": 2.0, "mu_0": mu0, "sigma_ext": 3.0},
                  grid_size=120, v_min=-60.0, g_ae=g_ae, av=av, mode=mode)
    integ = EulerIntegrator()
    sAs = (0.0, 0.5, 1.0, 2.0, 4.0)
    IBs = (0.0, 1.0, 2.0, 3.0)
    M = np.zeros((len(sAs), len(IBs)))
    for i, s in enumerate(sAs):
        for j, b in enumerate(IBs):
            st = pop.get_initial_state()
            rs = []
            for k in range(HOLD):
                st, _ = integ.step(pop, st, {"I_syn": tf.constant([[float(b)]], dtype=tf.float64),
                                             "g_syn": tf.constant([[float(s)]], dtype=tf.float64)})
                if k > HOLD * 0.7:
                    rs.append(float(pop.get_firing_rate(st).numpy()[0, 0]))
            M[i, j] = np.mean(rs) if np.all(np.isfinite(rs)) else np.nan
    return M


def met(M):
    sAs = (0.0, 0.5, 1.0, 2.0, 4.0); IBs = (0.0, 1.0, 2.0, 3.0)
    X = np.array([[s * b for b in IBs] for s in sAs]).ravel(); y = M.ravel()
    if not np.all(np.isfinite(y)):
        return None
    c = np.corrcoef(X, y)[0, 1] if np.std(y) > 1e-12 else 0.0
    beta = (X @ y) / (X @ X + 1e-12)
    r2 = 1 - np.sum((y - beta * X) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12)
    zi = [i * 4 + j for i in range(5) for j in range(4) if sAs[i] == 0 or IBs[j] == 0]
    return c, r2, float(np.mean(y[zi])), float(np.nanmax(y))


print(f"M_eff={MGB_EFF:.2f}")
for av in [0.062, 0.3]:
    M = matrix(av)
    print(f"\nav={av}, mu0=10:")
    for row in M:
        print("   " + " ".join(f"{v:7.2f}" for v in row))
    print("   ", met(M))
