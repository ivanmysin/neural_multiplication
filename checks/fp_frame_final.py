"""Финальный пересчёт в корректном фрейме (M_eff=21.5, gamma=0.062).

Матрицы r(s_A,I_B) для нескольких mu0 (подавление базы), метрики, и Йенсен-разрыв.
Малая сетка/горизонт для скорости.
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
MGB_EFF = (1.0 / 3.57) * np.exp(-0.062 * V_L)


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


SAS = (0.0, 0.5, 1.0, 2.0, 4.0)
IBS = (0.0, 1.0, 2.0, 3.0)


def matrix(mu0, mode="distribution", av=0.062, g_ae=6.0):
    pop = GatedFP(dt=DT, params={"tau_m": 20.0, "v_theta": 20.0, "v_reset": 10.0,
                                 "tau_rp": 2.0, "mu_0": mu0, "sigma_ext": 3.0},
                  grid_size=120, v_min=-60.0, g_ae=g_ae, av=av, mode=mode)
    integ = EulerIntegrator()
    M = np.zeros((len(SAS), len(IBS)))
    for i, s in enumerate(SAS):
        for j, b in enumerate(IBS):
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
    X = np.array([[s * b for b in IBS] for s in SAS]).ravel(); y = M.ravel()
    if not np.all(np.isfinite(y)):
        return None
    c = np.corrcoef(X, y)[0, 1] if np.std(y) > 1e-12 else 0.0
    beta = (X @ y) / (X @ X + 1e-12)
    r2 = 1 - np.sum((y - beta * X) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12)
    zi = [i * 4 + j for i in range(5) for j in range(4) if SAS[i] == 0 or IBS[j] == 0]
    return c, r2, float(np.mean(y[zi])), float(np.max(y))


def dump(name, M):
    print(f"\n{name}:")
    print("   sA\\IB " + " ".join(f"{b:7.0f}" for b in IBS))
    for i, s in enumerate(SAS):
        print(f"   {s:5.1f} " + " ".join(f"{v:7.2f}" for v in M[i]))
    c, r2, base, mx = met(M)
    gain = (np.array([[s * b for b in IBS] for s in SAS]).ravel() @ M.ravel()) / \
           (np.array([[s * b for b in IBS] for s in SAS]).ravel() @
            np.array([[s * b for b in IBS] for s in SAS]).ravel() + 1e-12)
    print(f"   corr={c:.3f} R2={r2:.3f} base={base:.2f} max={mx:.2f} gain={gain:.4f}")


for mu0 in [6.0, 8.0, 10.0]:
    dump(f"mu0={mu0}, av=0.062", matrix(mu0))

# Йенсен при корректном M_eff
Md = matrix(10.0, mode="distribution")
Mm = matrix(10.0, mode="mean")
print(f"\nJensen (M_eff=21.5, av=0.062): max|Δr|={np.nanmax(np.abs(Md-Mm)):.4f} Гц")
