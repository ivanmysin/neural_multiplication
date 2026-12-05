"""Два рычага: (1) подавить базу (r=0 при A=0 или B=0), (2) Йенсен-разрыв
при больших sigma (когда распределение реально важно).

База: снижаем mu_0 (клетка ниже порога без входа) + смотрим, сохраняется ли
конъюнкция. Йенсен: sigma=3..8 мВ, av=0.3, сравниваем distribution vs mean.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations.brunel_fp import BrunelFokkerPlanck

neuraltide.config.set_dtype(tf.float64)
DT = 0.5
HOLD = int(800 / DT)


def block(x, Mgb, av, vref=0.0):
    return 1.0 / (1.0 + Mgb * tf.exp(-av * (x - vref)))


class GatedFP(BrunelFokkerPlanck):
    def __init__(self, *a, g_ae=6.0, Mgb=1.0, av=0.3, v_ref=0.0,
                 mode="distribution", **kw):
        super().__init__(*a, **kw)
        self.g_ae, self.Mgb, self.av, self.v_ref = g_ae, Mgb, av, v_ref
        self.mode = mode

    def _bm(self, P):
        dV = tf.constant(self.dV, dtype=tf.float64)
        V = self._v_grid
        mass = tf.maximum(tf.reduce_sum(P, axis=-1, keepdims=True) * dV, 1e-9)
        vmean = tf.reduce_sum(V * P, axis=-1, keepdims=True) * dV / mass
        Bv = block(V, self.Mgb, self.av, self.v_ref)
        Bm = (block(vmean, self.Mgb, self.av, self.v_ref) if self.mode == "mean"
              else tf.reduce_sum(P * Bv, axis=-1, keepdims=True) * dV / mass)
        return vmean, Bm

    def derivatives(self, state, total_synaptic_input):
        P, _pr, nu_buf = state
        I_syn = total_synaptic_input["I_syn"]
        s_A = total_synaptic_input["g_syn"]
        vmean, Bm = self._bm(P)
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


def build(mode="distribution", g_ae=6.0, av=0.3, sigma=3.0, mu0=10.0):
    return GatedFP(
        dt=DT, params={"tau_m": 20.0, "v_theta": 20.0, "v_reset": 10.0,
                       "tau_rp": 2.0, "mu_0": mu0, "sigma_ext": sigma},
        grid_size=200, v_min=-60.0,
        g_ae=g_ae, Mgb=1.0, av=av, v_ref=0.0, mode=mode)


def rate_mat(mode, g_ae, av, sigma, mu0, sAs, IBs):
    pop = build(mode, g_ae, av, sigma, mu0)
    integ = EulerIntegrator()
    M = np.zeros((len(sAs), len(IBs)))
    for i, s in enumerate(sAs):
        for j, b in enumerate(IBs):
            state = pop.get_initial_state()
            rs = []
            for k in range(HOLD):
                syn = {"I_syn": tf.constant([[float(b)]], dtype=tf.float64),
                       "g_syn": tf.constant([[float(s)]], dtype=tf.float64)}
                state, _ = integ.step(pop, state, syn)
                if k > HOLD * 0.7:
                    rs.append(float(pop.get_firing_rate(state).numpy()[0, 0]))
            M[i, j] = np.mean(rs)
    return M


def met(M, sAs, IBs):
    X = np.array([[s * b for b in IBs] for s in sAs]).ravel()
    y = M.ravel()
    corr = np.corrcoef(X, y)[0, 1]
    beta = (X @ y) / (X @ X + 1e-12)
    r2 = 1 - np.sum((y - beta * X) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12)
    zi = [i * len(IBs) + j for i in range(len(sAs)) for j in range(len(IBs))
          if sAs[i] == 0 or IBs[j] == 0]
    return corr, r2, float(np.mean(y[zi])), float(y.max())


sAs = (0.0, 0.5, 1.0, 2.0)
IBs = (0.0, 1.0, 2.0, 3.0)
print("РЫЧАГ 1: подавление базы (mu0, g_ae=6, av=0.3, sigma=3):")
for mu0 in [4.0, 6.0, 8.0, 10.0]:
    M = rate_mat("distribution", 6.0, 0.3, 3.0, mu0, sAs, IBs)
    c, r2, base, mx = met(M, sAs, IBs)
    print(f"  mu0={mu0:4.1f}: corr={c:.3f} R2={r2:.3f} base={base:.2f} max={mx:.1f}")
    print("    " + "\n    ".join(" ".join(f"{v:6.2f}" for v in row) for row in M))

print()
print("РЫЧАГ 2: Йенсен-разрыв vs sigma (av=0.3):")
for sigma in [3.0, 5.0, 7.0, 9.0]:
    Md = rate_mat("distribution", 6.0, 0.3, sigma, 8.0, sAs, IBs)
    Mm = rate_mat("mean", 6.0, 0.3, sigma, 8.0, sAs, IBs)
    d = np.abs(Md - Mm)
    print(f"  sigma={sigma:3.1f}: max|Δr|={d.max():6.3f} Гц, rel={100*d.max()/max(Md.max(),1e-9):5.2f}%")
