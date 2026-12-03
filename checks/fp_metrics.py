"""Метрики произведения для распределённого FP-гейта + Йенсен-разрыв при
разных av (крутизне блока) и sigma (разбросе P(V)).

Цель: corr/R2 с A*B, база (r при A=0 или B=0), и |<B> - B(<V>)| в зависимости
от av и sigma.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations.brunel_fp import BrunelFokkerPlanck

neuraltide.config.set_dtype(tf.float64)
DT = 0.5
HOLD = int(900 / DT)


def block(x, Mgb, av, vref=0.0):
    return 1.0 / (1.0 + Mgb * tf.exp(-av * (x - vref)))


class GatedFP(BrunelFokkerPlanck):
    def __init__(self, *a, g_ae=3.0, Mgb=1.0, av=0.3, v_ref=0.0,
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
        if self.mode == "mean":
            Bm = block(vmean, self.Mgb, self.av, self.v_ref)
        else:
            Bm = tf.reduce_sum(P * Bv, axis=-1, keepdims=True) * dV / mass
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


def build(mode="distribution", g_ae=3.0, av=0.3, sigma=3.0, mu0=10.0):
    return GatedFP(
        dt=DT, params={"tau_m": 20.0, "v_theta": 20.0, "v_reset": 10.0,
                       "tau_rp": 2.0, "mu_0": mu0, "sigma_ext": sigma},
        grid_size=200, v_min=-60.0,
        g_ae=g_ae, Mgb=1.0, av=av, v_ref=0.0, mode=mode)


def rate_mat(mode="distribution", g_ae=3.0, av=0.3, sigma=3.0, mu0=10.0,
             sAs=(0.0, 0.5, 1.0, 2.0, 4.0), IBs=(0.0, 1.0, 2.0, 3.0)):
    pop = build(mode, g_ae, av, sigma, mu0)
    integ = EulerIntegrator()
    out = np.zeros((len(sAs), len(IBs)))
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
            out[i, j] = np.mean(rs)
    return out


def metrics(mat, sAs, IBs):
    # target A*B (sA * IB), нормированный масштаб не важен для corr
    X = np.array([[s * b for b in IBs] for s in sAs]).ravel()
    y = mat.ravel()
    corr = np.corrcoef(X, y)[0, 1]
    r2 = 1 - np.sum((y - y.mean()) ** 2 * 0)  # placeholder
    # R2 пропорциональной модели
    beta = (X @ y) / (X @ X + 1e-12)
    r2 = 1 - np.sum((y - beta * X) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12)
    # база: r при sA=0 или IB=0
    zero_idx = [i * len(IBs) + j for i in range(len(sAs)) for j in range(len(IBs))
                if sAs[i] == 0 or IBs[j] == 0]
    base = float(np.mean(y[zero_idx]))
    return corr, r2, base, float(y.max())


print("=" * 70)
print("Метрики произведения (mode=distribution), g_ae=3")
print("=" * 70)
sAs = (0.0, 0.5, 1.0, 2.0, 4.0)
IBs = (0.0, 1.0, 2.0, 3.0)
for av in [0.1, 0.3, 1.0]:
    m = rate_mat("distribution", av=av)
    c, r2, base, mx = metrics(m, sAs, IBs)
    print(f"av={av:.1f}: corr={c:.3f} R2={r2:.3f} base={base:.2f} max={mx:.1f}")

print()
print("=" * 70)
print("Йенсен-разрыв |<B>-B(<V>)|: distribution vs mean-матрица")
print("=" * 70)
for av in [0.062, 0.3, 1.0, 2.0]:
    md = rate_mat("distribution", av=av)
    mm = rate_mat("mean", av=av)
    d = np.abs(md - mm)
    rel = d.max() / max(md.max(), 1e-9)
    print(f"av={av:5.3f}: max|Δr|={d.max():8.3f} Гц, "
          f"rel={rel*100:6.2f}% от max(r), mean|Δ|={d.mean():.3f}")
