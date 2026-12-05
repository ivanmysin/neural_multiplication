"""Пересчёт в СОГЛАСОВАННОМ фрейме (V_rel, V_L=-70 -> 0).

Исправления:
  E_rev_rel = E_rev_abs - V_L : возб +70, торм -5 мВ (а не 1 мВ!).
  Mgb_eff   = (Mg/3.57)*exp(-0.062*V_L) ~ 21.5 при Mg=1 (а не 1!).
  gamma физиологический 0.062 (или 0.3 как вариант).

Проверяем конъюнктивную матрицу r(s_A, I_B) и метрики с A*B в корректном фрейме.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations.brunel_fp import BrunelFokkerPlanck

neuraltide.config.set_dtype(tf.float64)
DT = 0.5
HOLD = int(800 / DT)

V_L = -70.0
MG = 1.0
MGB_EFF = (MG / 3.57) * np.exp(-0.062 * V_L)   # ~21.5


def block_rel(v, Mgb, av):
    """Mg-блок в относительном фрейме: B = 1/(1+Mgb*exp(-av*v))."""
    return 1.0 / (1.0 + Mgb * tf.exp(-av * v))


class GatedFP(BrunelFokkerPlanck):
    """Гейт в СОГЛАСОВАННОМ фрейме.

    Гейтированный вклад в дрейф: kappa_A * s_A * <B(V_rel)>,
    <B> = int P B dV (по распределению). E_rev здесь не нужен: в FP токи
    входят в дрейф mu = mu0 + I, а mu0 уже задаёт «точку притяжения» (аналог
    E_rev в сдвинутом фрейме). Для явного синапса E_rev_rel = E_abs - V_L.
    """

    def __init__(self, *a, g_ae=6.0, Mgb=MGB_EFF, av=0.062,
                 mode="distribution", **kw):
        super().__init__(*a, **kw)
        self.g_ae, self.Mgb, self.av = g_ae, Mgb, av
        self.mode = mode

    def _bm(self, P):
        dV = tf.constant(self.dV, dtype=tf.float64)
        V = self._v_grid
        mass = tf.maximum(tf.reduce_sum(P, axis=-1, keepdims=True) * dV, 1e-9)
        vmean = tf.reduce_sum(V * P, axis=-1, keepdims=True) * dV / mass
        Bv = block_rel(V, self.Mgb, self.av)
        Bm = (block_rel(vmean, self.Mgb, self.av) if self.mode == "mean"
              else tf.reduce_sum(P * Bv, axis=-1, keepdims=True) * dV / mass)
        return vmean, Bm

    def derivatives(self, state, total_synaptic_input):
        P, _pr, nu_buf = state
        I_syn = total_synaptic_input["I_syn"]   # дрейф от B (mV)
        s_A = total_synaptic_input["g_syn"]     # драйв A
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


def build(mode, g_ae, av, sigma=3.0, mu0=10.0, Mgb=MGB_EFF):
    return GatedFP(
        dt=DT, params={"tau_m": 20.0, "v_theta": 20.0, "v_reset": 10.0,
                       "tau_rp": 2.0, "mu_0": mu0, "sigma_ext": sigma},
        grid_size=200, v_min=-60.0,
        g_ae=g_ae, Mgb=Mgb, av=av, mode=mode)


def rate_mat(mode, g_ae, av, sigma, mu0, sAs, IBs, Mgb=MGB_EFF):
    pop = build(mode, g_ae, av, sigma, mu0, Mgb)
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
    corr = np.corrcoef(X, y)[0, 1] if np.std(y) > 1e-12 else 0.0
    beta = (X @ y) / (X @ X + 1e-12)
    r2 = 1 - np.sum((y - beta * X) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12)
    zi = [i * len(IBs) + j for i in range(len(sAs)) for j in range(len(IBs))
          if sAs[i] == 0 or IBs[j] == 0]
    return corr, r2, float(np.mean(y[zi])), float(y.max())


sAs = (0.0, 0.5, 1.0, 2.0, 4.0)
IBs = (0.0, 1.0, 2.0, 3.0)
print(f"СОГЛАСОВАННЫЙ ФРЕЙМ: Mgb_eff={MGB_EFF:.2f}, gamma=0.062, "
      f"E_rev_rel=+{0 - V_L:.0f} мВ")
print("\nA) g_ae=6, av=0.062, sigma=3, mu0=10:")
M = rate_mat("distribution", 6.0, 0.062, 3.0, 10.0, sAs, IBs)
print("   sA\\IB  " + " ".join(f"{b:7.0f}" for b in IBs))
for i, s in enumerate(sAs):
    print(f"   {s:5.1f}  " + " ".join(f"{v:7.2f}" for v in M[i]))
c, r2, base, mx = met(M, sAs, IBs)
print(f"   corr={c:.3f} R2={r2:.3f} base={base:.2f} max={mx:.1f}")

print("\nB) Вариант: av=0.3 (круче) при корректном Mgb_eff:")
M2 = rate_mat("distribution", 6.0, 0.3, 3.0, 10.0, sAs, IBs)
c, r2, base, mx = met(M2, sAs, IBs)
print(f"   corr={c:.3f} R2={r2:.3f} base={base:.2f} max={mx:.1f}")

print("\nC) Подавленная база mu0=4, av=0.062:")
M3 = rate_mat("distribution", 6.0, 0.062, 3.0, 4.0, sAs, IBs)
print("   sA\\IB  " + " ".join(f"{b:7.0f}" for b in IBs))
for i, s in enumerate(sAs):
    print(f"   {s:5.1f}  " + " ".join(f"{v:7.2f}" for v in M3[i]))
c, r2, base, mx = met(M3, sAs, IBs)
print(f"   corr={c:.3f} R2={r2:.3f} base={base:.2f} max={mx:.1f}")
