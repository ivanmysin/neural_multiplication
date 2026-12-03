"""Корректный распределённый гейт (исправленная форма для Brunel FP).

В Brunel FP вход входит в дрейф: mu = mu_0 + I_syn (mV). Поэтому гейтированный
вклад (эффективная проводимость рецептора) добавляется к дрейфу:
    mu_eff = mu_0 + I_B + g_ae * s_A * <B(V)>
где <B(V)> = ∫ P(V) B(V) dV / mass  — матожидание проводимости по РАСПРЕДЕЛЕНИЮ
(не B(<V>)). s_A ~ частота входа A; I_B ~ деполяризация от входа B.

Демонстрируем:
  1) <B> vs B(<V>) — Йенсен-разрыв;
  2) r(s_A) при разных I_B -> произведение A*B;
  3) сравнение mode=distribution vs mode=mean.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations.brunel_fp import BrunelFokkerPlanck

neuraltide.config.set_dtype(tf.float64)
DT = 0.5
HOLD = int(900 / DT)
GRID = 180


def block(V, Mgb, av, vref):
    return 1.0 / (1.0 + Mgb * tf.exp(-av * (V - vref)))


class GatedFP(BrunelFokkerPlanck):
    def __init__(self, *a, g_ae=1.0, Mgb=1.0, av=0.3, v_ref=0.0,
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
        I_syn = total_synaptic_input["I_syn"]   # деполяризация от B (mV)
        s_A = total_synaptic_input["g_syn"]     # драйв A (условно, kHz)
        vmean, Bm = self._bm(P)
        I_gate = self.g_ae * s_A * Bm           # гейтированный вклад в дрейф
        I_tot = I_syn + I_gate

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
        dP = (Pw - P) / dt
        dp_r = nu_now - nu_del
        dbuf = (tf.concat([nu_buf[:, 1:], nu_now], axis=1) - nu_buf) / dt
        return [dP, dp_r, dbuf]


def build(mode, g_ae=3.0):
    return GatedFP(
        dt=DT, params={"tau_m": 20.0, "v_theta": 20.0, "v_reset": 10.0,
                       "tau_rp": 2.0, "mu_0": 10.0, "sigma_ext": 3.0},
        grid_size=GRID, v_min=-60.0,
        g_ae=g_ae, Mgb=1.0, av=0.3, v_ref=0.0, mode=mode)


def rate(mode, s_A, I_B, g_ae=3.0):
    pop = build(mode, g_ae)
    state = pop.get_initial_state()
    integ = EulerIntegrator()
    rs = []
    for k in range(HOLD):
        syn = {"I_syn": tf.constant([[float(I_B)]], dtype=tf.float64),
               "g_syn": tf.constant([[float(s_A)]], dtype=tf.float64)}
        state, _ = integ.step(pop, state, syn)
        if k > HOLD * 0.7:
            rs.append(float(pop.get_firing_rate(state).numpy()[0, 0]))
    return float(np.mean(rs))


sA = [0.0, 0.5, 1.0, 2.0, 4.0]
IB = [0.0, 1.0, 2.0, 3.0]

print("Матрица r_E(s_A, I_B), mode=distribution, g_ae=3:")
print(f"{'sA\\IB':>6} " + " ".join(f"{b:7.1f}" for b in IB))
for s in sA:
    row = [rate("distribution", s, b) for b in IB]
    print(f"{s:6.1f} " + " ".join(f"{v:7.2f}" for v in row))

print("\nМатрица r_E(s_A, I_B), mode=mean (B(<V>)):")
print(f"{'sA\\IB':>6} " + " ".join(f"{b:7.1f}" for b in IB))
for s in sA:
    row = [rate("mean", s, b) for b in IB]
    print(f"{s:6.1f} " + " ".join(f"{v:7.2f}" for v in row))
