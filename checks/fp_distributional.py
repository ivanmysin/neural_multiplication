"""Корректный распределённый NMDA-гейт на Fokker-Planck.

ℳатематически правильно:
  <B(V)> = ∫ P(V) B(V) dV / ∫P(V) dV          (матожидание проводимости)
  I_NMDA = ḡ_A · s_A · <B(V)> · (E_rev − <V>)   (ток по распределению)
где s_A — пресинаптический драйв A, <V> = ∫V P dV / mass.

Сравниваем с «блоком от среднего» B(<V>) — показываем разницу в токе/частоте.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations.brunel_fp import BrunelFokkerPlanck

neuraltide.config.set_dtype(tf.float64)
DT = 0.5
HOLD = int(1500 / DT)


class ConjunctiveFP(BrunelFokkerPlanck):
    """FP + распределённый NMDA-гейт: I = g_A * s_A * <B(V)> * (E_rev - <V>).

    g_A*s_A подаётся как I_gate_raw (пропорционален частоте входа A),
    <B(V)> считается по собственному P(V). Компонуем с обычным I_syn (B).
    """

    def __init__(self, *a, g_ae=0.0, Mgb=1.0, av=0.3, v_ref=0.0,
                 e_rev=1.0, mode="distribution", **kw):
        super().__init__(*a, **kw)
        self.g_ae = float(g_ae)
        self.Mgb = float(Mgb)
        self.av = float(av)
        self.v_ref = float(v_ref)
        self.e_rev = float(e_rev)
        self.mode = mode  # 'distribution' | 'mean'

    def _block_mean(self, P):
        """<B(V)> по распределению (или B(<V>) в режиме 'mean')."""
        dtype = neuraltide.config.get_dtype()
        dV = tf.constant(self.dV, dtype=dtype)
        V = self._v_grid  # [1, G]
        mass = tf.reduce_sum(P, axis=-1, keepdims=True) * dV
        mass = tf.maximum(mass, 1e-9)
        vmean = tf.reduce_sum(V * P, axis=-1, keepdims=True) * dV / mass  # [B,1]
        B_of_V = 1.0 / (1.0 + self.Mgb * tf.exp(-self.av * (V - self.v_ref)))  # [1,G]
        if self.mode == "mean":
            Bmean = 1.0 / (1.0 + self.Mgb * tf.exp(-self.av * (vmean - self.v_ref)))
        else:
            Bmean = tf.reduce_sum(P * B_of_V, axis=-1, keepdims=True) * dV / mass
        return vmean, Bmean

    def derivatives(self, state, total_synaptic_input):
        P, _p_r, nu_buf = state
        I_syn = total_synaptic_input["I_syn"]
        g_syn = total_synaptic_input["g_syn"]  # сюда приходит s_A (пров. A)

        dtype = neuraltide.config.get_dtype()
        vmean, Bmean = self._block_mean(P)  # [B,1]
        # gated-ток: g_ae * s_A(=g_syn) * <B> * (e_rev - <V>)
        I_nmda = self.g_ae * g_syn * Bmean * (self.e_rev - vmean)
        I_tot = I_syn + I_nmda

        dV = tf.constant(self.dV, dtype=dtype)
        dt = tf.constant(self.dt, dtype=dtype)
        h = tf.constant(self._dt_sub, dtype=dtype)
        tau = tf.cast(self.tau_m[0], dtype)
        mu = tf.cast(self.mu_0[0], dtype) + tf.cast(I_tot[:, 0], dtype)
        nu_delayed = nu_buf[:, 0:1]

        P_work = P
        nu_acc = tf.zeros_like(nu_delayed)
        for _ in range(self._n_sub):
            P_work, nu_sub = self._euler_substep(P_work, mu, tau, nu_delayed, dV, h)
            P_work = tf.maximum(P_work, 0.0)
            nu_acc += nu_sub * h
        nu_now = nu_acc / dt
        dP = (P_work - P) / dt
        dp_r = nu_now - nu_delayed
        buf_target = tf.concat([nu_buf[:, 1:], nu_now], axis=1)
        dbuf = (buf_target - nu_buf) / dt
        return [dP, dp_r, dbuf]


def build(mode):
    return ConjunctiveFP(
        dt=DT, params={
            "tau_m": 20.0, "v_theta": 20.0, "v_reset": 10.0,
            "tau_rp": 2.0, "mu_0": 11.0, "sigma_ext": 3.0,
        }, grid_size=250, v_min=-60.0,
        g_ae=1.0, Mgb=1.0, av=0.3, v_ref=0.0, e_rev=1.0, mode=mode,
    )


def simulate(mode, sA_values, B_drive=0):
    """sA варьируется (g_syn), B_drive — обычный I_syn (mV)."""
    pop = build(mode)
    state = pop.get_initial_state()
    integ = EulerIntegrator()
    out = []
    for sA in sA_values:
        state = pop.get_initial_state()
        rs = []
        for k in range(HOLD):
            gA = tf.constant([[float(sA)]], dtype=tf.float64)
            Isyn = tf.constant([[float(B_drive)]], dtype=tf.float64)
            syn = {"I_syn": Isyn, "g_syn": gA}
            state, _ = integ.step(pop, state, syn)
            if k > HOLD * 0.7:
                rs.append(float(pop.get_firing_rate(state).numpy()[0, 0]))
        out.append(float(np.mean(rs)))
    return np.array(out)


sA_vals = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
print("I) Гейт распределением vs средним, B_drive=0 (v_mean ~ субпорог):")
r_dist = simulate("distribution", sA_vals, 0.0)
r_mean = simulate("mean", sA_vals, 0.0)
print(f"{'sA':>6} | {'r_dist':>8} | {'r_mean':>8}")
for s, a, b in zip(sA_vals, r_dist, r_mean):
    print(f"{s:6.2f} | {a:8.3f} | {b:8.3f}")

print("\nII) То же, но B_drive=1.0 (клетка деполяризована -> блок открыт):")
r_dist2 = simulate("distribution", sA_vals, 1.0)
r_mean2 = simulate("mean", sA_vals, 1.0)
print(f"{'sA':>6} | {'r_dist':>8} | {'r_mean':>8}")
for s, a, b in zip(sA_vals, r_dist2, r_mean2):
    print(f"{s:6.2f} | {a:8.3f} | {b:8.3f}")
