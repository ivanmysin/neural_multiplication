"""SecondOrderSynapse as alpha-synapse: steady state and time course.

Network integrates synapse ODE via derivatives(); check that
  tau1*tau2*g'' + (tau1+tau2)*g' + g = nu_pre,  nu_pre = pconn*r_Hz/1000
gives steady state g_s = nu_pre and alpha-shaped impulse response.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.synapses import SecondOrderSynapse

neuraltide.config.set_dtype(tf.float64)

DT = 0.05
TAU1, TAU2 = 1.0, 3.0  # rise/decay ms
GSYN = 2.0

syn = SecondOrderSynapse(
    n_pre=1, n_post=1, dt=DT,
    params={
        "gsyn_max": GSYN, "tau1": TAU1, "tau2": TAU2,
        "pconn": [[1.0]], "e_r": 0.0,
    },
)

state = syn.get_initial_state(batch_size=1)
pre_on = tf.constant([[50.0]], dtype=tf.float64)   # 50 Hz step
pre_off = tf.constant([[0.0]], dtype=tf.float64)
post_v = tf.constant([[0.0]], dtype=tf.float64)

# manual RK4 on synapse ODE (same path as NetworkRNN split mode)
def rk4_step(state, pre):
    k1 = syn.derivatives(state, pre, post_v)
    s2 = [state[i] + DT * 0.5 * k1[i] for i in range(len(state))]
    k2 = syn.derivatives(s2, pre, post_v)
    s3 = [state[i] + DT * 0.5 * k2[i] for i in range(len(state))]
    k3 = syn.derivatives(s3, pre, post_v)
    s4 = [state[i] + DT * k3[i] for i in range(len(state))]
    k4 = syn.derivatives(s4, pre, post_v)
    return [state[i] + DT * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6
            for i in range(len(state))]

# 1) step response: 200 ms of 50 Hz
for _ in range(int(200 / DT)):
    state = rk4_step(state, pre_on)
g_ss = float(syn.compute_current(state, pre_on, post_v)["g_syn"][0, 0])
expected = GSYN * 1.0 * 50.0 / 1000.0
print(f"steady-state g_syn = {g_ss:.6f}, expected gsyn*pconn*r_kHz = {expected:.6f}")
assert np.isclose(g_ss, expected, rtol=1e-6), "steady state mismatch"

# 2) decay after offset: single-exponential-ish tail with tau2
g0 = g_ss
for _ in range(int(30 / DT)):
    state = rk4_step(state, pre_off)
g30 = float(syn.compute_current(state, pre_off, post_v)["g_syn"][0, 0])
print(f"g after 30 ms offset = {g30:.6f} (from {g0:.6f})")

# 3) impulse shape: brief 1 ms pulse, record peak time
state = syn.get_initial_state(batch_size=1)
trace = []
for k in range(int(40 / DT)):
    pre = pre_on if k * DT < 1.0 else pre_off
    state = rk4_step(state, pre)
    trace.append(float(syn.compute_current(state, pre, post_v)["g_syn"][0, 0]))
trace = np.array(trace)
t_peak = np.argmax(trace) * DT
t_analytic = TAU1 * TAU2 / (TAU2 - TAU1) * np.log(TAU2 / TAU1)
print(f"impulse peak at {t_peak:.2f} ms (double-exp analytic {t_analytic:.2f} ms)")
print("SECOND-ORDER SYNAPSE OK")
