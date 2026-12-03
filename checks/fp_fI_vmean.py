"""BrunelFokkerPlanck: f-I линейность, v_mean(V) и честный NMDA-гейт.

Проверяет:
 1) f-I кривая: r(mu) — линейна ли в начальном диапазоне;
 2) v_mean(mu) — меняется ли средний потенциал с входом (нужно для гейта);
 3) NMDA-гейт по v_mean: I ∝ A * block(v_mean(B)) — честный потенциал-зависимый.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations.brunel_fp import BrunelFokkerPlanck
from neuraltide.synapses import StaticSynapse

neuraltide.config.set_dtype(tf.float64)
DT = 0.5
HOLD = int(600 / DT)


def ones(n=1):
    return np.ones((n, 1)).tolist()


def make_pop():
    return BrunelFokkerPlanck(dt=DT, params={
        "tau_m": 20.0, "v_theta": 20.0, "v_reset": 10.0,
        "tau_rp": 2.0, "mu_0": 10.0, "sigma_ext": 3.0,
    }, grid_size=200, v_min=-60.0)


def run_mu(mu_values, sigma_conds=None):
    """Прогон с постоянным I_syn, соответствующим mu = mu_0 + I_syn."""
    pop = make_pop()
    g = NetworkGraph(dt=DT)
    g.declare_input("in", 1)
    g.add_population("E", pop)
    # gsyn=1, e_r=1 -> I_syn = g*s*r_kHz = mu-mu0? Нужно mu = mu0 + I_syn.
    # I_syn (mV) = gsyn*e_r*pconn*r_kHz. Чтобы I_syn = target, задаём r_kHz=target.
    g.add_synapse("in->E", StaticSynapse(
        n_pre=1, n_post=1, dt=DT,
        params={"gsyn_max": 1.0, "pconn": ones(), "e_r": 1.0}), src="in", tgt="E")
    net = NetworkRNN(g, integrator=EulerIntegrator(), integration_mode="network")

    T = HOLD * len(mu_values)
    dmu = np.repeat(np.asarray(mu_values, float), HOLD)  # I_syn desired (mV)
    r_in = 1000.0 * dmu  # Hz -> I_syn = dmu (gsyn=1,e_r=1,kHz=r_in/1000)
    inp = g.pack_inputs({"in": tf.constant(r_in[None, :, None], dtype=tf.float64)})
    ts = tf.constant((np.arange(T) * DT)[None, :, None], dtype=tf.float64)

    @tf.function(reduce_retracing=True)
    def go():
        return net(ts, inputs=inp, training=False)

    out = go()
    r = out.firing_rates["E"].numpy()[0, :, 0]
    fr = np.array([r[i * HOLD:(i + 1) * HOLD][-int(HOLD * 0.3):].mean()
                   for i in range(len(mu_values))])

    # v_mean per segment: хотим траекторию, а не финал. Перезапустим с разбиением
    # (проще: отдельный прогон на каждое mu с сохранением v_mean в конце).
    vm = []
    for mu in mu_values:
        pop2 = make_pop()
        g2 = NetworkGraph(dt=DT)
        g2.declare_input("in", 1)
        g2.add_population("E", pop2)
        g2.add_synapse("in->E", StaticSynapse(
            n_pre=1, n_post=1, dt=DT,
            params={"gsyn_max": 1.0, "pconn": ones(), "e_r": 1.0}), src="in", tgt="E")
        net2 = NetworkRNN(g2, integrator=EulerIntegrator(), integration_mode="network")
        T2 = HOLD
        inp2 = g2.pack_inputs({"in": tf.constant(
            np.full([1, T2, 1], 1000.0 * mu), dtype=tf.float64)})
        ts2 = tf.constant((np.arange(T2) * DT)[None, :, None], dtype=tf.float64)
        o2 = net2(ts2, inputs=inp2, training=False)
        vm.append(float(o2.final_state[0][0].numpy().mean() * 0))  # placeholder
        # v_mean is an observable, not in output; compute from final P
        P = o2.final_state[0][0].numpy()[0]  # [grid]
        pr = o2.final_state[0][1].numpy()[0, 0]
        dv = pop2.dV
        mass = P.sum() * dv + pr
        vgrid = pop2._v_grid.numpy()[0]
        vm[-1] = float((vgrid * P).sum() * dv / max(mass, 1e-9))
    return fr, np.array(vm)


mu_vals = [-6, -3, 0, 3, 6, 9, 12, 15]
fr, vm = run_mu(mu_vals)
print("mu (mV above mu0) | r_E (Hz) | v_mean (mV)")
for mu, r, v in zip(mu_vals, fr, vm):
    print(f"  {mu:5.1f} | {r:8.2f} | {v:8.2f}")

# линейность начального участка
slope = np.polyfit(np.array(mu_vals, float)[:5], fr[:5], 1)
print(f"\nlinear fit первых 5 точек: slope={slope[0]:.3f} Hz/mV, intercept={slope[1]:.3f} Hz")
# NMDA gate range
mgb, av = 1.0, 0.062
blk = 1.0 / (1.0 + mgb * np.exp(-av * vm))
print("Mg-блок по v_mean (Jahr-Stevens, V в мВ):")
for v, b in zip(vm, blk):
    print(f"  v_mean={v:7.2f} mV -> block={b:.4f}")
