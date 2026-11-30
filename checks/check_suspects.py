"""Targeted checks of suspected neuraltide issues (installed package).

1. StaticSynapse.forward() vs compute_current(): dt-factor inconsistency.
2. IzhikevichMeanField.parameter_jacobian() vs finite differences
   (analytical adjoint / forward-sensitivity path).
3. Dimensional mode with hippocampome MEC LV Pyramidal params (b < 0):
   conversion formulas + short simulation stability.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.populations import IzhikevichMeanField
from neuraltide.synapses import StaticSynapse

neuraltide.config.set_dtype(tf.float64)
DT = 0.5


def check_static_synapse_dt():
    print("=" * 70)
    print("CHECK 1: StaticSynapse forward() vs compute_current()")
    syn = StaticSynapse(
        n_pre=1, n_post=1, dt=DT,
        params={"gsyn_max": 1.0, "pconn": [[1.0]], "e_r": 0.5},
    )
    pre = tf.constant([[100.0]], dtype=tf.float64)  # Hz
    post_v = tf.constant([[0.1]], dtype=tf.float64)
    state = syn.get_initial_state(batch_size=1)
    cur_fwd, _ = syn.forward(pre, post_v, state, DT)
    cur_cc = syn.compute_current(state, pre, post_v)
    f = float(cur_fwd["I_syn"][0, 0])
    c = float(cur_cc["I_syn"][0, 0])
    print(f"  forward():        I_syn = {f:.6f}")
    print(f"  compute_current(): I_syn = {c:.6f}")
    print(f"  ratio forward/compute_current = {f / c:.6f} (dt = {DT})")
    if not np.isclose(f, c):
        print("  ISSUE CONFIRMED: methods disagree by factor dt.")
        print("  Network uses compute_current(); docs synapses.md describes")
        print("  forward() with dt factor -> direct API users get different current.")
    else:
        print("  OK: consistent")


def check_izh_param_jacobian():
    print("=" * 70)
    print("CHECK 2: IzhikevichMeanField.parameter_jacobian vs finite diff")
    pop = IzhikevichMeanField(
        dt=DT,
        params={
            "tau_pop": [1.0], "alpha": [0.5], "a": [0.02], "b": [0.2],
            "w_jump": [0.1], "Delta_I": [0.5], "I_ext": [1.0],
        },
    )
    # non-trivial state
    state = [
        tf.constant([[0.05]], dtype=tf.float64),
        tf.constant([[0.3]], dtype=tf.float64),
        tf.constant([[0.02]], dtype=tf.float64),
    ]
    syn_in = {
        "I_syn": tf.constant([[0.1]], dtype=tf.float64),
        "g_syn": tf.constant([[0.05]], dtype=tf.float64),
    }
    base = [float(x[0, 0]) for x in pop.derivatives(state, syn_in)]
    eps = 1e-6
    for pname in ["alpha", "a", "b", "w_jump", "Delta_I", "I_ext"]:
        var = getattr(pop, pname)
        v0 = float(tf.reshape(var, [-1])[0])
        # numerical d(derivatives)/d(param), component-wise
        num = []
        for comp in range(3):
            var.assign([v0 + eps])
            dp = float(pop.derivatives(state, syn_in)[comp][0, 0])
            var.assign([v0 - eps])
            dm = float(pop.derivatives(state, syn_in)[comp][0, 0])
            var.assign([v0])
            num.append((dp - dm) / (2 * eps))
        jac = pop.parameter_jacobian(pname, state, syn_in)
        jac_val = float(tf.reshape(jac, [-1])[0])
        print(f"  {pname:8s}: jac={jac_val: .6f} | numeric d(r,v,w)/dp = "
              f"[{num[0]: .6f}, {num[1]: .6f}, {num[2]: .6f}]")
        match = [np.isclose(jac_val, n, atol=1e-4) for n in num]
        if not any(match):
            print(f"    ISSUE: jacobian matches NO component (adjoint path wrong)")
        elif not all(np.isclose(jac_val, n, atol=1e-4) for n in num if abs(n) > 1e-9):
            print(f"    PARTIAL: matches component(s) {match}, check routing")


def check_dimensional_mec():
    print("=" * 70)
    print("CHECK 3: dimensional mode, MEC LV Pyramidal (hippocampome, b<0)")
    # MEC LV Pyramidal from hippocampome CSV
    C, K = 157.0, 0.20529689869515144
    Vr, Vt = -66.5467924517774, -32.89007207235856
    A, B = 0.0002, -16.137075111163625
    Wj = 19.0
    pop = IzhikevichMeanField(
        dt=0.05,
        params={
            "V_rest": Vr, "V_T": Vt, "V_peak": 13.4, "V_reset": -51.2,
            "Cm": C, "K": K, "A": A, "B": B, "W_jump": Wj,
            "Delta_I": 10.0, "I_ext": 50.0,
        },
    )
    exp = {
        "tau_pop": C / (K * abs(Vr)),
        "alpha": 1 + Vt / abs(Vr),
        "a": C * A / (K * abs(Vr)),
        "b": B / (K * abs(Vr)),
        "w_jump": Wj / (K * abs(Vr) ** 2),
    }
    for k, v in exp.items():
        got = float(tf.reshape(getattr(pop, k), [-1])[0])
        ok = np.isclose(got, v, rtol=1e-9)
        print(f"  {k:8s}: got={got: .6f} expected={v: .6f} {'OK' if ok else 'MISMATCH'}")

    # short free simulation from rest, no synaptic input
    from neuraltide.core.network import NetworkGraph, NetworkRNN
    from neuraltide.integrators import RK4Integrator

    graph = NetworkGraph(dt=0.05)
    graph.add_population("pyr", pop)
    net = NetworkRNN(graph, integrator=RK4Integrator())
    t = tf.constant(np.arange(0, 500, 0.05)[None, :, None], dtype=tf.float64)
    out = net(t)
    r = out.firing_rates["pyr"].numpy()[0, :, 0]
    v = out.states["pyr"][1].numpy()[0, :, 0] if hasattr(out, "states") else None
    print(f"  free run 500 ms: rate Hz min={r.min():.3f} max={r.max():.3f} "
          f"final={r[-1]:.3f}, finite={np.all(np.isfinite(r))}")
    if not np.all(np.isfinite(r)):
        print("  ISSUE: non-finite activity with hippocampome deep-layer params")
    elif r.max() > 500:
        print("  WARNING: very high rates (b<0 mean-field instability?)")
    else:
        print("  stable free run")


if __name__ == "__main__":
    check_static_synapse_dt()
    check_izh_param_jacobian()
    check_dimensional_mec()
