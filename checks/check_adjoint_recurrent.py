"""Analytical adjoint on a recurrent network (no external inputs).

Isolates adjoint_derivatives/parameter_jacobian correctness from the
KeyError on external inputs. Compares BPTT / discrete / analytical.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.integrators import RK4Integrator
from neuraltide.populations import IzhikevichMeanField
from neuraltide.synapses import TsodyksMarkramSynapse
from neuraltide.training import CompositeLoss, MSELoss
from neuraltide.training.adjoint import AdjointSolver

neuraltide.config.set_dtype(tf.float64)

DT = 0.1
T = 100.0


def build(gsyn, trainable_pop_params=False):
    pp = {
        "tau_pop": [1.0], "alpha": [0.5],
        "a": {"value": [0.02], "trainable": trainable_pop_params},
        "b": [0.2],
        "w_jump": {"value": [0.1], "trainable": trainable_pop_params},
        "Delta_I": {"value": [0.5], "trainable": True},
        "I_ext": {"value": [0.5], "trainable": True},
    }
    pop = IzhikevichMeanField(dt=DT, params=pp)
    syn = TsodyksMarkramSynapse(
        n_pre=1, n_post=1, dt=DT,
        params={
            "gsyn_max": {"value": [[gsyn]], "trainable": True},
            "tau_f": 20.0, "tau_d": 5.0, "tau_r": 200.0, "Uinc": 0.2,
            "pconn": [[1.0]], "e_r": 0.5,
        },
    )
    graph = NetworkGraph(dt=DT)
    graph.add_population("exc", pop)
    graph.add_synapse("exc->exc", syn, src="exc", tgt="exc")
    net = NetworkRNN(graph, integrator=RK4Integrator())
    t = tf.constant(np.arange(0, T, DT)[None, :, None], dtype=tf.float64)
    inputs = tf.zeros([1, int(T / DT), 0], dtype=tf.float64)  # no declared inputs
    # nonzero initial state to get activity without external input
    ip, iss = net.get_initial_state(batch_size=1)
    ip[0] = tf.constant([[0.05]], dtype=tf.float64)  # r
    ip[1] = tf.constant([[0.3]], dtype=tf.float64)   # v
    return net, t, (ip, iss), inputs


def compare(tag, gsyn, trainable_pop_params=False):
    net, t, init, inputs = build(gsyn, trainable_pop_params)
    out = net(t, inputs=inputs, initial_state=init)
    target = {"exc": out.firing_rates["exc"] * 0.9 + 1.0}
    loss_fn = CompositeLoss([(1.0, MSELoss(target))])

    with tf.GradientTape() as tape:
        o = net(t, inputs=inputs, initial_state=init, training=False)
        loss = loss_fn(o, net)
    bptt = tape.gradient(loss, net.trainable_variables)

    print(f"--- {tag} (gsyn={gsyn}) ---")
    for mode in ["discrete", "analytical"]:
        solver = AdjointSolver(
            net, net._integrator, use_analytical_adjoint=(mode == "analytical")
        )
        try:
            adj, variables, _ = solver.compute_gradients(
                t, inputs, target, loss_fn, initial_state=init
            )
        except Exception as e:
            print(f"  {mode}: CRASH {type(e).__name__}: {e}")
            continue
        for v, b, a in zip(net.trainable_variables, bptt, adj):
            if b is None or a is None:
                print(f"  {mode} {v.name}: None gradient")
                continue
            b = np.asarray(b).ravel()
            a = np.asarray(a).ravel()
            rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-12)
            print(f"  {mode:10s} {v.name:30s} bptt={b[0]: .5e} "
                  f"adj={a[0]: .5e} max_rel_err={rel.max():.3e}")


compare("recurrent, pop params fixed", 0.5)
compare("recurrent, strong coupling", 2.0)
compare("recurrent, trainable a/w_jump", 0.5, trainable_pop_params=True)
