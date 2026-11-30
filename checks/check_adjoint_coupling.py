"""Adjoint vs BPTT on a longer horizon with strong synaptic coupling.

Suspect: IzhikevichMeanField.adjoint_derivatives omits the -g_syn/tau_pop
term in dv_dv coming from I_syn = g*(e_r - v); the assembly in
training/adjoint.py does not add it back. If so, continuous-adjoint
gradients diverge from BPTT as coupling/horizon grow.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.inputs import ConstantRateGenerator
from neuraltide.integrators import RK4Integrator
from neuraltide.populations import IzhikevichMeanField
from neuraltide.synapses import TsodyksMarkramSynapse
from neuraltide.training import CompositeLoss, MSELoss
from neuraltide.training.adjoint import AdjointSolver

neuraltide.config.set_dtype(tf.float64)

DT = 0.1
T = 200.0


def build(gsyn):
    pop = IzhikevichMeanField(
        dt=DT,
        params={
            "tau_pop": [1.0], "alpha": [0.5], "a": [0.02], "b": [0.2],
            "w_jump": [0.1],
            "Delta_I": {"value": [0.5], "trainable": True},
            "I_ext": {"value": [0.5], "trainable": True},
        },
    )
    syn = TsodyksMarkramSynapse(
        n_pre=1, n_post=1, dt=DT,
        params={
            "gsyn_max": {"value": [[gsyn]], "trainable": True},
            "tau_f": 20.0, "tau_d": 5.0, "tau_r": 200.0, "Uinc": 0.2,
            "pconn": [[1.0]], "e_r": 0.5,
        },
    )
    gen = ConstantRateGenerator(dt=DT, params={"rate": 30.0})
    graph = NetworkGraph(dt=DT)
    graph.declare_input("in", n_units=1)
    graph.add_population("exc", pop)
    graph.add_synapse("in->exc", syn, src="in", tgt="exc")
    net = NetworkRNN(graph, integrator=RK4Integrator())
    t = tf.constant(np.arange(0, T, DT)[None, :, None], dtype=tf.float64)
    inputs = graph.pack_inputs({"in": gen(t)})
    return net, t, inputs


for gsyn in [0.1, 1.0, 3.0]:
    net, t, inputs = build(gsyn)
    out = net(t, inputs=inputs)
    target = {"exc": out.firing_rates["exc"] * 0.9}  # nonzero residual
    loss_fn = CompositeLoss([(1.0, MSELoss(target))])

    with tf.GradientTape() as tape:
        o = net(t, inputs=inputs, training=False)
        loss = loss_fn(o, net)
    bptt = tape.gradient(loss, net.trainable_variables)

    solver = AdjointSolver(net, net._integrator)
    adj, variables, _ = solver.compute_gradients(t, inputs, target, loss_fn)

    print(f"--- gsyn_max={gsyn}, discrete adjoint (default) ---")
    for v, b, a in zip(net.trainable_variables, bptt, adj):
        if b is None or a is None:
            print(f"  {v.name}: bptt={b}, adj={a}")
            continue
        b = np.asarray(b).ravel()
        a = np.asarray(a).ravel()
        denom = np.maximum(np.abs(b), 1e-12)
        rel = np.abs(a - b) / denom
        print(f"  {v.name:35s} bptt={b[0]: .6e} adj={a[0]: .6e} "
              f"max_rel_err={rel.max():.3e}")

# analytical adjoint path (use_analytical_adjoint=True)
print()
for gsyn in [0.1, 1.0]:
    net, t, inputs = build(gsyn)
    out = net(t, inputs=inputs)
    target = {"exc": out.firing_rates["exc"] * 0.9}
    loss_fn = CompositeLoss([(1.0, MSELoss(target))])

    with tf.GradientTape() as tape:
        o = net(t, inputs=inputs, training=False)
        loss = loss_fn(o, net)
    bptt = tape.gradient(loss, net.trainable_variables)

    solver = AdjointSolver(net, net._integrator, use_analytical_adjoint=True)
    adj, variables, _ = solver.compute_gradients(t, inputs, target, loss_fn)

    print(f"--- gsyn_max={gsyn}, ANALYTICAL adjoint ---")
    for v, b, a in zip(net.trainable_variables, bptt, adj):
        if b is None or a is None:
            print(f"  {v.name}: bptt={b}, adj={a}")
            continue
        b = np.asarray(b).ravel()
        a = np.asarray(a).ravel()
        denom = np.maximum(np.abs(b), 1e-12)
        rel = np.abs(a - b) / denom
        print(f"  {v.name:35s} bptt={b[0]: .6e} adj={a[0]: .6e} "
              f"max_rel_err={rel.max():.3e}")
