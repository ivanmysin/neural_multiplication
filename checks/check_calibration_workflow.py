"""End-to-end calibration workflow (getting_started recipe): self-recovery.

WilsonCowan + StaticSynapse, target from true params, perturb, L-BFGS-B
restores. Validates the exact optimization chain planned for the project.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.inputs import SinusoidalGenerator
from neuraltide.integrators import EulerIntegrator
from neuraltide.optimization import (
    CalibrationProblem,
    LogTransform,
    ObservationSpec,
    ParameterSpace,
    ResidualLoss,
    minimize_lbfgsb,
    taylor_test,
)
from neuraltide.populations import WilsonCowan
from neuraltide.synapses import StaticSynapse
from neuraltide.utils import seed_everything

neuraltide.config.set_dtype(tf.float64)
seed_everything(42)

DT, T = 0.5, 80

pop = WilsonCowan(
    dt=DT,
    params={
        "tau": {"value": [8.0], "trainable": True, "min": 1.0, "max": 50.0},
        "a": 1.0, "theta": 0.0, "w": 0.2,
        "I_ext": {"value": [0.8], "trainable": True},
        "max_rate": 100.0,
    },
)
syn = StaticSynapse(
    n_pre=1, n_post=1, dt=DT,
    params={
        "gsyn_max": {"value": [[30.0]], "trainable": True, "min": 0.1, "max": 1000.0},
        "pconn": [[1.0]], "e_r": 1.0,
    },
)
gen = SinusoidalGenerator(
    dt=DT, params={"amplitude": 8.0, "freq": 8.0, "phase": 0.0, "offset": 10.0}
)

graph = NetworkGraph(dt=DT)
graph.declare_input("in", n_units=gen.n_units)
graph.add_population("exc", pop)
graph.add_synapse("in->exc", syn, src="in", tgt="exc")
network = NetworkRNN(graph, EulerIntegrator())

t_seq = tf.constant((np.arange(T, dtype=np.float64) * DT)[None, :, None])
inputs = graph.pack_inputs({"in": gen(t_seq)})
target = network(t_seq, inputs=inputs).firing_rates["exc"]

space = ParameterSpace.from_network(
    network,
    transforms={"exc/tau": LogTransform(), "in->exc/gsyn_max": LogTransform()},
)
space.apply_to_model(
    {
        "exc/tau": tf.constant([[20.0]]),
        "exc/I_ext": tf.constant([[0.2]]),
        "in->exc/gsyn_max": tf.constant([[120.0]]),
    }
)

objective = ResidualLoss(
    [ObservationSpec(name="exc", population="exc", target=target, sigma=2.0)]
)
problem = CalibrationProblem(network, space, t_seq, inputs=inputs, objective=objective)
print(f"loss before: {problem.evaluate().loss:.6f}")


def value_and_grad(phi_np):
    ev, grad = problem.value_and_gradient(phi_np)
    return ev.loss, np.asarray(grad)


report = taylor_test(value_and_grad, np.asarray(problem.pack()) + 0.25)
print("Taylor slopes:", report["slope_R0_median"], report["slope_R1_median"])

result = minimize_lbfgsb(problem, maxiter=200)
print(f"loss after: {result.base.loss_best:.6f}")
theta_fit = space.unpack(result.base.phi_best)
for name in space.names:
    print(f"  {name}: {float(tf.reshape(theta_fit[name], [-1])[0]):.4f}")

ok = (
    abs(float(tf.reshape(theta_fit["exc/tau"], [-1])[0]) - 8.0) < 0.5
    and abs(float(tf.reshape(theta_fit["in->exc/gsyn_max"], [-1])[0]) - 30.0) < 3.0
)
print("CALIBRATION WORKFLOW", "OK" if ok else "FAILED")
