"""Smoke test: quickstart from neuraltide README against the installed package."""

import numpy as np
import tensorflow as tf

import neuraltide
import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.inputs import SinusoidalGenerator
from neuraltide.integrators import RK4Integrator
from neuraltide.populations import IzhikevichMeanField
from neuraltide.synapses import StaticSynapse

neuraltide.config.set_dtype(tf.float64)

print("neuraltide:", neuraltide.__version__ if hasattr(neuraltide, "__version__") else "?")
print("TF:", tf.__version__)
print("devices:", tf.config.list_physical_devices())

gen = SinusoidalGenerator(
    dt=0.5,
    params={"amplitude": 10.0, "freq": 8.0, "phase": 0.0, "offset": 5.0},
)
pop = IzhikevichMeanField(
    dt=0.5,
    params={
        "tau_pop": [1.0],
        "alpha": [0.5],
        "a": [0.02],
        "b": [0.2],
        "w_jump": [0.1],
        "Delta_I": [0.5],
        "I_ext": [1.0],
    },
)
syn = StaticSynapse(
    n_pre=1, n_post=1, dt=0.5,
    params={"gsyn_max": 0.1, "pconn": [[1.0]], "e_r": 0.0},
)

graph = NetworkGraph(dt=0.5)
graph.declare_input("input", n_units=gen.n_units)
graph.add_population("exc", pop)
graph.add_synapse("input->exc", syn, src="input", tgt="exc")

network = NetworkRNN(graph, integrator=RK4Integrator())

t_seq = tf.constant(np.arange(0, 1000, 0.5)[None, :, None], dtype=tf.float64)
inputs = graph.pack_inputs({"input": gen(t_seq)})
output = network(t_seq, inputs=inputs)
r = output.firing_rates["exc"].numpy()
print("output shape:", r.shape)
print("rate Hz: min=%.3f max=%.3f mean=%.3f" % (r.min(), r.max(), r.mean()))
assert np.all(np.isfinite(r)), "non-finite rates"
print("SMOKE OK")
