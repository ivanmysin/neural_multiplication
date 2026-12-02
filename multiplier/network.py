"""Сборка сети конъюнктивного множителя (обобщаемая на любые входные паттерны).

Топология:
    B --AMPA--> E          (задаёт v, снимает Mg-блок)
    A --NMDA--> E          (гейтированный ток ~ A*block(v) ~ A*B)
    E --AMPA--> E          (рекуррентное усиление)
    E --AMPA--> PV
    PV --GABA-> E          (тормозная петля, гамма-сброс)

Входы A и B объявляются как внешние (declare_input); частоты подаются через
pack_inputs. Это позволяет подключить любой паттерн [1, T, n_units].
"""

import numpy as np
import tensorflow as tf

from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.integrators import (
    EulerIntegrator, HeunIntegrator, RK4Integrator,
)
from neuraltide.populations import IzhikevichMeanField
from neuraltide.synapses import NMDASynapse, SecondOrderSynapse

from multiplier.config import MultiplierConfig

_INTEGRATORS = {
    "euler": EulerIntegrator,
    "heun": HeunIntegrator,
    "rk4": RK4Integrator,
}


def _p(value, trainable, lo=None, hi=None):
    d = {"value": value, "trainable": trainable}
    if lo is not None:
        d["min"] = lo
    if hi is not None:
        d["max"] = hi
    return d


def _ones(n_pre, n_post):
    return np.ones((n_pre, n_post), dtype=np.float64).tolist()


def build_multiplier_network(cfg: MultiplierConfig):
    graph = NetworkGraph(dt=cfg.dt)
    graph.declare_input("A", n_units=cfg.n_A)
    graph.declare_input("B", n_units=cfg.n_B)

    E_params = dict(cfg.E_neuron)
    if cfg.E_B_override is not None:
        E_params["B"] = cfg.E_B_override
    E = IzhikevichMeanField(dt=cfg.dt, params=E_params, name="E")
    PV = IzhikevichMeanField(dt=cfg.dt, params=cfg.PV_neuron, name="PV")
    graph.add_population("E", E)
    graph.add_population("PV", PV)

    tw = cfg.train_weights

    # B -> E (AMPA, задаёт деполяризацию)
    graph.add_synapse(
        "B->E",
        SecondOrderSynapse(
            n_pre=cfg.n_B, n_post=cfg.n_E, dt=cfg.dt,
            params={
                "gsyn_max": _p(cfg.g_BE, tw, cfg.g_BE_min, 10.0),
                "tau1": cfg.tau1_ampa, "tau2": cfg.tau2_ampa,
                "pconn": _ones(cfg.n_B, cfg.n_E), "e_r": cfg.e_r_exc_E,
            },
        ),
        src="B", tgt="E",
    )

    # A -> E (NMDA, гейтирование)
    graph.add_synapse(
        "A->E",
        NMDASynapse(
            n_pre=cfg.n_A, n_post=cfg.n_E, dt=cfg.dt,
            params={
                "gsyn_max_nmda": _p(cfg.g_AE_nmda, tw, cfg.g_AE_min, 30.0),
                "tau1_nmda": cfg.tau1_nmda, "tau2_nmda": cfg.tau2_nmda,
                "Mgb": _p(cfg.Mgb, cfg.train_nmda_block, cfg.Mgb_min, 200.0),
                "av_nmda": _p(cfg.av_nmda, cfg.train_nmda_block, 1.0, 12.0),
                "pconn_nmda": _ones(cfg.n_A, cfg.n_E),
                "e_r_nmda": cfg.e_r_exc_E,
                "v_ref": _p(cfg.v_ref, cfg.train_nmda_block, cfg.v_ref_min, cfg.v_ref_max),
            },
        ),
        src="A", tgt="E",
    )

    # E -> E (рекуррентное возбуждение)
    graph.add_synapse(
        "E->E",
        SecondOrderSynapse(
            n_pre=cfg.n_E, n_post=cfg.n_E, dt=cfg.dt,
            params={
                "gsyn_max": _p(cfg.g_EE, tw, 0.0, 10.0),
                "tau1": cfg.tau1_ampa, "tau2": cfg.tau2_ampa,
                "pconn": _ones(cfg.n_E, cfg.n_E), "e_r": cfg.e_r_exc_E,
            },
        ),
        src="E", tgt="E",
    )

    # E -> PV
    graph.add_synapse(
        "E->PV",
        SecondOrderSynapse(
            n_pre=cfg.n_E, n_post=cfg.n_PV, dt=cfg.dt,
            params={
                "gsyn_max": _p(cfg.g_EPv, tw, 0.0, 10.0),
                "tau1": cfg.tau1_ampa, "tau2": cfg.tau2_ampa,
                "pconn": _ones(cfg.n_E, cfg.n_PV), "e_r": cfg.e_r_exc_PV,
            },
        ),
        src="E", tgt="PV",
    )

    # PV -> E (GABA)
    graph.add_synapse(
        "PV->E",
        SecondOrderSynapse(
            n_pre=cfg.n_PV, n_post=cfg.n_E, dt=cfg.dt,
            params={
                "gsyn_max": _p(cfg.g_PvE, tw, 0.0, 10.0),
                "tau1": cfg.tau1_gaba, "tau2": cfg.tau2_gaba,
                "pconn": _ones(cfg.n_PV, cfg.n_E), "e_r": cfg.e_r_inh_E,
            },
        ),
        src="PV", tgt="E",
    )

    graph.validate()
    integrator = _INTEGRATORS[cfg.integrator]()
    network = NetworkRNN(
        graph, integrator=integrator, integration_mode=cfg.integration_mode
    )
    return graph, network
