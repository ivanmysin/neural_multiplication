"""TDD tests for the conjunctive multiplier circuit."""

import numpy as np
import pytest
import tensorflow as tf

import neuraltide.config


@pytest.fixture(autouse=True)
def _dtype():
    neuraltide.config.set_dtype(tf.float64)
    yield


def _dummy_inputs(graph, t_seq, n_A, n_B):
    """Constant gamma-ish drive on both input channels."""
    T = t_seq.shape[1]
    a = tf.constant(np.full((1, T, n_A), 20.0), dtype=tf.float64)
    b = tf.constant(np.full((1, T, n_B), 15.0), dtype=tf.float64)
    return graph.pack_inputs({"A": a, "B": b})


def test_build_and_forward_finite():
    from multiplier.config import MultiplierConfig
    from multiplier.network import build_multiplier_network

    cfg = MultiplierConfig(dt=0.05)
    graph, network = build_multiplier_network(cfg)

    # topology
    assert "E" in graph._populations
    assert "PV" in graph._populations
    assert "A" in graph._external_inputs
    assert "B" in graph._external_inputs

    t_seq = tf.constant(np.arange(0, 100, cfg.dt)[None, :, None], dtype=tf.float64)
    inputs = _dummy_inputs(graph, t_seq, cfg.n_A, cfg.n_B)
    out = network(t_seq, inputs=inputs)

    rE = out.firing_rates["E"].numpy()
    rPV = out.firing_rates["PV"].numpy()
    assert rE.shape == (1, t_seq.shape[1], cfg.n_E)
    assert np.all(np.isfinite(rE)), "non-finite E rates"
    assert np.all(np.isfinite(rPV)), "non-finite PV rates"
    assert np.all(rE >= 0) and np.all(rPV >= 0)


def test_gradient_taylor():
    from multiplier.config import MultiplierConfig
    from multiplier.network import build_multiplier_network
    from multiplier.task import (
        make_task, von_mises_tuning, linear_distance_tuning,
    )
    from multiplier.objective import ProductObjective
    from neuraltide.optimization import (
        CalibrationProblem, ParameterSpace, taylor_test,
    )

    cfg = MultiplierConfig(dt=0.1, integrator="euler")
    graph, network = build_multiplier_network(cfg)
    fA = von_mises_tuning(0.0, 2.0)
    fB = linear_distance_tuning(1.0)
    pairs = [[0.0, 0.6]]
    task = make_task(
        pairs, fA, fB, dt=cfg.dt, hold_ms=30.0,
        n_A=cfg.n_A, n_B=cfg.n_B, n_E=cfg.n_E,
    )
    inputs = graph.pack_inputs(
        {"A": tf.constant(task.rates_A), "B": tf.constant(task.rates_B)}
    )
    gamma_steps = int(round(1000.0 / 30.0 / cfg.dt))
    obj = ProductObjective(task.target, task.mask, gamma_steps)
    space = ParameterSpace.from_network(network)
    problem = CalibrationProblem(
        network, space, task.t_seq, inputs=inputs, objective=obj
    )

    def vg(phi):
        ev, g = problem.value_and_gradient(phi)
        return ev.loss, np.asarray(g)

    report = taylor_test(
        vg, np.asarray(problem.pack()) + 0.1,
        h_values=[0.1, 0.01, 0.001],
    )
    s0 = report["slope_R0_median"]
    s1 = report["slope_R1_median"]
    assert 0.8 < s0 < 1.2, f"R0 slope {s0} (expected ~1)"
    assert 1.7 < s1 < 2.3, f"R1 slope {s1} (expected ~2)"


def test_task_generator_product():
    from multiplier.task import (
        make_task, von_mises_tuning, linear_distance_tuning,
    )

    fA = von_mises_tuning(0.0, 1.0)
    fB = linear_distance_tuning(1.0)
    # von Mises нормирована на пик=1
    assert abs(float(fA(0.0)) - 1.0) < 1e-9
    assert float(fA(180.0)) < 1.0
    assert abs(float(fB(1.0)) - 1.0) < 1e-9
    assert abs(float(fB(0.0)) - 0.0) < 1e-9

    pairs = [[0.0, 1.0], [180.0, 0.5]]
    task = make_task(pairs, fA, fB, dt=0.1, hold_ms=50.0, peak_out=20.0)
    # целевая огибающая = peak_out * fA * fB на каждом сегменте
    hs = task.hold_steps
    for i, (x, y) in enumerate(pairs):
        seg = task.target[0, i * hs : (i + 1) * hs, 0]
        expected = 20.0 * float(fA(x)) * float(fB(y))
        assert np.allclose(seg, expected), f"segment {i}: {seg[0]} vs {expected}"
    # входы неотрицательны и модулированы гаммой (не постоянны)
    assert np.all(task.rates_A >= 0) and np.all(task.rates_B >= 0)
    assert task.rates_A.std() > 0


@pytest.mark.slow
def test_optimization_reduces_loss():
    from multiplier.config import MultiplierConfig
    from multiplier.task import (
        make_task, von_mises_tuning, linear_distance_tuning,
    )
    from multiplier.optimize import build_problem
    from neuraltide.optimization import minimize_lbfgsb

    cfg = MultiplierConfig(dt=0.1, integrator="euler")
    fA = von_mises_tuning(0.0, 2.0)
    fB = linear_distance_tuning(1.0)
    pairs = [[0.0, 0.4], [0.0, 0.9], [120.0, 0.4], [120.0, 0.9]]
    task = make_task(pairs, fA, fB, dt=cfg.dt, hold_ms=80.0,
                     n_A=cfg.n_A, n_B=cfg.n_B, n_E=cfg.n_E)
    problem, space, network = build_problem(cfg, task, compiled=True)
    loss0 = float(problem.evaluate().loss)
    result = minimize_lbfgsb(problem, maxiter=40)
    loss1 = float(result.base.loss_best)
    assert np.isfinite(loss1), "optimization diverged to NaN"
    assert loss1 < loss0, f"loss did not decrease: {loss0} -> {loss1}"
