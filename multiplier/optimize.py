"""Постановка и запуск оптимизации множителя.

Градиенты — BPTT/дискретный аджоинт (точные). Аналитический аджоинт не используем
(сломан, см. report.md). Для скорости — compiled=True (tf.function-ядро).
"""

import numpy as np
import tensorflow as tf

from neuraltide.optimization import (
    CalibrationProblem,
    LogTransform,
    ParameterSpace,
    minimize_lbfgsb,
    multistart,
)

from multiplier.config import MultiplierConfig
from multiplier.network import build_multiplier_network
from multiplier.objective import ProductObjective


def gamma_steps(dt, freq=30.0):
    return int(round(1000.0 / freq / dt))


def build_problem(cfg, task, compiled=True, use_log=False):
    graph, network = build_multiplier_network(cfg)
    inputs = graph.pack_inputs(
        {"A": tf.constant(task.rates_A), "B": tf.constant(task.rates_B)}
    )
    obj = ProductObjective(task.target, task.mask, gamma_steps(cfg.dt))

    transforms = {}
    if use_log:
        for syn in ["B->E", "E->E", "E->PV", "PV->E"]:
            transforms[f"{syn}/gsyn_max"] = LogTransform()
        transforms["A->E/gsyn_max_nmda"] = LogTransform()
        transforms["A->E/Mgb"] = LogTransform()
        transforms["A->E/av_nmda"] = LogTransform()
        transforms["E/Delta_I"] = LogTransform()
        transforms["PV/Delta_I"] = LogTransform()

    space = ParameterSpace.from_network(network, transforms=transforms)
    problem = CalibrationProblem(
        network, space, task.t_seq, inputs=inputs, objective=obj, compiled=compiled
    )
    return problem, space, network


def evaluate_product(problem, task):
    """Качество умножения: readout E vs целевое произведение на стационарах.

    Возвращает dict с correlation, R2, rmse и усреднёнными по сегментам значениями.
    """
    out = problem.simulate()
    obj = problem.objective
    avg = obj.readout(out).numpy()[0, :, 0]  # [T]
    target = task.target[0, :, 0]
    mask = task.mask[0, :, 0] > 0.5

    # усреднение по стационарному участку каждого сегмента
    hs = task.hold_steps
    n_seg = len(task.pairs)
    pred_seg, targ_seg = [], []
    for i in range(n_seg):
        seg = slice(i * hs, (i + 1) * hs)
        m = mask[seg]
        if m.sum() == 0:
            continue
        pred_seg.append(avg[seg][m].mean())
        targ_seg.append(target[seg][m].mean())
    pred_seg = np.array(pred_seg)
    targ_seg = np.array(targ_seg)

    if pred_seg.std() < 1e-12 or targ_seg.std() < 1e-12:
        corr = 0.0
    else:
        corr = float(np.corrcoef(pred_seg, targ_seg)[0, 1])
    ss_res = float(np.sum((pred_seg - targ_seg) ** 2))
    ss_tot = float(np.sum((targ_seg - targ_seg.mean()) ** 2)) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean((pred_seg - targ_seg) ** 2)))
    return {
        "corr": corr, "r2": r2, "rmse": rmse,
        "pred_seg": pred_seg, "targ_seg": targ_seg,
    }


def _manual_multistart(problem, n_starts, maxiter, seed):
    """Обход бага neuraltide sample_phi0s (TrackedList): семплируем φ0 вручную."""
    rng = np.random.default_rng(seed)
    lo, hi = problem.bounds_phi()
    lo = np.asarray(lo, dtype=np.float64).ravel()
    hi = np.asarray(hi, dtype=np.float64).ravel()
    phi_cur = np.asarray(problem.pack(), dtype=np.float64).ravel()
    best_phi = phi_cur.copy()
    best_loss = float(problem.evaluate().loss)
    print(f"  multistart baseline loss={best_loss:.4f}")
    for i in range(n_starts):
        u = rng.random(len(phi_cur))
        finite = np.isfinite(lo) & np.isfinite(hi)
        phi_start = np.where(
            finite, lo + u * (hi - lo),
            phi_cur + rng.normal(0.0, 0.3, len(phi_cur)),
        )
        try:
            res = minimize_lbfgsb(problem, phi0=phi_start, maxiter=maxiter)
            l = float(res.base.loss_best)
            print(f"  start {i}: loss={l:.4f}")
            if np.isfinite(l) and l < best_loss:
                best_loss = l
                best_phi = np.asarray(res.base.phi_best, dtype=np.float64).ravel()
        except Exception as e:  # noqa: BLE001
            print(f"  start {i} failed: {e}")
    return best_phi, best_loss


def run(cfg, task, maxiter=200, n_starts=1, seed=0, verbose=True):
    problem, space, network = build_problem(cfg, task, compiled=True)
    if n_starts <= 1:
        result = minimize_lbfgsb(problem, maxiter=maxiter)
        phi_best = result.base.phi_best
        loss_best = result.base.loss_best
        hist = getattr(result.base, "history", None) or []
        if verbose and hist:
            print(f"  loss0={hist[0]['loss']:.4f} -> best={loss_best:.4f} "
                  f"({len(hist)} iters)")
            for h in hist[:: max(1, len(hist) // 5)]:
                print(f"    nit={h['nit']:4d} loss={h['loss']:.4f}")
    else:
        phi_best, loss_best = _manual_multistart(problem, n_starts, maxiter, seed)
    space.apply_to_model(space.unpack(phi_best))
    metrics = evaluate_product(problem, task)
    if verbose:
        print(f"loss_best={loss_best:.6f} corr={metrics['corr']:.4f} "
              f"R2={metrics['r2']:.4f} rmse={metrics['rmse']:.4f}")
    return problem, space, network, phi_best, metrics
