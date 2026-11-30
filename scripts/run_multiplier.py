"""Запуск оптимизации конъюнктивного множителя + проверка обобщения.

Пример:
    .venv/bin/python scripts/run_multiplier.py --n-theta 6 --n-d 4 \
        --hold-ms 120 --dt 0.05 --maxiter 200 --n-starts 4 --out results/run1
"""

import argparse
import json
import os

import numpy as np
import tensorflow as tf

import neuraltide.config
from multiplier.config import MultiplierConfig
from multiplier.task import (
    make_task, von_mises_tuning, linear_distance_tuning,
    gaussian_distance_tuning, default_hd_distance_pairs,
)
from multiplier.optimize import build_problem, evaluate_product, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-theta", type=int, default=6)
    ap.add_argument("--n-d", type=int, default=4)
    ap.add_argument("--hold-ms", type=float, default=120.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--n-starts", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--kappa-hd", type=float, default=1.0)
    ap.add_argument("--dist-type", type=str, default="linear",
                    choices=["linear", "gaussian"])
    ap.add_argument("--integrator", type=str, default="euler")
    ap.add_argument("--mode", type=str, default="network")
    ap.add_argument("--e-b", type=float, default=None,
                    help="override E adaptation B (nS); >0 for stable mean-field")
    ap.add_argument("--steady", action="store_true",
                    help="constant inputs (no gamma) to isolate steady-state mechanism")
    ap.add_argument("--g-ee", type=float, default=None, help="initial E->E gsyn")
    ap.add_argument("--g-pve", type=float, default=None, help="initial PV->E gsyn")
    ap.add_argument("--mgb-min", type=float, default=None, help="min Mg block (force gating)")
    ap.add_argument("--vref-min", type=float, default=None, help="min NMDA v_ref")
    ap.add_argument("--out", type=str, default="results/run")
    args = ap.parse_args()

    neuraltide.config.set_dtype(tf.float64)
    os.makedirs(args.out, exist_ok=True)

    cfg = MultiplierConfig(dt=args.dt, integrator=args.integrator,
                           integration_mode=args.mode, E_B_override=args.e_b)
    if args.g_ee is not None:
        cfg.g_EE = args.g_ee
    if args.g_pve is not None:
        cfg.g_PvE = args.g_pve
    if args.mgb_min is not None:
        cfg.Mgb_min = args.mgb_min
    if args.vref_min is not None:
        cfg.v_ref_min = args.vref_min
    fA = von_mises_tuning(0.0, args.kappa_hd)
    if args.dist_type == "gaussian":
        fB = gaussian_distance_tuning(0.5, 0.25, 1.0)
    else:
        fB = linear_distance_tuning(1.0)
    pairs = default_hd_distance_pairs(args.n_theta, args.n_d)

    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(pairs))
    n_test = max(1, int(len(pairs) * args.test_frac))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    train_pairs, test_pairs = pairs[train_idx], pairs[test_idx]
    print(f"train={len(train_pairs)} test={len(test_pairs)} pairs")

    train_task = make_task(train_pairs, fA, fB, dt=cfg.dt, hold_ms=args.hold_ms,
                           n_A=cfg.n_A, n_B=cfg.n_B, n_E=cfg.n_E, steady=args.steady)
    test_task = make_task(test_pairs, fA, fB, dt=cfg.dt, hold_ms=args.hold_ms,
                          n_A=cfg.n_A, n_B=cfg.n_B, n_E=cfg.n_E, steady=args.steady)

    problem, space, network, phi_best, train_metrics = run(
        cfg, train_task, maxiter=args.maxiter, n_starts=args.n_starts,
        seed=args.seed, verbose=True,
    )

    # generalization: evaluate on held-out pairs with the fitted params
    test_problem, _, _ = build_problem(cfg, test_task, compiled=True)
    # transfer fitted params (same architecture/order)
    test_problem.parameter_space.apply_to_model(
        test_problem.parameter_space.unpack(phi_best)
    )
    test_metrics = evaluate_product(test_problem, test_task)
    print(f"TRAIN corr={train_metrics['corr']:.4f} R2={train_metrics['r2']:.4f} "
          f"rmse={train_metrics['rmse']:.4f}")
    print(f"TEST  corr={test_metrics['corr']:.4f} R2={test_metrics['r2']:.4f} "
          f"rmse={test_metrics['rmse']:.4f}")

    # save
    theta = space.unpack(phi_best)
    params = {k: np.asarray(v).tolist() for k, v in theta.items()}
    with open(os.path.join(args.out, "params.json"), "w") as f:
        json.dump(params, f, indent=2)
    np.savez(
        os.path.join(args.out, "metrics.npz"),
        train_pred=train_metrics["pred_seg"], train_targ=train_metrics["targ_seg"],
        test_pred=test_metrics["pred_seg"], test_targ=test_metrics["targ_seg"],
        train_pairs=train_pairs, test_pairs=test_pairs,
    )
    summary = {
        "train": {k: train_metrics[k] for k in ["corr", "r2", "rmse"]},
        "test": {k: test_metrics[k] for k in ["corr", "r2", "rmse"]},
        "args": vars(args),
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, m, ttl in [
            (axes[0], train_metrics, "train"), (axes[1], test_metrics, "test")
        ]:
            ax.scatter(m["targ_seg"], m["pred_seg"], s=20)
            lim = [0, max(m["targ_seg"].max(), m["pred_seg"].max()) * 1.1]
            ax.plot(lim, lim, "k--", lw=0.8)
            ax.set_xlabel("target product (Hz)")
            ax.set_ylabel("E readout (Hz)")
            ax.set_title(f"{ttl}: corr={m['corr']:.3f} R2={m['r2']:.3f}")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "product_fit.png"), dpi=120)
        print(f"saved -> {args.out}")
    except Exception as e:  # noqa: BLE001
        print(f"plot skipped: {e}")


if __name__ == "__main__":
    main()
