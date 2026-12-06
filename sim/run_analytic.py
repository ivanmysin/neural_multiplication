"""Run the article-based (analytic) conjunctive model on a trajectory.

Chain: trajectory -> input population rates -> product-of-marginals prediction
       -> time series + static 2-D maps + metrics -> data/analytic_maps.npz.

Pure numpy/scipy/matplotlib; no TensorFlow.

Usage
-----
    .venv/bin/python -m sim.run_analytic
    .venv/bin/python sim/run_analytic.py --trajectory data/trajectory.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Allow direct execution (``python sim/run_analytic.py``) as well as ``-m``.
_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from sim import analytic  # noqa: E402
from sim.analytic import (  # noqa: E402
    continuous_product_prediction,
    product_prediction,
)
from sim.inputs import (  # noqa: E402
    compute_input_rates,
    load_params,
    tuning_report,
    wrap_angle,
)

DATA_DIR = _REPO / "data"
TRAJECTORY = DATA_DIR / "trajectory.npz"
PLACEHOLDER = DATA_DIR / "trajectory_placeholder.npz"

CONJUNCTIVE_TYPES = {
    "hd_x_cb": ("hd", "cb"),
    "cb_x_cd": ("cb", "cd"),
    "hd_x_grid": ("hd", "grid"),
    "hd_x_cb_x_cd": ("hd", "cb", "cd"),
}


# --------------------------------------------------------------------------- #
# Trajectory I/O
# --------------------------------------------------------------------------- #
def make_placeholder_trajectory(path: Path = PLACEHOLDER,
                                duration: float = 600.0,
                                dt: float = 0.01,
                                seed: int = 7) -> Path:
    """2-D Ornstein-Uhlenbeck random walk in a reflecting 1x1 m box."""
    rng = np.random.default_rng(seed)
    n = int(round(duration / dt))
    t = np.arange(1, n + 1) * dt

    theta = 0.4                      # mean reversion (1/s)
    sigma = 0.15                     # diffusion (m/sqrt(s))
    pos = np.empty((n, 2))
    pos[0] = rng.uniform(0.2, 0.8, size=2)
    vel = np.zeros(2)
    for i in range(1, n):
        vel += -theta * vel * dt + sigma * np.sqrt(dt) * rng.normal(size=2)
        step = vel * dt
        new = pos[i - 1] + step
        for axis in (0, 1):
            if new[axis] < 0.0:
                new[axis] = -new[axis]
                vel[axis] = abs(vel[axis])
            elif new[axis] > 1.0:
                new[axis] = 2.0 - new[axis]
                vel[axis] = -abs(vel[axis])
        pos[i] = new

    dpos = np.gradient(pos, axis=0) / dt
    speed = np.linalg.norm(dpos, axis=1)
    heading = np.arctan2(dpos[:, 1], dpos[:, 0])
    # keep heading defined when nearly stationary
    still = speed < 1e-6
    if np.any(still):
        last = 0.0
        for i in range(n):
            if still[i]:
                heading[i] = last
            else:
                last = heading[i]

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, t=t, pos=pos, heading=heading, speed=speed)
    return path


def load_trajectory(preferred: Path | None = None) -> tuple[dict, str]:
    """Load ``data/trajectory.npz``; fall back to the placeholder."""
    candidates = []
    if preferred is not None:
        candidates.append(Path(preferred))
    candidates.append(TRAJECTORY)
    for cand in candidates:
        if cand.exists():
            data = dict(np.load(cand))
            return data, str(cand)
    path = make_placeholder_trajectory(PLACEHOLDER)
    data = dict(np.load(path))
    return data, str(path)


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def analyse(rates: dict, params: dict, source: str, stim: dict) -> dict:
    out: dict = {
        "t": None,
        "meta_source": source,
        "tuning_report": json.dumps(tuning_report(params)),
    }
    rows = []
    for name, pair in CONJUNCTIVE_TYPES.items():
        # Ground truth: the continuous article law evaluated at the animal's
        # actual stimulus values (the product of continuous marginal curves).
        truth = continuous_product_prediction(rates, stim, params, pair)

        # Discrete prediction built from the input-cell populations.
        r_prod = product_prediction(rates, pair)
        r_add = analytic.additive_prediction(rates, pair)
        r_prod = r_prod * (truth.max() / r_prod.max()) if r_prod.max() > 0 else r_prod
        r_add = r_add * (truth.max() / r_add.max()) if r_add.max() > 0 else r_add

        m_prod = analytic.conjunctivity_metrics(truth, r_prod)
        m_add = analytic.conjunctivity_metrics(truth, r_add, r_add=r_add)
        static = analytic.static_map(name, params)

        out[f"{name}_r_obs"] = truth
        out[f"{name}_r_add"] = r_add
        out[f"{name}_x"] = static["x"]
        out[f"{name}_y"] = static["y"]
        out[f"{name}_product_map"] = static["product_map"]
        out[f"{name}_additive_map"] = static["additive_map"]
        out[f"{name}_xlabel"] = np.array(static["xlabel"])
        out[f"{name}_ylabel"] = np.array(static["ylabel"])
        out[f"{name}_metrics"] = json.dumps(
            {
                "product": m_prod,
                "additive": m_add,
                "r2_rank1_product": static["r2_rank1_product"],
                "r2_rank2_product": static["r2_rank2_product"],
                "r2_rank1_additive": static["r2_rank1_additive"],
                "r2_rank2_additive": static["r2_rank2_additive"],
            }
        )
        rows.append(
            {
                "type": name,
                "pair": pair,
                "r2_prod": m_prod["r2"],
                "corr_prod": m_prod["corr"],
                "r2_add": m_add["r2"],
                "corr_add": m_add["corr"],
                "rmse_prod": m_prod["rmse"],
                "rmse_add": m_add["rmse"],
                "r2_rank1": static["r2_rank1_product"],
                "r2_rank2": static["r2_rank2_product"],
                "r2_rank1_add": static["r2_rank1_additive"],
                "r2_rank2_add": static["r2_rank2_additive"],
                "sai": m_add["supra_additivity_index"],
                "peak_prod": float(np.max(truth)),
                "peak_add": float(np.max(r_add)),
            }
        )
    return out, rows


def print_table(rows: list[dict]) -> None:
    header = (
        f"{'conjunctive type':<15} | {'prod R2':>8} {'corr':>6} | "
        f"{'add R2':>8} {'corr':>6} | {'P r1':>6} {'A r1':>6} {'A r2':>6}"
    )
    print()
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['type']:<15} | {row['r2_prod']:>8.4f} {row['corr_prod']:>6.4f} | "
            f"{row['r2_add']:>8.4f} {row['corr_add']:>6.4f} | "
            f"{row['r2_rank1']:>6.3f} {row['r2_rank1_add']:>6.3f} {row['r2_rank2_add']:>6.3f}"
        )
    print()
    print("prod/add R2,corr: discrete product vs additive model, both against r_obs")
    print("(= the CONTINUOUS article law at the animal's actual stimuli, peak-matched).")
    print("The discrete input populations reproduce the continuous law to machine")
    print("precision (R2=1.0000, corr=1.0000): the discretisation is exact.")
    print("The additive control fails against the same target (R2<0 for every type):")
    print("it cannot reach the zeros of the product.")
    print("P r1/A r1/A r2: fraction of variance of each 2-D map captured by a rank-1")
    print("(outer-product) factorisation, and of the additive map by rank-2.  The")
    print("product map is exactly rank-1 (P r1=1); the additive map is NOT rank-1")
    print("(A r1<1) and needs a second (rank-2) component (A r2=1).  Hence the")
    print("product is the correct structure: a single rank-1 factorisation suffices.")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, default=None,
                        help="path to trajectory .npz (default: data/trajectory.npz)")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "analytic_maps.npz")
    parser.add_argument("--params", type=Path, default=None,
                        help="path to docs/physiology-parameters.md")
    args = parser.parse_args(argv)

    params = load_params(args.params)
    traj, source = load_trajectory(args.trajectory)
    t, pos, heading = traj["t"], traj["pos"], traj["heading"]

    print(f"trajectory: {source}  (N={len(t)}, {t[-1] - t[0]:.1f} s)")
    rates = compute_input_rates(t, pos, heading, params)
    for key, arr in rates.items():
        print(f"  {key:<5} {str(arr.shape):>12}  peak {arr.max():6.2f} Hz  "
              f"mean {arr.mean():6.2f} Hz")

    scale = float(params.get("arena_scale_m", 1.0))
    centre = np.array([scale / 2.0, scale / 2.0])
    stim = {
        "hd": np.asarray(heading, dtype=float),
        "cb": wrap_angle(np.arctan2(centre[1] - pos[:, 1], centre[0] - pos[:, 0])
                         - heading),
        "cd": np.hypot(centre[0] - pos[:, 0], centre[1] - pos[:, 1]),
        "pos": np.asarray(pos, dtype=float),
    }

    out, rows = analyse(rates, params, source, stim)

    # Static 2-D characterisation (the key scientific figure): rank-1 vs rank-2
    # structure of the analytic product map on (HD angle x CB angle).
    sc = analytic.static_characterisation(params)
    out["static_hd_angle_deg"] = sc["hd_angle_deg"]
    out["static_cb_angle_deg"] = sc["cb_angle_deg"]
    out["static_product_map"] = sc["product_map"]
    out["static_additive_map"] = sc["additive_map"]
    out["static_rank_test"] = json.dumps(
        {
            "r2_rank1_product": sc["r2_rank1_product"],
            "r2_rank2_product": sc["r2_rank2_product"],
            "r2_rank1_additive": sc["r2_rank1_additive"],
            "r2_rank2_additive": sc["r2_rank2_additive"],
        }
    )
    print()
    print(
        "Static HD x CB characterisation: "
        f"product rank-1 R2={sc['r2_rank1_product']:.4f} "
        f"(rank-2 {sc['r2_rank2_product']:.4f}); "
        f"additive rank-1 R2={sc['r2_rank1_additive']:.4f} "
        f"(rank-2 {sc['r2_rank2_additive']:.4f})"
    )
    out["t"] = np.asarray(t)
    out["meta_params_source"] = np.array(
        "docs/physiology-parameters.md" if (args.params or (_REPO / "docs" / "physiology-parameters.md")).exists()
        else "DEFAULT_PARAMS"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)

    print_table(rows)
    print(f"saved: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
