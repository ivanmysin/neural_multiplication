"""Reproducible 2-D animal trajectory simulation with ratinabox.

Uses ratinabox's default random-foraging model (Ornstein-Uhlenbeck walk,
NOT wall following) inside a 1 m x 1 m square arena, matching the arena
geometry used by Sargolini et al. (2006) and Long et al. (2024).

Public API
----------
simulate_trajectory(duration_s, dt, seed, arena_scale, aspect) -> dict

CLI
---
    .venv/bin/python sim/trajectory.py --duration 600 --dt 0.01 --seed 0

Known caveats
-------------
* `import ratinabox` emits a harmless SyntaxWarning from contribs/ValueNeuron.py.
* ratinabox stores the trajectory in `Agent.history`; `Agent` has no `.speed`
  or `.heading` attribute. Speed is the norm of `measured_velocity` and heading
  is the angle of `head_direction` (a smoothed unit vector).
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np

# ratinabox 1.15.3 triggers a SyntaxWarning on import; nothing to fix there.
warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from ratinabox import Agent, Environment  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NPZ = REPO_ROOT / "data" / "trajectory.npz"

MOVING_THRESHOLD_MPS = 0.03  # speed above which the animal counts as moving


def _wrap_heading(angle: np.ndarray) -> np.ndarray:
    """Wrap angles (radians) into the half-open interval (-pi, pi]."""
    wrapped = np.mod(angle + np.pi, 2.0 * np.pi) - np.pi
    # np.mod maps exactly -pi to -pi; move it to +pi to honour (-pi, pi].
    wrapped[wrapped <= -np.pi] += 2.0 * np.pi
    return wrapped


def simulate_trajectory(
    duration_s: float = 600.0,
    dt: float = 0.01,
    seed: int = 0,
    arena_scale: float = 1.0,
    aspect: float = 1.0,
) -> dict:
    """Simulate a random-foraging trajectory and return raw arrays.

    Parameters
    ----------
    duration_s : float
        Total simulated time in seconds.
    dt : float
        Integration / sampling step in seconds.
    seed : int
        Seed for numpy's global RNG (ratinabox draws from it), making the run
        deterministic.
    arena_scale : float
        Height of the rectangular arena in metres.
    aspect : float
        Width / height ratio. With the defaults the arena is 1 m x 1 m.

    Returns
    -------
    dict with numpy arrays:
        t       [N]    seconds
        pos     [N, 2] metres (x in [0, aspect*scale], y in [0, scale])
        heading [N]    radians, wrapped to (-pi, pi]
        speed   [N]    m/s
    """
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    if dt <= 0:
        raise ValueError("dt must be positive")
    if arena_scale <= 0 or aspect <= 0:
        raise ValueError("arena_scale and aspect must be positive")

    n_steps = int(round(duration_s / dt))

    # ratinabox samples the initial position and heading from numpy's global
    # RNG, so seeding here makes the whole simulation reproducible.
    np.random.seed(seed)

    env = Environment(params={"scale": float(arena_scale), "aspect": float(aspect)})
    agent = Agent(
        env,
        params={
            "dt": float(dt),
            # Defaults give a Sargolini-matched, non-wall-following random walk.
            "thigmotaxis": 0.5,
            "save_history": True,
        },
    )

    t = np.empty(n_steps, dtype=np.float64)
    pos = np.empty((n_steps, 2), dtype=np.float64)
    heading = np.empty(n_steps, dtype=np.float64)
    speed = np.empty(n_steps, dtype=np.float64)

    for i in range(n_steps):
        agent.update()
        t[i] = agent.t
        pos[i] = agent.pos
        # head_direction is a smoothed unit vector; convert to an angle.
        hd = agent.head_direction
        heading[i] = np.arctan2(hd[1], hd[0])
        speed[i] = np.linalg.norm(agent.measured_velocity)

    heading = _wrap_heading(heading)

    return {
        "t": t,
        "pos": pos,
        "heading": heading,
        "speed": speed,
    }


def summary_stats(traj: dict, moving_threshold: float = MOVING_THRESHOLD_MPS) -> dict:
    """Compute human-readable summary statistics for a trajectory dict."""
    t = traj["t"]
    pos = traj["pos"]
    speed = traj["speed"]

    diffs = np.diff(pos, axis=0)
    step_dist = np.linalg.norm(diffs, axis=1)
    path_length = float(step_dist.sum())

    duration = float(t[-1] - t[0] + np.median(np.diff(t))) if len(t) > 1 else 0.0
    mean_speed = float(speed.mean())
    fraction_moving = float((speed > moving_threshold).mean())

    # Arena coverage: fraction of a 20x20 grid of the arena that was visited.
    lo = pos.min(axis=0)
    hi = pos.max(axis=0)
    span = hi - lo
    n_bins = 20
    if np.all(span > 0):
        counts, _, _ = np.histogram2d(
            pos[:, 0],
            pos[:, 1],
            bins=n_bins,
            range=[[lo[0], hi[0]], [lo[1], hi[1]]],
        )
        coverage_grid = float((counts > 0).mean())
    else:
        coverage_grid = 0.0

    return {
        "duration_s": duration,
        "n_samples": int(len(t)),
        "dt_s": float(np.median(np.diff(t))) if len(t) > 1 else float("nan"),
        "path_length_m": path_length,
        "mean_speed_mps": mean_speed,
        "fraction_moving": fraction_moving,
        "bbox_min": lo,
        "bbox_max": hi,
        "bbox_area_m2": float(np.prod(span)),
        "coverage_20x20_grid": coverage_grid,
    }


def print_summary(stats: dict) -> None:
    print("Trajectory summary")
    print(f"  duration              : {stats['duration_s']:.2f} s")
    print(f"  samples               : {stats['n_samples']} (dt = {stats['dt_s']:.4f} s)")
    print(f"  path length           : {stats['path_length_m']:.2f} m")
    print(f"  mean speed            : {stats['mean_speed_mps']:.4f} m/s")
    print(
        f"  fraction moving (>0.03): {stats['fraction_moving'] * 100:.1f} %"
    )
    lo, hi = stats["bbox_min"], stats["bbox_max"]
    print(f"  bbox min              : ({lo[0]:.3f}, {lo[1]:.3f}) m")
    print(f"  bbox max              : ({hi[0]:.3f}, {hi[1]:.3f}) m")
    print(f"  bbox area             : {stats['bbox_area_m2']:.3f} m^2")
    print(
        f"  arena coverage (20x20): {stats['coverage_20x20_grid'] * 100:.1f} %"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--duration", type=float, default=600.0, help="seconds")
    parser.add_argument("--dt", type=float, default=0.01, help="time step (s)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arena-scale", type=float, default=1.0, help="arena height (m)")
    parser.add_argument("--aspect", type=float, default=1.0, help="width/height ratio")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_NPZ,
        help=f"output .npz path (default: {DEFAULT_NPZ})",
    )
    args = parser.parse_args(argv)

    traj = simulate_trajectory(
        duration_s=args.duration,
        dt=args.dt,
        seed=args.seed,
        arena_scale=args.arena_scale,
        aspect=args.aspect,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        t=traj["t"],
        pos=traj["pos"],
        heading=traj["heading"],
        speed=traj["speed"],
    )

    print_summary(summary_stats(traj))
    print(f"\nSaved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
