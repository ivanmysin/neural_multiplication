"""Publication-style summary figure for data/trajectory.npz.

    .venv/bin/python sim/plot_trajectory.py

Writes figures/trajectory.png with four panels:
    (a) 2-D path coloured by speed
    (b) speed vs time (first 60 s)
    (c) heading distribution
    (d) occupancy heatmap
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: must be set before pyplot import

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NPZ = REPO_ROOT / "data" / "trajectory.npz"
DEFAULT_FIG = REPO_ROOT / "figures" / "trajectory.png"


def load_trajectory(path: Path) -> dict:
    with np.load(path) as f:
        return {k: f[k] for k in ("t", "pos", "heading", "speed")}


def plot_trajectory(traj: dict, out_path: Path) -> None:
    t = traj["t"]
    pos = traj["pos"]
    heading = traj["heading"]
    speed = traj["speed"]

    fig, axes = plt.subplots(2, 2, figsize=(10, 9), constrained_layout=True)
    ax_path, ax_speed, ax_head, ax_occ = axes.ravel()

    # (a) Path coloured by speed -------------------------------------------
    xy = pos.reshape(-1, 1, 2)
    segments = np.concatenate([xy[:-1], xy[1:]], axis=1)
    seg_speed = 0.5 * (speed[:-1] + speed[1:])
    lc = LineCollection(segments, cmap="viridis", linewidths=0.6)
    lc.set_array(seg_speed)
    ax_path.add_collection(lc)
    # Round the arena extent up to the nearest 0.1 m so the full box is shown.
    x_max = np.ceil(pos[:, 0].max() * 10) / 10
    y_max = np.ceil(pos[:, 1].max() * 10) / 10
    ax_path.set_xlim(0.0, x_max)
    ax_path.set_ylim(0.0, y_max)
    ax_path.set_aspect("equal")
    ax_path.set_xlabel("x (m)")
    ax_path.set_ylabel("y (m)")
    ax_path.set_title("(a) Foraging path (colour = speed)")
    cbar = fig.colorbar(lc, ax=ax_path, fraction=0.046, pad=0.04)
    cbar.set_label("speed (m/s)")

    # (b) Speed vs time, first 60 s ----------------------------------------
    mask = t <= 60.0
    ax_speed.plot(t[mask], speed[mask], color="#1f4e79", lw=0.6)
    ax_speed.axhline(0.03, color="#c0504d", ls="--", lw=0.8, label="0.03 m/s")
    ax_speed.set_xlabel("time (s)")
    ax_speed.set_ylabel("speed (m/s)")
    ax_speed.set_title("(b) Speed, first 60 s")
    ax_speed.set_xlim(t[mask][0], t[mask][-1])
    ax_speed.legend(loc="upper right", frameon=False)

    # (c) Heading distribution ---------------------------------------------
    counts, edges = np.histogram(heading, bins=36, range=(-np.pi, np.pi))
    centres = 0.5 * (edges[:-1] + edges[1:])
    width = edges[1] - edges[0]
    ax_head.bar(centres, counts, width=width, color="#4f81bd", edgecolor="none")
    ax_head.set_xlabel("heading (rad)")
    ax_head.set_ylabel("samples")
    ax_head.set_title("(c) Heading distribution")
    ax_head.set_xlim(-np.pi, np.pi)
    ax_head.set_xticks(
        [-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi],
        [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"],
    )

    # (d) Occupancy heatmap ------------------------------------------------
    h, xedges, yedges = np.histogram2d(
        pos[:, 0],
        pos[:, 1],
        bins=50,
        range=[[0.0, pos[:, 0].max()], [0.0, pos[:, 1].max()]],
    )
    # Convert counts to fraction of total time spent per bin.
    occ = h.T / h.sum()
    im = ax_occ.imshow(
        occ,
        origin="lower",
        extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
        cmap="magma",
        aspect="equal",
    )
    ax_occ.set_xlabel("x (m)")
    ax_occ.set_ylabel("y (m)")
    ax_occ.set_title("(d) Occupancy")
    cbar2 = fig.colorbar(im, ax=ax_occ, fraction=0.046, pad=0.04)
    cbar2.set_label("fraction of time per bin")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {out_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot a saved trajectory.")
    parser.add_argument("--input", type=Path, default=DEFAULT_NPZ)
    parser.add_argument("--out", type=Path, default=DEFAULT_FIG)
    args = parser.parse_args(argv)

    if not args.input.exists():
        raise SystemExit(
            f"{args.input} not found. Run `python sim/trajectory.py` first."
        )

    traj = load_trajectory(args.input)
    plot_trajectory(traj, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
