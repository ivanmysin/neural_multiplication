"""Publication-quality figures for the analytic conjunctive model.

Headless (Agg).  Reads ``data/analytic_maps.npz`` and the input rates computed
from the trajectory; writes PNGs to ``figures/``.

    .venv/bin/python -m sim.make_figures
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from sim.analytic import product_prediction, static_map  # noqa: E402
from sim.inputs import compute_input_rates, load_params, tuning_report  # noqa: E402
from sim.run_analytic import load_trajectory  # noqa: E402

DATA = _REPO / "data"
FIG = _REPO / "figures"

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 200,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.grid": False,
        "figure.autolayout": False,
    }
)


# --------------------------------------------------------------------------- #
# Figure 1: tuning curves
# --------------------------------------------------------------------------- #
def figure_tuning_curves(params: dict) -> Path:
    report = tuning_report(params)
    from sim.analytic import _cb_shape, _cd_shape, _hd_shape

    hd_angle = np.linspace(-np.pi, np.pi, 361)
    hd = _hd_shape(hd_angle, params)
    cb = _cb_shape(hd_angle, params)
    distance = np.linspace(0.0, np.sqrt(0.5), 200)
    cd = _cd_shape(distance, params) * params["cd"]["peak_hz"]

    fig = plt.figure(figsize=(7.2, 5.4))

    # HD polar
    ax = fig.add_subplot(2, 3, 1, projection="polar")
    ax.plot(hd_angle, hd * params["hd"]["peak_hz"], color="C0", lw=1.8)
    ax.set_title("HD tuning (allocentric)")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_yticks([0, params["hd"]["peak_hz"]])
    ax.tick_params(labelsize=7)

    # CB polar
    ax = fig.add_subplot(2, 3, 2, projection="polar")
    ax.plot(hd_angle, cb * params["cb"]["peak_hz"], color="C2", lw=1.8)
    ax.set_title("CB tuning (egocentric)")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_yticks([0, params["cb"]["peak_hz"]])
    ax.tick_params(labelsize=7)

    # CD linear
    ax = fig.add_subplot(2, 3, 3)
    ax.plot(distance, cd, color="C3", lw=1.8)
    ax.set_xlabel("centre distance (m)")
    ax.set_ylabel("rate (Hz)")
    ax.set_title("CD tuning (linear)")
    ax.text(0.03, 0.95,
            f"slope {params['cd']['slope_hz_per_m']:.1f} Hz/m\n"
            f"(1 m arena; x1/2.14 in 1.5 m)",
            transform=ax.transAxes, va="top", fontsize=7)

    # Grid field 2-D
    ax = fig.add_subplot(2, 3, 4)
    from sim.analytic import grid_rate_map
    grid_info = grid_rate_map(params, module=0, resolution=300)
    grid_rate = grid_info["rate_hz"]
    im = ax.imshow(grid_rate, origin="lower", extent=[0, 1, 0, 1],
                   cmap="inferno", aspect="equal", vmin=0)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"grid module 0 (L={grid_info['spacing_m']} m)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Hz")

    # Grid rate map of a second module
    ax = fig.add_subplot(2, 3, 5)
    grid_info2 = grid_rate_map(params, module=2, resolution=300)
    grid_rate2 = grid_info2["rate_hz"]
    im = ax.imshow(grid_rate2, origin="lower", extent=[0, 1, 0, 1],
                   cmap="inferno", aspect="equal", vmin=0)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"grid module 2 (L={grid_info2['spacing_m']} m)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Hz")

    # Report summary
    ax = fig.add_subplot(2, 3, 6)
    ax.axis("off")
    kg = report["grid_kappas"]
    grid_k_line = ("grid: kg = " + ", ".join(f"{k:.2f}" for k in kg)
                   if len(kg) > 1 else f"grid: kg = {kg[0]:.2f}")
    lines = [
        "Tuning summary",
        "",
        f"HD: k={report['hd_kappa']:.2f}",
        f"    FWHM {report['hd_fwhm_deg']:.0f} deg",
        f"    peak {params['hd']['peak_hz']:.0f} Hz",
        f"CB: k={report['cb_kappa']:.2f}",
        f"    HWHM {report['cb_hwhm_deg']:.0f} deg",
        f"    peak {params['cb']['peak_hz']:.0f} Hz",
        f"CD: {params['cd']['peak_hz']:.0f} Hz peak",
        f"    {report['cd_slope_hz_per_m']:.0f} Hz/m",
        grid_k_line,
        "  radii " + "/".join(f"{r*100:.0f}" for r in report["grid_field_radius_m"]) + " cm",
        f"  L {report['grid_spacings_m']} m",
        f"  ori {report['grid_orientations_deg']} deg",
    ]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left",
            family="monospace", fontsize=6.5)

    fig.suptitle("Article-based input tuning curves", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / "tuning_curves.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure 2: analytic maps (product vs additive)
# --------------------------------------------------------------------------- #
def figure_analytic_maps(params: dict) -> Path:
    types = ["hd_x_cb", "cb_x_cd", "hd_x_grid", "hd_x_cb_x_cd"]
    labels = {
        "hd_x_cb": "HD x CB",
        "cb_x_cd": "CB x CD",
        "hd_x_grid": "HD x grid",
        "hd_x_cb_x_cd": "HD x CB x CD",
    }

    fig, axes = plt.subplots(4, 2, figsize=(8.4, 12.0))
    for row, name in enumerate(types):
        info = static_map(name, params)
        prod = info["product_map"]
        add = info["additive_map"]
        x, y = info["x"], info["y"]

        vmax = max(prod.max(), add.max())
        for col, (mat, title, cmap) in enumerate(
            [
                (prod, f"{labels[name]}: product", "viridis"),
                (add, f"{labels[name]}: additive", "magma"),
            ]
        ):
            ax = axes[row, col]
            im = ax.imshow(
                mat, origin="lower", aspect="auto", cmap=cmap,
                extent=[x[0], x[-1], y[0], y[-1]], vmin=0, vmax=vmax,
            )
            ax.set_xlabel(info["xlabel"])
            ax.set_ylabel(info["ylabel"])
            if col == 0:
                sub = f"rank-1 R2={info['r2_rank1_product']:.3f}"
                if info["note"]:
                    sub += f"\n{info['note']}"
            else:
                sub = f"rank-1 R2={info['r2_rank1_additive']:.3f}"
            ax.set_title(f"{title}\n{sub}", fontsize=7.5)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="norm. rate")

    fig.suptitle(
        "Analytic conjunctive maps: product (rank-1) vs additive (rank-2) control",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / "analytic_maps.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figure 3: rate traces
# --------------------------------------------------------------------------- #
def figure_rate_traces(params: dict) -> Path:
    traj, _ = load_trajectory()
    t, pos, heading = traj["t"], traj["pos"], traj["heading"]
    rates = compute_input_rates(t, pos, heading, params)

    # 60 s window starting at 100 s
    t0, t1 = 100.0, 160.0
    sel = (t >= t0) & (t <= t1)

    hd_best = _best_series(rates["hd"])
    cb_best = _best_series(rates["cb"])
    cd_best = _best_series(rates["cd"])
    prod = product_prediction(rates, ("hd", "cb"))
    from sim.analytic import additive_prediction
    add = additive_prediction(rates, ("hd", "cb"))

    fig, axes = plt.subplots(5, 1, figsize=(10, 8.2), sharex=True)

    axes[0].plot(t[sel], hd_best[sel], color="C0", lw=0.8)
    axes[0].set_ylabel("HD (Hz)")
    axes[0].set_title("Input population rates and the product prediction (60 s)")

    axes[1].plot(t[sel], cb_best[sel], color="C2", lw=0.8)
    axes[1].set_ylabel("CB (Hz)")

    axes[2].plot(t[sel], cd_best[sel], color="C3", lw=0.8)
    axes[2].set_ylabel("CD (Hz)")

    axes[3].plot(t[sel], prod[sel], color="C1", lw=1.0, label="product (HD x CB)")
    axes[3].plot(t[sel], add[sel], color="C7", lw=0.8, ls="--", label="additive control")
    axes[3].set_ylabel("prediction (Hz)")
    axes[3].legend(loc="upper right", fontsize=7, frameon=False)

    # bottom: instantaneous heading/CB geometry (raw wrapped angles)
    cb_angle_deg = np.degrees(
        np.arctan2(0.5 - pos[:, 1], 0.5 - pos[:, 0]) - heading
    )
    cb_angle_deg = (cb_angle_deg + 180.0) % 360.0 - 180.0
    axes[4].plot(t[sel], np.degrees(heading)[sel], color="C0", lw=0.6,
                 label="heading (deg)")
    axes[4].plot(t[sel], cb_angle_deg[sel], color="C2", lw=0.6, alpha=0.8,
                 label="CB angle (deg)")
    axes[4].set_ylabel("angle (deg)")
    axes[4].set_xlabel("time (s)")
    axes[4].legend(loc="upper right", fontsize=7, frameon=False)

    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / "rate_traces.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _best_series(pop_rates: np.ndarray) -> np.ndarray:
    series = np.asarray(pop_rates, dtype=float)
    if series.ndim == 1:
        return series
    idx = int(np.argmax(series.mean(axis=0)))
    return series[:, idx]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    params = load_params()
    outputs = [
        figure_tuning_curves(params),
        figure_analytic_maps(params),
        figure_rate_traces(params),
    ]
    for path in outputs:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
