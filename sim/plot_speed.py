"""Рисунок для анализа больших скоростей движения животного.

Читает data/fp_speed_sweep.json.

    .venv/bin/python sim/plot_speed.py
"""
from __future__ import annotations

import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TYPES = [("HD_x_CB", "HD × CB"), ("CB_x_CD", "CB × CD"), ("HD_x_grid", "HD × grid")]
COLORS = {"HD_x_CB": "#1f5fa9", "CB_x_CD": "#c43d1f", "HD_x_grid": "#2a9d8f"}
MARKERS = {"HD_x_CB": "o", "CB_x_CD": "s", "HD_x_grid": "^"}


def main():
    d = json.load(open("data/fp_speed_sweep.json"))
    runs = d["runs"]
    speeds = [r["speed"] for r in runs]

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.dpi": 200})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))

    # (a) R² конъюнктивной структуры vs скорость: динамика и квазистатика
    ax = axes[0]
    for key, lab in TYPES:
        yd = [r["types"][key]["metrics"]["r2"] for r in runs]
        yq = [r["types"][key]["qs_metrics"]["r2"] for r in runs]
        ax.plot(speeds, yd, "-" + MARKERS[key], color=COLORS[key], label=lab + " (дин.)")
        ax.plot(speeds, yq, "--" + MARKERS[key], color=COLORS[key], alpha=0.5,
                label=lab + " (квазист.)")
    ax.set_xscale("log")
    ax.set_xlabel("средняя скорость, м/с")
    ax.set_ylabel("R² (FP vs $k f_A f_B$)")
    ax.set_title("(a) Конъюнктивная структура")
    ax.axhline(0, color="grey", lw=0.5)
    ax.legend(frameon=False, fontsize=6.5, ncol=2)

    # (b) отношение динамика/квазистатика → 1 при высоких скоростях
    ax = axes[1]
    for key, lab in TYPES:
        y = [r["types"][key]["gain_dyn_over_qs"] for r in runs]
        ax.plot(speeds, y, "-" + MARKERS[key], color=COLORS[key], label=lab)
    ax.axhline(1.0, color="grey", lw=0.6, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("средняя скорость, м/с")
    ax.set_ylabel("$\\langle r_{dyn}\\rangle / \\langle r_{qs}\\rangle$")
    ax.set_title("(b) Эффект конечного $\\tau_m$")
    ax.legend(frameon=False, fontsize=8)

    # (c) квазистатический контроль: скорость-инвариантный (R² vs speed)
    ax = axes[2]
    for key, lab in TYPES:
        yq = [r["types"][key]["qs_metrics"]["r2"] for r in runs]
        ax.plot(speeds, yq, "--" + MARKERS[key], color=COLORS[key], alpha=0.55)
        yd = [r["types"][key]["metrics"]["r2"] for r in runs]
        ax.plot(speeds, yd, "-" + MARKERS[key], color=COLORS[key])
    ax.set_xscale("log")
    ax.set_xlabel("средняя скорость, м/с")
    ax.set_ylabel("R²")
    ax.set_title("(c) Падение — только от динамики")
    ax.text(0.05, 0.10, "штрих = квазистатика (контроль)\nлиния = динамика",
            transform=ax.transAxes, fontsize=7, va="bottom")

    fig.suptitle("Влияние скорости движения на конъюнктивный отклик "
                 "(физиологическая FP-модель, 58-метровый путь)", fontsize=11)
    fig.tight_layout()
    fig.savefig("figures/fp_speed_sweep.png", bbox_inches="tight")
    print("saved figures/fp_speed_sweep.png")


if __name__ == "__main__":
    main()
