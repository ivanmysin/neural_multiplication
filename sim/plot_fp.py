"""Figure: FP-simulation vs article-based approximation for MEC conjunctive cells.

Reads data/fp_conjunctive.npz and data/fp_metrics.json (produced by sim/fp_sim.py)
and renders a publication-quality comparison.

    .venv/bin/python sim/plot_fp.py
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

TYPES = [
    ("HD_x_CB", "HD × CB", "head direction", "centre bearing"),
    ("CB_x_CD", "CB × CD", "centre bearing", "centre distance"),
    ("HD_x_grid", "HD × grid", "head direction", "grid phase"),
]

FP_COLOR = "#1f5fa9"
PRED_COLOR = "#c43d1f"


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 150, "savefig.dpi": 200,
    })


def main():
    style()
    d = np.load("data/fp_conjunctive.npz")
    met = json.load(open("data/fp_metrics.json"))

    fig = plt.figure(figsize=(11.5, 8.5))
    gs = GridSpec(3, 4, figure=fig, width_ratios=[1, 1, 1, 0.06],
                  hspace=0.42, wspace=0.35)

    for row, (key, label, xlab, ylab) in enumerate(TYPES):
        m_fp = d[f"map_fp_{key}"] if f"map_fp_{key}" in d else None
        m_pr = d[f"map_pred_{key}"] if f"map_pred_{key}" in d else None
        r_fp = d[f"r_fp_{key}"]
        r_pr = d[f"r_pred_{key}"]
        mm = met[key]

        if m_fp is not None:
            vmax = np.nanpercentile(np.r_[m_fp.ravel(), m_pr.ravel()], 99)
            ax = fig.add_subplot(gs[row, 0])
            im = ax.imshow(m_fp.T, origin="lower", aspect="auto",
                           extent=[0, 1, 0, 1], cmap="viridis",
                           vmin=0, vmax=vmax)
            ax.set_title(f"FP model — {label}\nR²={mm['r2']:.3f}, r={mm['corr']:.3f}")
            ax.set_xlabel(f"{xlab} (norm.)"); ax.set_ylabel(f"{ylab} (norm.)")

            ax2 = fig.add_subplot(gs[row, 1])
            ax2.imshow(m_pr.T, origin="lower", aspect="auto",
                       extent=[0, 1, 0, 1], cmap="magma",
                       vmin=0, vmax=vmax)
            ax2.set_title(f"Article approximation — {label}\n(peak {mm['peak_hz']:.1f} Hz)")
            ax2.set_xlabel(f"{xlab} (norm.)"); ax2.set_ylabel(f"{ylab} (norm.)")
            cax = fig.add_subplot(gs[row, 3])
            fig.colorbar(im, cax=cax, label="Hz")
        else:
            ax = fig.add_subplot(gs[row, 0:2])
            ax.set_title(f"FP model — {label} (cascade)")

        # trace overlay: subsample for clarity
        ax3 = fig.add_subplot(gs[row, 2])
        n = len(r_fp)
        sl = slice(0, min(n, 6000), 5)   # first 60 s at dt=10 ms, thinned
        t = np.arange(len(r_fp[sl])) * 0.05
        ax3.plot(t, r_fp[sl], color=FP_COLOR, lw=1.0, label="FP")
        ax3.plot(t, r_pr[sl], color=PRED_COLOR, lw=0.9, ls="--", label="analytic")
        ax3.set_title(f"rate traces — {label}")
        ax3.set_xlabel("time (s)"); ax3.set_ylabel("Hz")
        ax3.legend(frameon=False, fontsize=8)

    fig.suptitle("Physiological Fokker–Planck conjunctive cells vs article-based "
                 "product approximation (ratinabox trajectory, 600 s)",
                 fontsize=11, y=0.995)
    fig.savefig("figures/fp_vs_analytic.png", bbox_inches="tight")
    print("saved figures/fp_vs_analytic.png")


if __name__ == "__main__":
    main()
