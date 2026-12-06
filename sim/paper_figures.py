"""Clean figures for the reader-facing article (paper-style).

Produces:
    figures/paper_mechanism.png  — Mg-block B(V), effective NMDA gain, and the
                                   gate working window
    figures/paper_matrix.png     — conjunctive response r(r_A,r_B) heatmap and
                                   the product fit
    figures/paper_limits.png     — where the gate works: dynamic range in V and
                                   in input rate

    PYTHONPATH=. .venv/bin/python sim/paper_figures.py
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fp.physio import population_rate, PhysioParams
from sim.fp_sim import make_conj_params


def fig_mechanism():
    p = make_conj_params()
    V = np.linspace(-70, -40, 400)
    B = p.B(V)
    driving = p.E_NMDA - V               # мВ
    gain = B * driving                    # эффективный «усилитель» (с точностью до g)

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.7))
    ax[0].plot(V, B, color="#1f5fa9", lw=2)
    ax[0].axvspan(-60, -45, color="#1f5fa9", alpha=0.08)
    ax[0].axvline(-60, color="grey", ls="--", lw=0.8)
    ax[0].axvline(-45, color="grey", ls="--", lw=0.8)
    ax[0].set_xlabel("мембранный потенциал V, мВ")
    ax[0].set_ylabel("Mg²⁺-блок B(V)")
    ax[0].set_title("(a) Доля открытых NMDA-каналов")
    ax[0].text(-59.5, 0.012, "E$_L$", fontsize=8, color="grey")
    ax[0].text(-46, 0.012, "V$_{th}$", fontsize=8, color="grey")

    ax[1].plot(V, driving, color="#c43d1f", lw=2)
    ax[1].set_xlabel("V, мВ")
    ax[1].set_ylabel("E$_{NMDA}$ − V, мВ")
    ax[1].set_title("(b) Движущая сила NMDA")

    ax[2].plot(V, gain, color="#2a9d8f", lw=2)
    ax[2].axvspan(-60, -45, color="#2a9d8f", alpha=0.08)
    ax[2].set_xlabel("V, мВ")
    ax[2].set_ylabel("B(V)·(E$_{NMDA}$−V)")
    ax[2].set_title("(c) Эффективный усилитель входа A")
    # mark the working window
    for a in ax:
        a.set_xlim(-70, -40)
    fig.suptitle("Механизм гейтирования: вход B деполяризует клетку и снимает "
                 "Mg-блок с NMDA-канала входа A", fontsize=11)
    fig.tight_layout()
    fig.savefig("figures/paper_mechanism.png", bbox_inches="tight")
    print("saved figures/paper_mechanism.png")


def fig_matrix():
    p = make_conj_params()
    rAs = np.array([0, 1, 2, 4, 6, 8], float)
    rBs = np.array([0, 1, 2, 4, 6, 8], float)
    M = np.array([[population_rate(a, b, p) for b in rBs] for a in rAs])

    A, B = np.meshgrid(rAs, rBs, indexing="ij")
    X = (A * B).ravel(); y = M.ravel()
    beta = (X @ y) / (X @ X)
    r2 = 1 - np.sum((y - beta * X) ** 2) / np.sum((y - y.mean()) ** 2)
    corr = np.corrcoef(X, y)[0, 1]
    pred = beta * A * B

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    for ax, mat, title in [
        (axes[0], M, f"Отклик FP-модели, Гц\n(пик {M.max():.0f})"),
        (axes[1], pred, f"Модель k·r$_A$·r$_B$\nR²={r2:.3f}, r={corr:.3f}"),
    ]:
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="viridis",
                       extent=[-0.5, len(rBs) - 0.5, -0.5, len(rAs) - 0.5])
        ax.set_xticks(range(len(rBs))); ax.set_xticklabels([f"{b:.0f}" for b in rBs])
        ax.set_yticks(range(len(rAs))); ax.set_yticklabels([f"{a:.0f}" for a in rAs])
        ax.set_xlabel("частота входа B (AMPA), Гц")
        ax.set_ylabel("частота входа A (NMDA), Гц")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label="Гц")

    ax = axes[2]
    ax.scatter(y, pred, s=40, color="#1f5fa9")
    lim = [0, max(y.max(), pred.max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlabel("FP-модель, Гц"); ax.set_ylabel("k·r$_A$·r$_B$, Гц")
    ax.set_title("(c) Конъюнктивная структура")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.text(0.05, 0.92, f"R²={r2:.3f}\ncorr={corr:.3f}", transform=ax.transAxes,
            fontsize=9, va="top")
    fig.suptitle("Перемножение входов: отклик пропорционален произведению частот", fontsize=11)
    fig.tight_layout()
    fig.savefig("figures/paper_matrix.png", bbox_inches="tight")
    print("saved figures/paper_matrix.png")


if __name__ == "__main__":
    fig_mechanism()
    fig_matrix()
