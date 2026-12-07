"""Фигура для вопроса «AMPA+NMDA в каждом входе»: где система перемножает.

  (a) heatmap «взаимодействия» CV по (bA, bB) — доле NMDA в каждом входе;
  (b) срез вдоль r_A + r_B = const: аддитивная система плоская, перемножающая —
      сильно меняется;
  (c) то же для нескольких сумм — картина взаимодействия.

    PYTHONPATH=. .venv/bin/python sim/dual_figure.py
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fp.dual import matrix, conjunctivity, rate_dual
from sim.fp_sim import make_conj_params

RF = np.arange(0, 11, 0.5)           # мелкая сетка для срезов
BVAL = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
G = 0.5


def cv_of(p, bA, bB):
    gA_A, gN_A = G * (1 - bA), G * bA
    gA_B, gN_B = G * (1 - bB), G * bB
    M = matrix(RF, RF, p, gA_A, gN_A, gA_B, gN_B)
    return conjunctivity(M, RF, RF), M


def slice_sum(p, bA, bB, ssum):
    """Отклик вдоль rA+rB=ssum как функция rA."""
    gA_A, gN_A = G * (1 - bA), G * bA
    gA_B, gN_B = G * (1 - bB), G * bB
    rA = np.arange(0, ssum + 0.01, 0.5)
    rB = ssum - rA
    return rA, np.array([rate_dual(a, b, p, gA_A, gN_A, gA_B, gN_B)
                         for a, b in zip(rA, rB)])


def main():
    p = make_conj_params()
    CV = np.zeros((len(BVAL), len(BVAL)))
    for i, bA in enumerate(BVAL):
        for j, bB in enumerate(BVAL):
            CV[i, j] = cv_of(p, bA, bB)[0]["acv"]

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.dpi": 200})
    fig = plt.figure(figsize=(13, 4.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1, 1], wspace=0.45)

    # (a) heatmap
    ax = fig.add_subplot(gs[0])
    im = ax.imshow(CV, origin="lower", cmap="magma", vmin=0, vmax=0.75)
    ax.set_xticks(range(len(BVAL))); ax.set_xticklabels([f"{b:.2f}" for b in BVAL])
    ax.set_yticks(range(len(BVAL))); ax.set_yticklabels([f"{b:.2f}" for b in BVAL])
    ax.set_xlabel("доля NMDA во входе B")
    ax.set_ylabel("доля NMDA во входе A")
    ax.set_title("(a) Степень перемножения (CV)")
    for i in range(len(BVAL)):
        for j in range(len(BVAL)):
            ax.text(j, i, f"{CV[i, j]:.2f}", ha="center", va="center",
                    color="white" if CV[i, j] < 0.45 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, label="CV вдоль r$_A$+r$_B$=const")
    ax.plot([-0.5, len(BVAL) - 0.5], [-0.5, len(BVAL) - 0.5], "w--", lw=0.8,
            alpha=0.6, label="симметрия")
    ax.legend(frameon=False, fontsize=7, loc="upper right",
              labelcolor="white")

    # (b) срез вдоль суммы = 10
    ax = fig.add_subplot(gs[1])
    for (bA, bB, lab, col) in [
        (0.5, 0.5, "симметрично 50/50 (аддитивно)", "#1f5fa9"),
        (1.0, 0.0, "A=NMDA, B=AMPA (произведение)", "#c43d1f"),
        (0.0, 1.0, "A=AMPA, B=NMDA (произведение)", "#2a9d8f"),
    ]:
        rA, r = slice_sum(p, bA, bB, 10.0)
        ax.plot(rA, r, "-", color=col, lw=2, label=lab)
    ax.set_xlabel("частота входа A, Гц  (r$_A$+r$_B$=10 Гц)")
    ax.set_ylabel("отклик, Гц")
    ax.set_title("(b) Вдоль одинаковой суммы входов")
    ax.legend(frameon=False, fontsize=7)

    # (c) все суммы для асимметричного случая
    ax = fig.add_subplot(gs[2])
    for ssum, col in [(4, "#8ecae6"), (6, "#219ebc"), (8, "#023047")]:
        rA, r = slice_sum(p, 1.0, 0.0, ssum)
        ax.plot(rA, r, "-", color=col, lw=2, label=f"r$_A$+r$_B$={ssum}")
        rA2, r2 = slice_sum(p, 0.5, 0.5, ssum)
        ax.plot(rA2, r2, "--", color=col, lw=1, alpha=0.7)
    ax.set_xlabel("частота входа A, Гц")
    ax.set_ylabel("отклик, Гц")
    ax.set_title("(c) Асимметрия: сплошн. —\nпроизв., штрих — аддитивно")
    ax.legend(frameon=False, fontsize=7)

    fig.suptitle("Перемножение возникает только при РАЗНОМ составе рецепторов у двух "
                 "входов; одинаковый состав даёт сумму", fontsize=11, y=1.02)
    fig.savefig("figures/dual_receptor.png", bbox_inches="tight")
    print("saved figures/dual_receptor.png")
    for i, bA in enumerate(BVAL):
        print(f" bA={bA:.2f}: " + " ".join(f"{v:6.3f}" for v in CV[i]))


if __name__ == "__main__":
    main()
