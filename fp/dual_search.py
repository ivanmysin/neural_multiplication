"""Поиск области параметров, где ДВУХРЕЦЕПТОРНАЯ система перемножает входы.

Систематически проверяем три гипотезы:
  H1. Симметричные входы (одинаковая AMPA/NMDA-смесь) НЕ перемножают (аддитивны).
  H2. Асимметричные входы (A ~ NMDA, B ~ AMPA) перемножают в широкой области.
  H3. «Полудифференцированный» случай: каждый вход имеет обе компоненты, но с
      разным балансом — находим область, где произведение лучше суммы.

Запуск:
    PYTHONPATH=. .venv/bin/python fp/dual_search.py
"""
from __future__ import annotations

import itertools
import json

import numpy as np

from fp.dual import matrix, conjunctivity
from sim.fp_sim import make_conj_params

RAS = np.array([0, 1, 2, 4, 6, 8], float)
RBS = np.array([0, 1, 2, 4, 6, 8], float)


def run_case(label, p, gA_A, gN_A, gA_B, gN_B, verbose=True):
    M = matrix(RAS, RBS, p, gA_A, gN_A, gA_B, gN_B)
    met = conjunctivity(M, RAS, RBS)
    if verbose:
        print(f"\n{label}")
        print(f"  gA_A={gA_A:.2f} gN_A={gN_A:.2f} | gA_B={gA_B:.2f} gN_B={gN_B:.2f}")
        print(f"  product R2={met['product_r2']:+.3f}  INTERACTION={met['interaction_frac']:+.4f}"
              f" (0=аддитивно, >0=взаимодействие)  base={met['base_hz']:.2f} Hz"
              f"  peak={met['peak_hz']:.1f} Hz")
        print("      " + " ".join(f"{b:6.0f}" for b in RBS))
        for i, a in enumerate(RAS):
            print(f"  A={a:3.0f} " + " ".join(f"{v:6.2f}" for v in M[i]))
    return met, M


def h1_symmetric():
    print("=" * 70)
    print("H1. СИММЕТРИЧНЫЕ входы (одинаковая AMPA/NMDA-смесь) -> аддитивно")
    print("=" * 70)
    p = make_conj_params()
    out = {}
    cases = {
        "чистый AMPA + AMPA": (0.5, 0.0, 0.5, 0.0),
        "чистый NMDA + NMDA": (0.0, 0.5, 0.0, 0.5),
        "смесь 50/50 + 50/50": (0.35, 0.35, 0.35, 0.35),
        "смесь 70/30 + 70/30": (0.35, 0.15, 0.35, 0.15),
    }
    for lab, (aA, nA, aB, nB) in cases.items():
        out[lab] = run_case(lab, p, aA, nA, aB, nB)[0]
    return out


def h2_asymmetric():
    print("\n" + "=" * 70)
    print("H2. АСИММЕТРИЯ (A~NMDA, B~AMPA) -> произведение")
    print("=" * 70)
    p = make_conj_params()
    return run_case("A: 100% NMDA, B: 100% AMPA", p, 0.0, 0.2, 0.5, 0.0)[0]


def h3_partial_grid():
    print("\n" + "=" * 70)
    print("H3. Обе компоненты у КАЖДОГО входа: скан баланса AMPA:NMDA")
    print("=" * 70)
    # Каждый вход имеет обе компоненты. Параметризуем балансом b in [0,1]:
    #   вход A: (gA_A, gN_A) = g*(1-bA)*..., bA*...
    #   вход B: (gA_B, gN_B)
    # Фиксируем суммарную проводимость на вход ~0.5 и ищем, где product>additive.
    p = make_conj_params()
    results = []
    bvals = [0.0, 0.25, 0.5, 0.75, 1.0]
    g_tot = 0.5
    for bA in bvals:
        for bB in bvals:
            # b — доля NMDA; AMPA-доля = 1-b
            gA_A = g_tot * (1 - bA); gN_A = g_tot * bA
            gA_B = g_tot * (1 - bB); gN_B = g_tot * bB
            met = conjunctivity(matrix(RAS, RBS, p, gA_A, gN_A, gA_B, gN_B),
                                RAS, RBS)
            results.append((bA, bB, gA_A, gN_A, gA_B, gN_B, met))
    # печатаем таблицу product R2
    print("\n INTERACTION FRACTION (0=аддитивно, >0=взаимодействие):")
    print("        " + " ".join(f"bB={b:.2f}" for b in bvals))
    for bA in bvals:
        row = [r for r in results if abs(r[0] - bA) < 1e-9]
        print(f" bA={bA:.2f} " + " ".join(f"{r[6]['interaction_frac']:7.3f}" for r in row))
    print("\n product R2 (справочно):")
    print("        " + " ".join(f"bB={b:.2f}" for b in bvals))
    for bA in bvals:
        row = [r for r in results if abs(r[0] - bA) < 1e-9]
        print(f" bA={bA:.2f} " + " ".join(f"{r[6]['product_r2']:7.3f}" for r in row))
    best = max(results, key=lambda r: (r[6]["interaction_frac"] if np.isfinite(r[6]["interaction_frac"]) else -9))
    print(f"\n Наибольшее взаимодействие: bA={best[0]} bB={best[1]} -> {best[6]}")
    return results


def h4_offcenter():
    """Асимметрия не 0/100, а частичная: у сигнала немного AMPA, у затвора
    немного NMDA. Насколько робастно произведение?"""
    print("\n" + "=" * 70)
    print("H4. Частичная асимметрия: добавляем AMPA к сигналу и NMDA к затвору")
    print("=" * 70)
    p = make_conj_params()
    # базовый асимметричный: A=gN 0.2, B=gA 0.5
    print(" INTERACTION: лепта AMPA в A (gA_A) x лепта NMDA в B (gN_B):")
    for gA_A in [0.0, 0.05, 0.1, 0.2]:
        line = []
        for gN_B in [0.0, 0.02, 0.05, 0.1]:
            met = conjunctivity(matrix(RAS, RBS, p, gA_A, 0.2, 0.5, gN_B), RAS, RBS)
            line.append(f"{met['interaction_frac']:6.3f}")
        print(f"   gA_A={gA_A:.2f}: " + " ".join(line))
    return None


if __name__ == "__main__":
    r = {}
    r["h1"] = h1_symmetric()
    r["h2"] = h2_asymmetric()
    h3_partial_grid()
    h4_offcenter()
