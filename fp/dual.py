"""Двухрецепторная модель: КАЖДЫЙ вход имеет и AMPA-, и NMDA-компоненту.

Вопрос: можно ли получить перемножение A·B, если каждый из двух входов
приходит через смесь AMPA и NMDA (а не A=NMDA, B=AMPA, как в базовой модели)?

Теория. Полная синаптическая проводимость к входу i:
    G_i(V) = gA_i · sA_i + gN_i · sN_i · B(V),
где sA_i = steady(r_i, τ_AMPA), sN_i = steady(r_i, τ_NMDA), B(V) — Mg-блок.
Ток: I = Σ_i G_i(V)·(E−V). Если оба входа имеют ОДИНАКОВУЮ смесь
(gA_A=gA_B, gN_A=gN_B), то I зависит только от (sA_A+sA_B, sN_A+sN_B) —
то есть от суммы, и произведение невозможно (аддитивность). Значит,
перемножение требует АСИММЕТРИИ: один вход — «затвор» (преимущественно AMPA,
линеен), другой — «сигнал» (преимущественно NMDA, потенциал-зависимый).

Этот модуль проверяет теорию численно и ищет область параметров.
"""
from __future__ import annotations

import numpy as np

from fp.physio import (PhysioParams, _grid, drift, stationary, steady_fraction)


def drift_dual(V, p: PhysioParams, sA_A, sN_A, sA_B, sN_B,
               gA_A, gN_A, gA_B, gN_B):
    """Дрейф dV/dt для двух входов, каждый с AMPA+NMDA.

    sA_* — фракции открытых AMPA-каналов, sN_* — NMDA-каналов соответствующего
    входа; gA_*, gN_* — их проводимости (мС/см²). Возбуждающие реверсии = 0.
    """
    V = np.asarray(V, dtype=float)
    E = p.E_AMPA  # = 0 мВ
    a = -p.g_L * (V - p.E_L)
    B = p.B(V)
    # вход A
    gA_eff = gA_A * sA_A + gN_A * sN_A * B
    # вход B
    gB_eff = gA_B * sA_B + gN_B * sN_B * B
    a = a + (gA_eff + gB_eff) * (E - V)
    a = a + p.I_inj
    return a / p.C_m


def rate_dual(rA, rB, p: PhysioParams, gA_A, gN_A, gA_B, gN_B):
    """Стационарная частота (Гц) для входов с частотами rA, rB (Гц)."""
    V, dV, n = _grid(p)
    sA_A = steady_fraction(rA, p.tau_AMPA)
    sN_A = steady_fraction(rA, p.tau_NMDA)
    sA_B = steady_fraction(rB, p.tau_AMPA)
    sN_B = steady_fraction(rB, p.tau_NMDA)
    a = drift_dual(V, p, sA_A, sN_A, sA_B, sN_B, gA_A, gN_A, gA_B, gN_B)
    return 1000.0 * stationary(V, a, p.D, p.V_reset, p.tau_rp)[1]


def matrix(rAs, rBs, p, gA_A, gN_A, gA_B, gN_B):
    return np.array([[rate_dual(a, b, p, gA_A, gN_A, gA_B, gN_B) for b in rBs]
                     for a in rAs])


def conjunctivity(M, rAs, rBs):
    """Метрики «конъюнктивности» матрицы отклика M.

    Главный критерий — **sum_r2**: насколько отклик объясняется как функция
    ТОЛЬКО суммы входов, `M(rA,rB) ≈ F(rA+rB)`. Модель F(rA+rB) — это
    каноническая «аддитивная» система (синаптическая сумма). Если sum_r2 ≈ 1,
    клетка аддитивна (не перемножает). Если sum_r2 << 1 — отклик НЕ сводится к
    сумме, т.е. есть настоящая конъюнкция. Метрика робастна к нелинейности
    F и к насыщению синапсов (группируем по точной сумме и берём среднее).

    product_r2 : R² произведения k·rA·rB (справочно; у аддитивной системы тоже
                 может быть высоким из-за монотонности — НЕ доказательство)
    base_hz    : среднее по нулевой строке/столбцу (насколько клетка молчит)
    peak_hz    : максимум
    """
    A, B = np.meshgrid(rAs, rBs, indexing="ij")
    x = A.ravel().astype(float); y = B.ravel().astype(float); m = M.ravel()
    if np.std(m) < 1e-9 or np.max(m) < 1e-9:
        return dict(product_r2=float("nan"), sum_r2=float("nan"),
                    base_hz=float(np.mean(m)), peak_hz=float(np.max(m)))
    # произведение (справочно)
    P = (x * y)
    k = (P @ m) / (P @ P + 1e-12)
    r2p = 1 - np.sum((m - k * P) ** 2) / np.sum((m - m.mean()) ** 2)
    # --- ГЛАВНЫЙ критерий: разброс отклика вдоль антидиагоналей rA+rB=const.
    # Аддитивная система (одинаковые рецепторы) зависит ТОЛЬКО от суммы, поэтому
    # вдоль антидиагонали отклик постоянен (CV≈0). У перемножения отклик вдоль
    # антидиагонали меняется (при (1,8) и (4,5) одна сумма, разные произведения).
    # acv = средний по антидиагоналям коэф. вариации (std/mean). 0 => аддитивно.
    acv_vals = []
    for ssum in np.unique((A + B).ravel()):
        vals = M[(A + B) == ssum]
        if vals.size >= 3 and np.mean(vals) > 1e-6:
            acv_vals.append(np.std(vals) / np.mean(vals))
    acv = float(np.mean(acv_vals)) if acv_vals else float("nan")
    zc = (A.ravel() == 0) | (B.ravel() == 0)
    return dict(product_r2=float(r2p), acv=acv,
                base_hz=float(np.mean(m[zc])), peak_hz=float(np.max(m)))
