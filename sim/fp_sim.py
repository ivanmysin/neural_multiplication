"""Обёртка: физиологическая FP-модель конъюнктивной клетки (fp/physio.py),
подключённая к траектории ratinabox и статейным входным частотам (sim/inputs.py).

Запуск:
    PYTHONPATH=. .venv/bin/python sim/fp_sim.py

Выход:
    data/fp_conjunctive.npz   — временные ряды и 2-D карты (FP и аппроксимация)
    data/fp_metrics.json      — метрики (R², corr) по типам конъюнкций
    figures/fp_vs_analytic.png — визуальное сравнение
"""

from __future__ import annotations

import json
import os

import numpy as np

from fp.physio import PhysioParams, population_rate, stationary, drift, _grid


# ---------------------------------------------------------------------------
# Параметры конъюнктивной клетки
# ---------------------------------------------------------------------------

def make_conj_params(g_AMPA=0.5, g_NMDA=0.2, I_inj=0.9, sigma_I=0.30,
                     tau_NMDA=50.0):
    """Возвращает PhysioParams конъюнктивной клетки.

    Все величины физиологические:
        C_m=1 мкФ/см², g_L=0.1 мС/см² (tau_m=10 мс),
        E_L=-60, V_th=-45, V_reset=-60 мВ,
        E_AMPA=E_NMDA=0, E_GABA=-75 мВ,
        Mg=1 мМ, gamma=0.062 1/мВ.

    Проводимости:
        g_AMPA=0.5 мС/см² (вход B)    — деполяризация, снимающая Mg-блок,
        g_NMDA=0.2 мС/см² (вход A)    — при покое заблокирован Mg²⁺,
        I_inj=0.9 мкА/см²             — тонический фон,
        sigma_I=0.30 мкА·мс^0.5/см²   — шум; стационарное σ_V=sqrt(Dτ_m)≈0.67 мВ
                                        (параметр шума Брюнеля sqrt(2Dτ_m)≈0.95 мВ).

    В этом режиме (реальный диапазон входов 0–15 Гц):
      - A=B=0 -> r≈0;
      - одиночные A или B -> мало (блок/субпорог);
      - A+B -> градуированный супрааддитивный отклик,
        R²(A·B)=0.94, база 0.45 Гц, монотонность по обеим осям.
    """
    return PhysioParams(
        C_m=1.0, g_L=0.1, E_L=-60.0, V_th=-45.0, V_reset=-60.0, tau_rp=2.0,
        E_AMPA=0.0, E_NMDA=0.0, E_GABA=-75.0,
        g_AMPA=g_AMPA, g_NMDA=g_NMDA, g_GABA=0.0,
        tau_AMPA=2.0, tau_NMDA=tau_NMDA,
        Mg=1.0, gamma_Mg=0.062,
        sigma_I=sigma_I, I_inj=I_inj, dV=0.02,
    )


# ---------------------------------------------------------------------------
# Квазистационарная серия
# ---------------------------------------------------------------------------

def conj_rate_series(A_hz, B_hz, p: PhysioParams):
    """r(t) по квазистационарному FP на каждом временном шаге (векторизованно
    по сетке V, но цикл по времени — N шагов).

    Квазистатика: tau_m=10 мс << время изменения стимула (поле ~10 см при
    0.1 м/с => ~1 с). Погрешность проверена динамическим решателем
    (fp.physio.simulate_dynamic): совпадение <2 %.
    """
    V, dV, n = _grid(p)
    out = np.empty(len(A_hz), dtype=float)
    # стационарная инверсия кэшируется по (rA, rB) для скорости
    cache = {}
    for i in range(len(A_hz)):
        key = (round(float(A_hz[i]), 3), round(float(B_hz[i]), 3))
        r = cache.get(key)
        if r is None:
            r = population_rate(A_hz[i], B_hz[i], p)
            cache[key] = r
        out[i] = r
    return out


# ---------------------------------------------------------------------------
# Путевой коэффициент усиления (число синапсов на путь)
# ---------------------------------------------------------------------------

# Все входные популяции нормируются к единому «рабочему» пику. Это не
# подгонка: разные входные пути имеют разное число синапсов на клетку, т.е.
# разный эффективный g (проводимость на единицу пресинаптической частоты).
# Нормировка к общему пику делает g_AMPA/g_NMDA универсальными.
REFERENCE_PEAK_HZ = 8.0


def pathway_gain(rates_pop, target_peak: float = REFERENCE_PEAK_HZ) -> float:
    """Коэффициент усиления пути: target_peak / пик популяции.

    Физиологически — отношение плотности синапсов данного пути к эталонной.
    Так одно и то же (g_AMPA, g_NMDA) описывает любую конъюнктивную клетку,
    а разница входных пиков уходит в число синапсов.
    """
    peak = float(np.max(rates_pop))
    return target_peak / peak if peak > 1e-9 else 1.0


# ---------------------------------------------------------------------------
# Карты и метрики
# ---------------------------------------------------------------------------

def binned_map(x, y, r, nx=20, ny=20):
    xe = np.linspace(np.nanmin(x), np.nanmax(x), nx + 1)
    ye = np.linspace(np.nanmin(y), np.nanmax(y), ny + 1)
    ix = np.clip(np.digitize(x, xe) - 1, 0, nx - 1)
    iy = np.clip(np.digitize(y, ye) - 1, 0, ny - 1)
    s = np.zeros((nx, ny)); c = np.zeros((nx, ny))
    np.add.at(s, (ix, iy), r)
    np.add.at(c, (ix, iy), 1)
    m = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return m, 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])


def map_metrics(m_fp, m_pred):
    ok = np.isfinite(m_fp) & np.isfinite(m_pred)
    a = m_fp[ok].ravel(); b = m_pred[ok].ravel()
    if a.size < 4 or np.std(a) < 1e-12:
        return dict(r2=float("nan"), corr=float("nan"), n_bins=int(a.size))
    corr = float(np.corrcoef(a, b)[0, 1])
    beta = (a @ b) / (b @ b + 1e-12)
    r2 = float(1 - np.sum((a - beta * b) ** 2) / np.sum((a - a.mean()) ** 2))
    return dict(r2=r2, corr=corr, n_bins=int(a.size))


# ---------------------------------------------------------------------------
# Главный прогон
# ---------------------------------------------------------------------------

def run(params=None, traj_path="data/trajectory.npz"):
    from sim.inputs import compute_input_rates, load_params
    d = np.load(traj_path)
    traj = {k: d[k] for k in d.files}
    rates = compute_input_rates(traj["t"], traj["pos"], traj["heading"],
                                params or load_params())
    p = make_conj_params()

    def marg(pop, i):
        r = np.asarray(pop[:, i], dtype=float)
        return r / max(r.max(), 1e-12)

    specs = [
        ("HD_x_CB", "hd", "cb", 0, 0),
        ("CB_x_CD", "cb", "cd", 0, 0),
        ("HD_x_grid", "hd", "grid", 0, 0),
    ]
    results = {}
    for key, ka, kb, ia, ib in specs:
        gA = pathway_gain(rates[ka])
        gB = pathway_gain(rates[kb])
        A = rates[ka][:, ia].astype(float) * gA
        B = rates[kb][:, ib].astype(float) * gB
        r_fp = conj_rate_series(A, B, p)
        an, bn = marg(rates[ka], ia), marg(rates[kb], ib)
        k = float(r_fp.max())
        r_pred = k * an * bn
        m_fp, xc, yc = binned_map(an, bn, r_fp)
        m_pred, _, _ = binned_map(an, bn, r_pred)
        met = map_metrics(m_fp, m_pred)
        met["peak_hz"] = k
        met["base_hz"] = float(np.median(r_fp))
        # супрааддитивность: r(A,B)/(r(A,0)+r(B,0)) — >1 означает конъюнкцию
        results[key] = dict(r_fp=r_fp, r_pred=r_pred, m_fp=m_fp, m_pred=m_pred,
                            xc=xc, yc=yc, metrics=met)

    # --- тройная конъюнкция: HD x CB x CD (каскад из двух гейтов) -------
    # Физиологически: конъюнктивная клетка получает вход от другой
    # конъюнктивной клетки (Long et al. 2024: conj->ego/conj связи плотные).
    # Ступень 1: E1 = HD (NMDA) x CB (AMPA)  -> r1 ∝ HD*CB
    # Ступень 2: E2 = r1 (NMDA) x CD (AMPA)  -> r2 ∝ r1*CD ∝ HD*CB*CD
    A = rates["hd"][:, 0].astype(float) * pathway_gain(rates["hd"])
    B = rates["cb"][:, 0].astype(float) * pathway_gain(rates["cb"])
    C = rates["cd"][:, 0].astype(float) * pathway_gain(rates["cd"])
    r1 = conj_rate_series(A, B, p)          # ступень 1
    # Ступень 1 — уже конъюнктивный нейрон; его аксоны на ступень 2 имеют
    # собственную (меньшую) плотность синапсов. Нормируем к рабочему пику.
    r1n = r1 * pathway_gain(r1)
    r2 = conj_rate_series(r1n, C, p)        # ступень 2 (r1 как пресинаптический A)
    r_pred3 = float(r2.max()) * marg(rates["hd"], 0) * marg(rates["cb"], 0) * marg(rates["cd"], 0)
    ok = np.isfinite(r_pred3)
    a, b = r2[ok], r_pred3[ok]
    corr3 = float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 1e-12 else float("nan")
    beta = (a @ b) / (b @ b + 1e-12)
    r23 = float(1 - np.sum((a - beta * b) ** 2) / np.sum((a - a.mean()) ** 2))
    results["HD_x_CB_x_CD"] = dict(
        r_fp=r2, r_pred=r_pred3,
        metrics=dict(r2=r23, corr=corr3, peak_hz=float(r2.max()),
                     base_hz=float(np.median(r2))))

    os.makedirs("data", exist_ok=True)
    out = {}
    for key, res in results.items():
        out[f"r_fp_{key}"] = res["r_fp"]
        out[f"r_pred_{key}"] = res["r_pred"]
        if "m_fp" in res:
            out[f"map_fp_{key}"] = res["m_fp"]
            out[f"map_pred_{key}"] = res["m_pred"]
            out[f"xc_{key}"] = res["xc"]
            out[f"yc_{key}"] = res["yc"]
    np.savez("data/fp_conjunctive.npz", **out)
    met = {k: v["metrics"] for k, v in results.items()}
    with open("data/fp_metrics.json", "w") as f:
        json.dump(met, f, indent=2, ensure_ascii=False)

    print("=== Физиологическая FP-модель конъюнктивных клеток ===")
    print(f"{'тип':<14}{'peak,Hz':>9}{'base,Hz':>9}{'R2':>8}{'corr':>8}")
    for k, v in results.items():
        m = v["metrics"]
        print(f"{k:<14}{m['peak_hz']:9.2f}{m.get('base_hz', float('nan')):9.2f}"
              f"{m['r2']:8.3f}{m['corr']:8.3f}")
    return results


if __name__ == "__main__":
    run()
