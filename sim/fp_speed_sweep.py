"""Прогон модели для больших скоростей среднего движения животного.

Идея. Ключевой физический эффект высокой скорости — сжатие ВРЕМЕННОЙ оси
стимулов: при скорости v путь той же геометрии проходится быстрее, поэтому
входные частоты меняются на масштабе τ ~ (поле)/v. При v = 5..20 м/с и поле
~10 см τ ~ 20..2 мс, что сравнимо с τ_m = 10 мс. Квазистатика (память-less
population_rate) по построению скорость-инвариантна, поэтому для честной
проверки нужен ДИНАМИЧЕСКИЙ решатель (fp.physio.simulate_dynamic).

Траектория. Базовый путь (ratinabox, 0.097 м/с) пересэмплируется по длине
дуги с постоянной целевой скоростью v (сохраняется геометрия пути, меняется
только временной масштаб) и ресемплируется на мелкий dt, чтобы пространственный
шаг между отсчётами был ≲ 5 мм. Heading берётся в направлении движения
(как в ratinabox: head_direction = velocity/|velocity|).

Запуск:
    PYTHONPATH=. .venv/bin/python sim/fp_speed_sweep.py
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from fp.physio import simulate_dynamic, population_rate, _grid
from sim.inputs import compute_input_rates, load_params
from sim.fp_sim import make_conj_params, pathway_gain


# --------------------------------------------------------------------------- #
# Пересэмплирование пути по длине дуги на заданную скорость
# --------------------------------------------------------------------------- #
def _segment(traj, target_length_m):
    """Непрерывный сегмент исходного пути длиной ~target_length_m (с начала)."""
    pos = np.asarray(traj["pos"], dtype=float)
    seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= target_length_m:
        return traj
    i_end = int(np.searchsorted(s, target_length_m))
    out = {}
    for k in traj:
        out[k] = np.asarray(traj[k])[: i_end + 1]
    return out


def resample_trajectory(traj, target_speed, dt=0.001):
    """Возвращает путь с постоянной средней скоростью `target_speed` (м/с).

    Строит кумулятивную длину дуги s(t) исходного пути и семплирует равномерно
    по s с шагом `target_speed*dt` (сохраняется геометрия пути, меняется только
    временной масштаб). Heading — направление движения (центральная разность).
    """
    pos = np.asarray(traj["pos"], dtype=float)
    seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    keep = np.r_[True, seg > 1e-9]
    pos = pos[keep]
    if len(pos) < 3:
        raise ValueError("too few distinct positions in trajectory")

    seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = s[-1]
    n = int(np.floor(L / (target_speed * dt)))
    s_new = np.arange(n) * target_speed * dt
    x = np.interp(s_new, s, pos[:, 0])
    y = np.interp(s_new, s, pos[:, 1])
    pos_new = np.stack([x, y], axis=1)
    t_new = np.arange(n) * dt
    # heading = направление движения
    d = np.gradient(pos_new, axis=0)
    heading = np.arctan2(d[:, 1], d[:, 0])
    heading = (heading + np.pi) % (2 * np.pi) - np.pi
    speed = np.full(n, float(target_speed))
    return {"t": t_new, "pos": pos_new, "heading": heading, "speed": speed,
            "path_length_m": L}


# --------------------------------------------------------------------------- #
# Динамическая FP-симуляция конъюнктивной клетки
# --------------------------------------------------------------------------- #
def dyn_rate_series(A_hz, B_hz, p, dt_ms, stride=1):
    """Динамическая FP-серия; при stride>1 входы прореживаются (для длинных
    низкоскоростных записей), выход интерполируется на полную сетку."""
    if stride <= 1:
        rates, _ = simulate_dynamic(A_hz, B_hz, p, dt=dt_ms)
        return rates
    idx = np.arange(0, len(A_hz), stride)
    rates_c, _ = simulate_dynamic(A_hz[idx], B_hz[idx], p, dt=dt_ms * stride)
    return np.interp(np.arange(len(A_hz)), idx, rates_c)


def map_metrics(r_fp, r_pred):
    ok = np.isfinite(r_fp) & np.isfinite(r_pred)
    a = r_fp[ok]; b = r_pred[ok]
    if a.size < 10 or np.std(a) < 1e-12:
        return dict(r2=float("nan"), corr=float("nan"))
    corr = float(np.corrcoef(a, b)[0, 1])
    beta = (a @ b) / (b @ b + 1e-12)
    r2 = float(1 - np.sum((a - beta * b) ** 2) / np.sum((a - a.mean()) ** 2))
    return dict(r2=r2, corr=corr)


def norm(x):
    return x / max(float(np.max(x)), 1e-12)


def binned_map(x, y, r, nx=20, ny=20):
    """Средняя частота в 2-D бинах по (x,y) — как в основном анализе."""
    x = np.asarray(x); y = np.asarray(y); r = np.asarray(r)
    xe = np.linspace(np.min(x), np.max(x), nx + 1)
    ye = np.linspace(np.min(y), np.max(y), ny + 1)
    ix = np.clip(np.digitize(x, xe) - 1, 0, nx - 1)
    iy = np.clip(np.digitize(y, ye) - 1, 0, ny - 1)
    s = np.zeros((nx, ny)); c = np.zeros((nx, ny))
    np.add.at(s, (ix, iy), r); np.add.at(c, (ix, iy), 1)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def run_speed(traj, speed, params, p, dt_traj, qs_stride=20):
    """Один прогон для заданной скорости.

    Ключевая метрика — 2-D карта частоты, бинированная по МГНОВЕННЫМ входам
    (A, B). Путь при пересэмплировании проходит ту же геометрию (те же 58 м),
    поэтому набор точек (A, B) одинаков при всех скоростях, и разница между
    ними отражает ТОЛЬКО динамику мембраны (лаг τ_m), а не пространственное
    усреднение. Сравниваем динамическую FP-карту и квазистатическую с
    произведением маргиналов — та же метрика, что в §3.6.
    """
    tr = resample_trajectory(traj, speed, dt=dt_traj)
    rates = compute_input_rates(tr["t"], tr["pos"], tr["heading"], params)

    dt_ms = dt_traj * 1000.0  # мс
    # длинные низкоскоростные записи считаем с прореживанием динамики
    dyn_stride = 5 if len(tr["t"]) > 200000 else 1
    specs = [("HD_x_CB", "hd", "cb"), ("CB_x_CD", "cb", "cd"),
             ("HD_x_grid", "hd", "grid")]
    out = {"speed": speed, "n_samples": len(tr["t"]), "dt_traj_ms": dt_ms,
           "path_length_m": tr["path_length_m"], "types": {}}
    for key, ka, kb in specs:
        gA = pathway_gain(rates[ka]); gB = pathway_gain(rates[kb])
        A = rates[ka][:, 0].astype(float) * gA
        B = rates[kb][:, 0].astype(float) * gB
        An, Bn = norm(rates[ka][:, 0]), norm(rates[kb][:, 0])

        r_fp = dyn_rate_series(A, B, p, dt_ms, stride=dyn_stride)
        # квазистатика на прореженной сетке + интерполяция
        idx = np.arange(0, len(A), qs_stride)
        r_qs_c = np.array([population_rate(A[i], B[i], p) for i in idx])
        r_qs = np.interp(np.arange(len(A)), idx, r_qs_c)

        # --- ОБЩАЯ сетка по длине дуги (устраняет разницу в числе отсчётов
        # между скоростями): интерполируем все ряды на 4000 равномерных
        # нормированных позиций пути. Тогда набор (A,B) одинаков, и разница
        # отражает только динамику мембраны. ---
        u_common = np.linspace(0.0, 1.0, 4000)
        u_src = np.linspace(0.0, 1.0, len(A))
        Ac = np.interp(u_common, u_src, A)
        Bc = np.interp(u_common, u_src, B)
        An_c = np.interp(u_common, u_src, An)
        Bn_c = np.interp(u_common, u_src, Bn)
        fp_c = np.interp(u_common, u_src, r_fp)
        qs_c = np.interp(u_common, u_src, r_qs)
        k = float(np.max(fp_c))
        pr_c = k * An_c * Bn_c

        m_fp = binned_map(An_c, Bn_c, fp_c)
        m_qs = binned_map(An_c, Bn_c, qs_c)
        m_pr = binned_map(An_c, Bn_c, pr_c)

        out["types"][key] = dict(
            metrics=map_metrics(m_fp, m_pr),      # динамика vs произведение
            qs_metrics=map_metrics(m_qs, m_pr),   # квазистатика vs произведение
            dyn_vs_qs=map_metrics(m_fp, m_qs),    # чистый эффект динамики
            mean_dyn_hz=float(np.mean(fp_c)),
            mean_qs_hz=float(np.mean(qs_c)),
            gain_dyn_over_qs=float(np.mean(fp_c) / (np.mean(qs_c) + 1e-9)),
        )
    return out, tr, rates


def main():
    params = load_params()
    base = {k: np.load("data/trajectory.npz")[k] for k in np.load("data/trajectory.npz").files}
    # берём непрерывный сегмент пути длиной ~120 м (весь путь 58 м), при
    # низкой скорости — 1 мс, при высокой dt меньше, чтобы шаг по дуге был
    # ≤ ~5 мм (без рассинхронизации времени).
    base = _segment(base, target_length_m=120.0)
    p = make_conj_params(sigma_I=0.30)

    # dt траектории: пространственный шаг ≲ 5 мм И dt_ms ≤ 1 мс (выше
    # динамический решатель теряет точность: при dt=10 мс частота падает ~25 %).
    # физиологические скорости грызуна (0.05-0.5 м/с)
    speeds = [(0.10, 0.001), (0.25, 0.0005), (0.50, 0.0005)]

    summary = {"model": {"sigma_I": p.sigma_I, "g_AMPA": p.g_AMPA,
                         "g_NMDA": p.g_NMDA, "I_inj": p.I_inj, "dV": p.dV},
               "runs": []}
    series_dump = {}
    for v, dt_traj in speeds:
        t0 = time.time()
        res, tr, rates = run_speed(base, v, params, p, dt_traj)
        res["wall_s"] = time.time() - t0
        summary["runs"].append(res)
        series_dump[f"t_{v}"] = tr["t"]
        series_dump[f"speed_{v}"] = tr["speed"]
        print(f"\n=== v = {v:.3f} м/с  (dt={dt_traj*1000:.2f} мс, "
              f"N={res['n_samples']}, путь={res['path_length_m']:.1f} м, "
              f"{res['wall_s']:.1f} с) ===")
        print(f"{'тип':<10}{'R2_dyn':>8}{'corr':>7}{'R2_qs':>8}"
              f"{'dyn/qz':>8}{'mean_dyn':>9}{'mean_qs':>9}")
        for key, td in res["types"].items():
            m = td["metrics"]
            print(f"{key:<10}{m['r2']:8.3f}{m['corr']:7.3f}"
                  f"{td['qs_metrics']['r2']:8.3f}{td['gain_dyn_over_qs']:8.3f}"
                  f"{td['mean_dyn_hz']:9.2f}{td['mean_qs_hz']:9.2f}")

    os.makedirs("data", exist_ok=True)
    with open("data/fp_speed_sweep.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    np.savez("data/fp_speed_sweep.npz", **series_dump)
    print("\nСохранено: data/fp_speed_sweep.json, data/fp_speed_sweep.npz")


if __name__ == "__main__":
    main()
