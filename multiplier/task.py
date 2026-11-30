"""Генератор задачи умножения: стимул (пары значений двух переменных) и
целевая огибающая-произведение. Обобщается на любые tuning-кривые f_A, f_B.

Конвенции:
  f_A, f_B : callable, нормированные tuning-кривые (пик ~1).
  Входные частоты a(t)=peak_A*f_A(x)*gamma(t), b(t)=peak_B*f_B(y)*gamma(t).
  Целевая огибающая target(t)=peak_out*f_A(x)*f_B(y) (кусочно-постоянная).
"""

from dataclasses import dataclass

import numpy as np
import tensorflow as tf


def von_mises_tuning(pref, kappa):
    """Нормированная (пик=1) фон-Мизесовская кривая по углу (градусы)."""
    k = float(kappa)

    def f(theta_deg):
        th = np.deg2rad(np.asarray(theta_deg, dtype=np.float64) - pref)
        return np.exp(k * (np.cos(th) - 1.0))

    return f


def linear_distance_tuning(d_max):
    """Линейная кривая расстояния 0..1 (нормирована на d_max)."""

    def f(d):
        return np.clip(np.asarray(d, dtype=np.float64) / d_max, 0.0, 1.0)

    return f


def gaussian_distance_tuning(d_pref, sigma, d_max):
    """Гауссова кривая расстояния (пик=1 в d_pref), нормирована на d_max."""

    def f(d):
        d = np.asarray(d, dtype=np.float64)
        return np.exp(-0.5 * ((d - d_pref) / sigma) ** 2)

    return f


def gamma_envelope(t_ms, freq_hz, kappa):
    """Гамма-огибающая (пик=1), фон Мизес по фазе цикла."""
    from scipy.special import i0

    phase = 2 * np.pi * freq_hz * np.asarray(t_ms, dtype=np.float64) / 1000.0
    return np.exp(kappa * np.cos(phase)) / float(i0(kappa))


@dataclass
class Task:
    t_seq: tf.Tensor          # [1, T, 1], мс
    rates_A: np.ndarray       # [1, T, n_A], Гц
    rates_B: np.ndarray       # [1, T, n_B], Гц
    target: np.ndarray        # [1, T, n_E], целевая огибающая
    mask: np.ndarray          # [1, T, 1], 1 в стационарных участках
    pairs: np.ndarray         # [n_pairs, 2] значения (x, y)
    hold_steps: int


def make_task(
    pairs,
    f_A,
    f_B,
    dt=0.05,
    hold_ms=150.0,
    gamma_freq=30.0,
    gamma_kappa=3.0,
    peak_A=60.0,
    peak_B=60.0,
    peak_out=20.0,
    steady_frac=0.6,
    n_A=1,
    n_B=1,
    n_E=1,
    steady=False,
):
    """Собирает таймлайн из сегментов (по одному на пару), с гамма-входом.

    steady=True -> постоянные входы (без гамма-модуляции) для изоляции
    стационарного механизма умножения.

    target/mask broadcast-формы [1,T,1] (n_E=1 по умолчанию).
    """
    pairs = np.asarray(pairs, dtype=np.float64)
    hold_steps = int(round(hold_ms / dt))
    T = hold_steps * len(pairs)
    t = np.arange(T, dtype=np.float64) * dt

    if steady:
        gamma = np.ones(T, dtype=np.float64)
    else:
        gamma = gamma_envelope(t, gamma_freq, gamma_kappa)  # [T], пик=1

    a_amp = np.empty(T)
    b_amp = np.empty(T)
    target = np.empty(T)
    mask = np.zeros(T)
    n_steady = int(round(hold_steps * steady_frac))
    for i, (x, y) in enumerate(pairs):
        s = slice(i * hold_steps, (i + 1) * hold_steps)
        fa = float(np.asarray(f_A(x)).reshape(-1)[0])
        fb = float(np.asarray(f_B(y)).reshape(-1)[0])
        a_amp[s] = peak_A * fa
        b_amp[s] = peak_B * fb
        target[s] = peak_out * fa * fb
        # стационарный участок — хвост сегмента (пропуск переходного процесса)
        mask[i * hold_steps + (hold_steps - n_steady) : (i + 1) * hold_steps] = 1.0

    rates_A = (a_amp * gamma)[None, :, None] * np.ones((1, 1, n_A))
    rates_B = (b_amp * gamma)[None, :, None] * np.ones((1, 1, n_B))
    target = target[None, :, None] * np.ones((1, 1, n_E))
    mask = mask[None, :, None]

    t_seq = tf.constant(t[None, :, None], dtype=tf.float64)
    return Task(
        t_seq=t_seq,
        rates_A=rates_A.astype(np.float64),
        rates_B=rates_B.astype(np.float64),
        target=target.astype(np.float64),
        mask=mask.astype(np.float64),
        pairs=pairs,
        hold_steps=hold_steps,
    )


def default_hd_distance_pairs(n_theta=6, n_d=4, d_max=1.0):
    th = np.linspace(0, 360, n_theta, endpoint=False)
    d = np.linspace(0.05, 1.0, n_d) * d_max
    return np.array([[t, dd] for t in th for dd in d], dtype=np.float64)
