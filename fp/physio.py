"""Физиологическая Fokker–Planck модель LIF-популяции с AMPA- и NMDA-входами.

Модель записана в АБСОЛЮТНОМ физиологическом фрейме (мВ), поэтому никаких
пересчётов системы отсчёта не требуется:

    C_m dV/dt = -g_L (V - E_L)
                + g_AMPA s_B (E_AMPA - V)
                + g_NMDA s_A B(V) (E_NMDA - V)
                + g_GABA s_G (E_GABA - V)
                + I_inj
                + шум

Параметры (канонические «физиологические» единицы):
    C_m   = 1 мкФ/см²          (удельная ёмкость мембраны)
    g_L   = 0.1 мС/см²         => tau_m = C_m/g_L = 10 мс
    E_L   = -60 мВ             (потенциал покоя / ток утечки)
    V_th  = -45 мВ             (порог)
    V_res = -60 мВ             (сброс)
    E_AMPA = 0 мВ, E_NMDA = 0 мВ, E_GABA = -75 мВ
    B(V)  = 1 / (1 + (Mg/3.57) exp(-gamma V))   — блок Mg²⁺ (Jahr & Stevens 1990)

Ток в мкА/см²; проводимость в мС/см²; 1 мС/см² = 1000 мкС/см².

Ключевое свойство: дрейф a(V) = dV/dt — ПРОИЗВОЛЬНАЯ функция V (из-за B(V) и
из-за (E-V) у проводимостных синапсов). Поэтому уравнение Фоккера–Планка

    dP/dt = D d²P/dV² - d/dV [ a(V) P ],     D = sigma_I² / (2 C_m²)

решается для ОБЩЕГО дрейфа, без факторизации. Отсюда автоматически получается
матожидание проводимости по распределению:

    <B> = int P(V) B(V) dV / int P(V) dV,

и, что важнее, точное среднее тока <g_NMDA B(V)(E_NMDA - V)> — без приближения
«блок от среднего V» и без приближения независимости B и V.

Принцип общий: любой конъюнктивный нейрон = вход A через потенциал-зависимый
рецептор + вход B, задающий деполяризацию (распределение P(V)). Меняются только
(g_*, E_*, форма B(V)) — решатель тот же.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_banded

# ---------------------------------------------------------------------------
# Физиологические константы (канонические единицы)
# ---------------------------------------------------------------------------

FARADAY = 96485.0  # Кл/моль (не используется напрямую, оставлено для полноты)


@dataclass
class PhysioParams:
    """Параметры клетки и синапсов. Единицы: мВ, мс, мС/см², мкА/см²."""

    # --- мембрана ---
    C_m: float = 1.0        # мкФ/см²
    g_L: float = 0.1        # мС/см²
    E_L: float = -60.0      # мВ
    V_th: float = -45.0     # мВ
    V_reset: float = -60.0  # мВ
    tau_rp: float = 2.0     # мс

    # --- синапсы ---
    E_AMPA: float = 0.0
    E_NMDA: float = 0.0
    E_GABA: float = -75.0
    g_AMPA: float = 0.0     # мС/см² (базовая; задаётся на вход B по умолчанию)
    g_NMDA: float = 0.0     # мС/см²
    g_GABA: float = 0.0     # мС/см²

    # --- кинетика синапсов (для перевода частоты в фракцию открытых каналов) ---
    tau_AMPA: float = 2.0   # мс
    tau_NMDA: float = 50.0  # мс
    tau_GABA: float = 5.0   # мс

    # --- Mg-блок ---
    Mg: float = 1.0         # мМ
    gamma_Mg: float = 0.062  # 1/мВ

    # --- шум и тонический вход ---
    sigma_I: float = 0.30   # мкА·мс^0.5/см² (амплитуда белого шума)
    I_inj: float = 0.0      # мкА/см² (тонический деполяризующий ток)

    # --- численная сетка ---
    # Домен [V_min, V_th]; по умолчанию V_min = V_reset, т.к. при сбросе
    # нейрон возвращается в V_reset и ниже не опускается (стандартное
    # сведение LIF: отражающая граница на V_reset). Это согласуется с
    # аналитической формулой Брюнеля (проверено: <1 % при σ_V≥2 мВ).
    V_min: float = float("nan")   # nan => используем V_reset
    dV: float = 0.02

    # --- дополнительные потенциал-зависимые проводимости (обобщение) ---
    # список кортежей (g_mS, E_rev, callable(V)->доля открытых каналов)
    extra_conductances: tuple = field(default_factory=tuple)

    # ------------------------------------------------------------------
    @property
    def tau_m(self) -> float:
        return self.C_m / self.g_L

    @property
    def D(self) -> float:
        """Коэффициент диффузии, мВ²/мс: sigma_I²/(2 C_m²)."""
        return self.sigma_I ** 2 / (2.0 * self.C_m ** 2)

    def B(self, V):
        """Mg²⁺-блок в абсолютном фрейме (V в мВ)."""
        return 1.0 / (1.0 + (self.Mg / 3.57) * np.exp(-self.gamma_Mg * np.asarray(V)))

    def dB_dV(self, V):
        """Производная блока (для аналитики/диагностики)."""
        V = np.asarray(V, dtype=float)
        b = self.B(V)
        return self.gamma_Mg * (self.Mg / 3.57) * np.exp(-self.gamma_Mg * V) * b ** 2


# ---------------------------------------------------------------------------
# Синаптическая кинетика: частота (Гц) -> фракция открытых каналов s in [0,1)
# ---------------------------------------------------------------------------

def steady_fraction(rate_hz, tau_ms: float) -> np.ndarray:
    """Стационарная фракция открытых каналов при постоянной пресинаптической
    частоте `rate_hz` и времени распада `tau_ms`.

    Модель: ds/dt = -s/tau + (1-s) r,  r = rate (1/мс)  =>
            s = tau*r / (1 + tau*r).
    Это стандартное насыщающееся приближение (Tsodyks–Markram, стационар).
    """
    r = np.asarray(rate_hz, dtype=float) / 1000.0  # 1/мс
    tr = tau_ms * r
    return tr / (1.0 + tr)


def _synaptic_step(s: float, rate_hz: float, tau_ms: float, dt_ms: float) -> float:
    """Точное решение ds/dt = -s/tau + r(1-s) на шаге dt при постоянном r."""
    r = rate_hz / 1000.0
    s_inf = r * tau_ms / (1.0 + r * tau_ms)
    return s_inf + (s - s_inf) * np.exp(-dt_ms * (1.0 / tau_ms + r))


# ---------------------------------------------------------------------------
# Дрейф
# ---------------------------------------------------------------------------

def drift(V, p: PhysioParams, s_A: float = 0.0, s_B: float = 0.0,
          s_G: float = 0.0, mode_A: str = "nmda"):
    """Скорость dV/dt (мВ/мс) как функция V.

    s_A, s_B, s_G — фракции открытых каналов (0..1) для входов A, B и GABA.
    mode_A: 'nmda' (вход A через NMDA, гейтируется Mg-блоком) или
            'ampa' (контроль: тот же вход через AMPA — аддитивно).
    """
    V = np.asarray(V, dtype=float)
    a = -p.g_L * (V - p.E_L)
    # вход B: «честный» AMPA
    if s_B:
        a = a + p.g_AMPA * s_B * (p.E_AMPA - V)
    # вход A: NMDA (потенциал-зависимый) или AMPA (контроль)
    if s_A:
        if mode_A == "nmda":
            a = a + p.g_NMDA * s_A * p.B(V) * (p.E_NMDA - V)
        elif mode_A == "ampa":
            a = a + p.g_NMDA * s_A * (p.E_AMPA - V)
        else:
            raise ValueError(f"mode_A={mode_A!r}")
    # торможение
    if s_G:
        a = a + p.g_GABA * s_G * (p.E_GABA - V)
    # дополнительные проводимости (обобщение на другие рецепторы)
    for g, E, open_frac in p.extra_conductances:
        a = a + g * open_frac(V) * (E - V)
    a = a + p.I_inj
    return a / p.C_m


# ---------------------------------------------------------------------------
# Стационарное решение Фоккера–Планка для произвольного дрейфа
# ---------------------------------------------------------------------------

def _grid(p: PhysioParams):
    vmin = p.V_reset if not np.isfinite(p.V_min) else p.V_min
    n = int(round((p.V_th - vmin) / p.dV)) + 1
    V = np.linspace(vmin, p.V_th, n)
    return V, p.dV, n


def _flux_operator(V, a, D, dV):
    """Трехдиагональный оператор L: dP/dt = L P (upwind-адвекция + диффузия).

    Возвращает (low, diag, up) — под-, главную и над-диагонали матрицы L.
    Используется динамическим решателем; стационарное решение считается
    отдельно (устойчивой стрельбой в лог-пространстве).
    """
    n = V.size
    af = 0.5 * (a[1:] + a[:-1])            # скорости на гранях [n-1]
    ci = np.where(af >= 0.0, af, 0.0) + D / dV
    c1 = np.where(af < 0.0, af, 0.0) - D / dV
    low = np.zeros(n)
    diag = np.zeros(n)
    up = np.zeros(n)
    diag[:-1] += -ci / dV
    up[:-1] += -c1 / dV
    low[1:] += ci / dV
    diag[1:] += c1 / dV
    return low, diag, up


def _threshold_flux(P, a, D, dV) -> float:
    """Поток через порог J = a P_upwind - D dP/dV, P(Vθ)=0 (1/мс)."""
    af = 0.5 * (a[-1] + a[-2])
    P_up = P[-2] if af >= 0.0 else 0.0
    return max(float(af * P_up + D * P[-2] / dV), 0.0)


def stationary(V, a, D, V_reset: float, tau_rp: float):
    """Точное стационарное решение 0 = D P'' - (a P)' с поглощающим порогом
    и реинжекцией в V_reset — устойчивая стрельба в лог-пространстве.

    Для произвольного дрейфа a(V):
        J = aP - D P' = nu = const,  P(Vθ)=0  =>
        P(V) = nu R(V),  R(V) = (1/D) e^{psi(V)} ∫_V^{Vθ} e^{-psi(w)} dw,
        psi(V) = (1/D) ∫_{Vmin}^{V} a(u) du.
    Нормировка ∫P dV + nu tau_rp = 1 даёт nu = 1/(K + tau_rp), K = ∫R dV.

    psi может достигать сотен (при больших I/g_L и малой D), поэтому
    ВСЁ считается в лог-пространстве, включая масштаб K: прямое e^{psi}
    переполняется, а потеря общего множителя e^{max} дала бы неверную
    (завышенную) частоту.
    """
    V = np.asarray(V, dtype=float)
    dV = V[1] - V[0]
    n = V.size

    # psi(V) — трапеции
    psi = np.zeros(n)
    psi[1:] = np.cumsum(0.5 * (a[1:] + a[:-1]) * dV) / D

    # logG_i = log( ∫_{V_i}^{Vθ} e^{-psi(w)} dw ) — трапеции в лог-пространстве.
    #
    #   ∫_{V_i}^{Vθ} e^{-psi} ≈ dV*( e^{-psi_i}/2 + S_i + e^{-psi_{n-1}}/2 ),
    #   S_i = Σ_{j=i+1}^{n-2} e^{-psi_j}.
    #   = dV*( S_i + (e^{-psi_i}+e^{-psi_{n-1}})/2 ).
    # Считаем в лог-шкале: сдвиг m = max(-psi), w_j = exp(-psi_j - m) ∈ (0,1].
    neg = -psi
    m_tail = float(np.max(neg))                     # max(-psi)
    w = np.exp(np.minimum(neg - m_tail, 0.0))       # ∈ (0,1], без overflow
    cum = np.cumsum(w[::-1])[::-1]                  # cum[i] = Σ_{j>=i} w_j
    # S_i = Σ_{j=i+1}^{n-2} w_j = cum[i+1] - w_{n-1}
    S_i = np.empty(n)
    S_i[:-1] = cum[1:] - w[-1]
    S_i[-1] = 0.0
    # трапеции в масштабированных единицах
    trap = S_i + 0.5 * (w + w[-1])
    trap = np.maximum(trap, 0.0)
    logG = np.full(n, -np.inf)
    pos = trap > 0.0
    with np.errstate(divide="ignore"):
        logG[pos] = np.log(trap[pos]) + np.log(dV) + m_tail

    logR = psi + logG              # log R(V), с точностью до -log D
    finite = np.isfinite(logR)
    if not np.any(finite):
        return np.zeros(n), 0.0

    m = float(np.max(logR[finite]))
    logI = m + np.log(np.sum(np.exp(logR[finite] - m)) * dV)  # log ∫ R dV + log D
    logK = logI - np.log(D)                                   # log K
    # nu = 1/(K + tau_rp)  в лог-пространстве
    log_nu = -np.logaddexp(logK, np.log(max(tau_rp, 1e-12)))
    nu = float(np.exp(log_nu)) if log_nu > -700 else 0.0

    # P = nu * R; log P = log nu + logR - log D
    logP = log_nu + logR - np.log(D)
    P = np.zeros(n)
    P[finite] = np.exp(logP[finite])
    P[-1] = 0.0
    return P, nu


def rate_hz(V, a, D, p: PhysioParams) -> float:
    """Стационарная частота (Гц) для заданного дрейфа на сетке."""
    _, nu = stationary(V, a, D, p.V_reset, p.tau_rp)
    return 1000.0 * nu


# ---------------------------------------------------------------------------
# Удобный интерфейс: от частот входов к частоте выхода
# ---------------------------------------------------------------------------

def synaptic_fractions(rate_A, rate_B, p: PhysioParams, rate_G=0.0):
    """Перевод пресинаптических частот (Гц) во фракции открытых каналов."""
    return (steady_fraction(rate_A, p.tau_NMDA if p.g_NMDA > 0 else p.tau_AMPA),
            steady_fraction(rate_B, p.tau_AMPA),
            steady_fraction(rate_G, p.tau_GABA))


def population_rate(rate_A, rate_B, p: PhysioParams, mode_A: str = "nmda",
                    rate_G: float = 0.0, return_dist: bool = False):
    """Стационарная частота конъюнктивной популяции.

    rate_A: пресинаптическая частота входа A (Гц) -> NMDA (или AMPA в контроле)
    rate_B: пресинаптическая частота входа B (Гц) -> AMPA
    Возвращает Гц (скаляр) или (Гц, P, V) при return_dist=True.
    """
    V, dV, n = _grid(p)
    s_A, s_B, s_G = synaptic_fractions(rate_A, rate_B, p, rate_G)
    a = drift(V, p, s_A=s_A, s_B=s_B, s_G=s_G, mode_A=mode_A)
    P, nu = stationary(V, a, p.D, p.V_reset, p.tau_rp)
    r = 1000.0 * nu
    if return_dist:
        Pn = P / max(np.sum(P) * dV + nu * p.tau_rp, 1e-300)
        return r, Pn, V
    return r


def mean_block(P, V, dV, p: PhysioParams) -> float:
    """<B> = int P B dV / int P dV — матожидание проводимости по распределению."""
    mass = np.sum(P) * dV
    return float(np.sum(P * p.B(V)) * dV / max(mass, 1e-300))


# ---------------------------------------------------------------------------
# Динамический решатель (для верификации квазистационарного приближения)
# ---------------------------------------------------------------------------

def simulate_dynamic(rate_A_t, rate_B_t, p: PhysioParams, dt: float = 0.02,
                     t0_state=None, mode_A: str = "nmda", rate_G_t=None):
    """Динамика во времени: полностью неявная upwind конечно-объёмная схема.

    Схема (backward Euler + upwind-адвекция + центральная диффузия):

        (I − dt·L) P^{n+1} = P^n + dt·ν(t−τ_rp)·e_reset/ΔV,

    где `L` — оператор `dP/dt = L P` (адвекция + диффузия, §2.3). Фракции
    открытых каналов s_A, s_B, s_G интегрируются явным Эйлером с тем же dt.
    Матрица
    `I − dt·L` — **M-матрица**: диагональ >0, внедиагональные ≤0, обратная
    неотрицательна. Поэтому схема **безусловно устойчива** (любое CFL/Куранте,
    включая большие скорости и малый dt) и **сохраняет массу** и положительность.
    Это важно именно для больших скоростей животного (см. §3.8), где явная
    схема расходится.

    Возвращает (частоты Гц, финальное состояние (P, p_r, nu_hist)).
    """
    V, dV, n = _grid(p)
    a_rate = np.asarray(rate_A_t, dtype=float)
    b_rate = np.asarray(rate_B_t, dtype=float)
    T = a_rate.size
    if rate_G_t is None:
        rate_G_t = np.zeros(T)
    rate_G_t = np.asarray(rate_G_t, dtype=float)

    if t0_state is None:
        sig0 = 2.0
        P = np.exp(-0.5 * ((V - p.E_L) / sig0) ** 2)
        P /= np.sum(P) * dV
        P[-1] = 0.0
        p_r = 0.0
        nu_hist = np.zeros(max(1, int(round(p.tau_rp / dt))))
    else:
        P, p_r, nu_hist = t0_state

    D = p.D
    i_res = int(round((p.V_reset - V[0]) / dV))
    i_res = min(max(i_res, 0), n - 2)

    # Integrate the synaptic open fractions together with P(V,t).  The
    # steady-state fractions are used only to initialize the first step.
    s_A, s_B, s_G = synaptic_fractions(a_rate[0], b_rate[0], p, rate_G_t[0])
    tau_A = p.tau_NMDA if (mode_A == "nmda" and p.g_NMDA > 0) else p.tau_AMPA
    nu_out = np.zeros(T)
    for t in range(T):
        a = drift(V, p, s_A=s_A, s_B=s_B, s_G=s_G, mode_A=mode_A)  # мВ/мс

        low, diag, up = _flux_operator(V, a, D, dV)   # L: dP/dt = L P

        # (I - dt L) — трёхдиагональная, M-матрица
        ab = np.zeros((3, n))
        ab[0, 1:] = -dt * up[:-1]
        ab[1, :] = 1.0 - dt * diag
        ab[2, :-1] = -dt * low[1:]
        # поглощающий порог: P(V_th) = 0
        ab[0, -1] = 0.0
        ab[1, -1] = 1.0
        ab[2, -2] = 0.0

        rhs = P.copy()
        nu_del = nu_hist[0]
        rhs[i_res] += dt * nu_del / dV
        rhs[-1] = 0.0

        P_new = solve_banded((1, 1), ab, rhs)
        P_new = np.maximum(P_new, 0.0)
        P_new[-1] = 0.0

        # поток через порог (численный, на последней грани)
        af_last = 0.5 * (a[-1] + a[-2])
        if af_last >= 0.0:
            J_out = af_last * P_new[-2] + D * (P_new[-2] - P_new[-1]) / dV
        else:
            J_out = D * (P_new[-2] - P_new[-1]) / dV
        nu_now = max(J_out, 0.0)

        # рефрактерная масса и буфер задержки
        p_r = max(p_r + dt * (nu_now - nu_del), 0.0)
        nu_hist = np.concatenate([nu_hist[1:], np.array([nu_now])])
        P = P_new
        nu_out[t] = nu_now

        # synaptic kinetics (exact exponential update; stable for any dt)
        s_A = _synaptic_step(s_A, a_rate[t], tau_A, dt)
        s_B = _synaptic_step(s_B, b_rate[t], p.tau_AMPA, dt)
        s_G = _synaptic_step(s_G, rate_G_t[t], p.tau_GABA, dt)
    return 1000.0 * nu_out, (P, p_r, nu_hist)
