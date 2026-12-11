"""Валидация физиологической FP-модели против аналитики LIF (Brunel 2000).

Единицы: I в мкА/см², g в мС/см². Чтобы поднять V от E_L=-60 к порогу -45 мВ
при g_L=0.1 мС/см², нужен ток ~1.5 мкА/см². Шум sigma_I=0.4 мкА·мс^0.5/см²;
стационарное СКО мембраны sigma_V=sqrt(Dτ_m)≈0.89 мВ, а параметр шума в
формуле Брюнеля sqrt(2Dτ_m)≈1.26 мВ.
"""

import numpy as np
from scipy.special import erfcx

from fp.physio import (PhysioParams, population_rate, drift, _grid, stationary,
                       mean_block)


def lif_rate_analytic(E_L, V_th, V_reset, tau_m, tau_rp, mu_V, sigma_V):
    """Частота LIF при среднем дрейфе mu_V и шуме sigma_V (мВ)."""
    y_th = (V_th - mu_V) / sigma_V
    y_r = (V_reset - mu_V) / sigma_V
    u = np.linspace(y_r, y_th, 6000)
    integ = np.trapezoid(erfcx(-u), u)
    return 1e3 / (tau_rp + tau_m * np.sqrt(np.pi) * integ)


def test_pure_lif():
    print("=== 1. Чистый LIF: f-I против аналитики ===")
    print(f"{'I_inj':>8} {'V_eff':>8} {'FP,Hz':>9} {'analytic':>10} {'ratio':>7}")
    rmax = 0.0
    for I_inj in [0.6, 0.8, 1.0, 1.2, 1.3, 1.4, 1.6, 2.0]:
        p = PhysioParams(I_inj=I_inj, sigma_I=0.4, dV=0.005)
        V, dV, n = _grid(p)
        a = drift(V, p)
        r_fp = 1e3 * stationary(V, a, p.D, p.V_reset, p.tau_rp)[1]
        mu_V = p.E_L + I_inj / p.g_L
        # стационарная ширина OU-процесса: sigma_V^2 = 2 D tau_m
        sigma_V = np.sqrt(2.0 * p.D * p.tau_m)
        r_an = lif_rate_analytic(p.E_L, p.V_th, p.V_reset, p.tau_m,
                                 p.tau_rp, mu_V, sigma_V)
        rmax = max(rmax, r_fp)
        ratio = r_fp / r_an if r_an > 1e-6 else float("nan")
        print(f"{I_inj:8.3f} {mu_V:8.2f} {r_fp:9.3f} {r_an:10.3f} {ratio:7.3f}")
    print(f"   max FP rate = {rmax:.2f} Hz")


def test_block_distribution():
    print("\n=== 2. <B> по распределению vs B(<V>) (sigma_I=0.4, sigV=4мВ) ===")
    print(f"{'I_inj':>7} {'<V>':>7} {'std(V)':>7} {'<B>':>8} {'B(<V>)':>8} {'ratio':>7}")
    for I_inj in [0.8, 1.0, 1.2, 1.4, 1.6]:
        p = PhysioParams(I_inj=I_inj, sigma_I=0.4, dV=0.02)
        V, dV, n = _grid(p)
        a = drift(V, p)
        P, nu = stationary(V, a, p.D, p.V_reset, p.tau_rp)
        m = np.sum(P) * dV
        Pn = P / m
        vmean = np.sum(V * Pn) * dV
        vstd = np.sqrt(np.sum((V - vmean) ** 2 * Pn) * dV)
        Bm = mean_block(P, V, dV, p)
        Bv = float(p.B(vmean))
        print(f"{I_inj:7.2f} {vmean:7.2f} {vstd:7.2f} {Bm:8.4f} {Bv:8.4f} "
              f"{Bm/Bv:7.4f}")


def test_synaptic_signs():
    print("\n=== 3. Синаптические входы: знак и монотонность ===")
    base = PhysioParams(g_AMPA=0.25, g_NMDA=0.35, I_inj=0.6, sigma_I=0.4, dV=0.05)
    print("A (NMDA) при B=0:")
    for rA in [0, 5, 20, 50, 100]:
        print(f"   rA={rA:3d} Hz -> {population_rate(rA, 0, base):.2f} Hz")
    print("B (AMPA) при A=0:")
    for rB in [0, 5, 20, 50, 100]:
        print(f"   rB={rB:3d} Hz -> {population_rate(0, rB, base):.2f} Hz")
    print("Конъюнкция (A x B):")
    hdr = "        " + " ".join(f"{rB:7d}" for rB in [0, 5, 20, 50, 100])
    print(hdr)
    for rA in [0, 5, 20, 50, 100]:
        row = [population_rate(rA, rB, base) for rB in [0, 5, 20, 50, 100]]
        print(f"   A={rA:3d}: " + " ".join(f"{v:7.2f}" for v in row))


if __name__ == "__main__":
    test_pure_lif()
    test_block_distribution()
    test_synaptic_signs()
