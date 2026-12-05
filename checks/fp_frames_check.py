"""Проверка согласования фреймов (V_rest -> 0) для FP-модели.

Brunel FP использует СДВИНУТЫЙ фрейм, где потенциал покоя (leak reversal) = 0:
    tau dV/dt = -(V - mu) + noise
Значит v_theta=20, v_reset=10 соответствуют АБСОЛЮТНЫМ -50 и -60 мВ при V_L=-70.

Следствия:
 1) E_rev в этом фрейме должен быть ОТНОСИТЕЛЬНЫМ: E_rev_rel = E_rev_abs - V_L.
     Для возбуждающего синапса (E_rev_abs=0): E_rev_rel = +70 мВ, НЕ 1 мВ.
 2) Mg-блок: B(V_abs)=1/(1+(Mg/3.57)exp(-0.062 V_abs)).
     В сдвинутом фрейме V_abs = V_rel - 70:
     B(V_rel) = 1/(1 + Mgb_eff exp(-0.062 V_rel)),
     Mgb_eff = (Mg/3.57)*exp(-0.062*V_L) = (Mg/3.57)*exp(4.34) ~ 21.5  (Mg=1).
"""

import numpy as np

V_L = -70.0  # абсолютный потенциал покоя (leak reversal)
V_TH_REL, V_RST_REL = 20.0, 10.0

print("=" * 72)
print("1) Фрейм: подтверждение")
print("=" * 72)
print(f"  V_L (abs) = {V_L} мВ  ->  V_rel = V_abs - V_L")
print(f"  v_theta_rel = {V_TH_REL}  <=> V_abs = {V_TH_REL + V_L} мВ")
print(f"  v_reset_rel = {V_RST_REL}  <=> V_abs = {V_RST_REL + V_L} мВ")
print("  (порог -50 мВ, сброс -60 мВ, покой -70 мВ — физиологично) -> фрейм СДВИНУТ")

print()
print("=" * 72)
print("2) E_rev: относительный vs абсолютный")
print("=" * 72)
for name, e_abs in [("возбуждающий", 0.0), ("тормозный", -75.0)]:
    print(f"  {name} E_rev_abs={e_abs:6.1f} мВ -> E_rev_rel={e_abs - V_L:7.1f} мВ")
print("  => в сдвинутом фрейме E_rev=1 мВ соответствует E_rev_abs=-69 мВ")
print("     (≈покой, движущая сила ~0 и даже отрицательна при V>1) — ошибка.")

print()
print("=" * 72)
print("3) Mg-блок: влияние сдвига на параметр Mgb")
print("=" * 72)
Mg = 1.0
Mgb_phys = (Mg / 3.57) * np.exp(-0.062 * V_L)
print(f"  абсолютный блок: B(V_abs)=1/(1+(Mg/3.57)exp(-0.062 V_abs)), Mg={Mg}")
print(f"  относительный фрейм: Mgb_eff = (Mg/3.57)*exp(-0.062*({V_L})) = {Mgb_phys:.2f}")
print(f"  (в коде использовалось Mgb=1.0 -> блок в {Mgb_phys:.1f} раз более открыт!)")

print()
print("  Сравнение B(V_rel) на рабочем диапазоне:")
print(f"  {'V_rel':>6} {'V_abs':>7} | {'Mgb=1,av=.3 (код)':>18} "
      f"{'phys Mgb=21.5,av=.062':>22} {'phys av=.3':>11}")
def B(v, Mgb, av):
    return 1.0 / (1.0 + Mgb * np.exp(-av * v))
for v_rel in [0, 5, 10, 15, 20]:
    b1 = B(v_rel, 1.0, 0.3)          # как в коде
    b2 = B(v_rel, Mgb_phys, 0.062)   # физиологический, отн. фрейм
    b3 = B(v_rel, Mgb_phys, 0.3)     # физиол. Mgb, крутой наклон
    print(f"  {v_rel:6.0f} {v_rel + V_L:7.0f} | {b1:18.4f} {b2:22.4f} {b3:11.4f}")

print()
print("  Глубина модуляции на [0,20] мВ:")
for lab, Mgb, av in [("код (Mgb=1,av=.3)", 1.0, 0.3),
                     ("phys (Mgb=21.5,av=.062)", Mgb_phys, 0.062),
                     ("phys Mgb, av=.3", Mgb_phys, 0.3)]:
    lo, hi = B(0, Mgb, av), B(20, Mgb, av)
    print(f"    {lab:26s}: {lo:.4f}..{hi:.4f}  (x{hi/lo:.2f})")
