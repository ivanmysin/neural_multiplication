"""Субпороговый режим Brunel FP: v_mean и f-I в начальном участке.

μ_0 в 10..16 мВ (ниже порога 20). Смотрим:
 - r(mu) — крутизна;
 - v_mean(mu) — диапазон для гейта;
 - NMDA block(v_mean) — глубина модуляции.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations.brunel_fp import BrunelFokkerPlanck

neuraltide.config.set_dtype(tf.float64)
DT = 0.5
HOLD = int(1200 / DT)
MU0 = [8, 9, 10, 11, 12, 13, 14, 15, 16]


def simulate(mu0, sigma=3.0):
    pop = BrunelFokkerPlanck(dt=DT, params={
        "tau_m": 20.0, "v_theta": 20.0, "v_reset": 10.0,
        "tau_rp": 2.0, "mu_0": float(mu0), "sigma_ext": sigma,
    }, grid_size=250, v_min=-60.0)
    state = pop.get_initial_state()
    zero = tf.zeros([1, 1], dtype=tf.float64)
    syn = {"I_syn": zero, "g_syn": zero}
    integ = EulerIntegrator()
    rs, vms = [], []
    for k in range(HOLD):
        state, _ = integ.step(pop, state, syn)
        if k > HOLD * 0.75:
            rs.append(float(pop.get_firing_rate(state).numpy()[0, 0]))
            vms.append(float(pop.observables(state)["v_mean"].numpy()[0, 0]))
    return float(np.mean(rs)), float(np.mean(vms))


print(f"{'mu_0':>5} | {'r (Hz)':>9} | {'v_mean':>8} | {'block(JS)':>10}")
rows = []
for mu0 in MU0:
    r, v = simulate(mu0)
    blk = 1.0 / (1.0 + np.exp(-0.062 * v))  # Jahr-Stevens, [Mg]=1
    rows.append((mu0, r, v, blk))
    print(f"{mu0:5d} | {r:9.3f} | {v:8.3f} | {blk:10.4f}")

vmin = min(r[2] for r in rows); vmax = max(r[2] for r in rows)
blkmin = min(r[3] for r in rows); blkmax = max(r[3] for r in rows)
print(f"\nДиапазон v_mean: {vmin:.2f}..{vmax:.2f} мВ (Δ={vmax-vmin:.2f})")
print(f"Диапазон block:  {blkmin:.4f}..{blkmax:.4f} (глубина модуляции {blkmax/blkmin:.2f}x)")

# крутой блок с подстроенным v_ref, чтобы центрировать в рабочем v_mean
mid = 0.5 * (vmin + vmax)
print(f"\nКрутой блок, центрированный на v_mean={mid:.2f}:")
for av, mgb in [(0.3, 1.0), (0.5, 1.0), (1.0, 1.0), (1.0, 10.0)]:
    # block(v) = 1/(1+mgb*exp(-av*(v - v_ref))), v_ref = mid + ln(mgb)/av
    vref = mid + np.log(mgb) / av
    bs = [1.0 / (1.0 + mgb * np.exp(-av * (v - vref))) for v in [r[2] for r in rows]]
    print(f"  av={av:.1f} mgb={mgb:.0f}: block {min(bs):.4f}..{max(bs):.4f} "
          f"(глубина {max(bs)/max(min(bs),1e-12):.2f}x)")
