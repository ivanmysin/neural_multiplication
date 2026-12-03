"""Требование к f-I для умножения на Wilson-Cowan.

Изолируем f-I: подаём готовый вход r_in(t) через статический синапс в WC.
  - product  : r_in = c*A*B   (вход ужеперемножает)  -> I_syn ∝ A*B
  - additive : r_in = c*(A+B)/2                      -> I_syn ∝ A+B (контроль)
Цель r = A*B. Меряем corr, R2(смещение), R2(без смещения), базу.
Сканируем f-I параметры (a, theta, I_ext). Показываем:
  1) даже идеальный вход-произведение не даёт r∝AB, если f-I сигмоида (пол/сжатие);
  2) аддитивный вход не даёт произведение НИ при какой f-I;
  3) ReLU(линейная) f-I на том же входе-произведении даёт R2≈1.
"""

import numpy as np
import tensorflow as tf

import neuraltide.config
from neuraltide.core.network import NetworkGraph, NetworkRNN
from neuraltide.integrators import EulerIntegrator
from neuraltide.populations import WilsonCowan
from neuraltide.synapses import StaticSynapse

neuraltide.config.set_dtype(tf.float64)
DT = 0.1
HOLD = int(120 / DT)
MAX_RATE = 100.0

A_LV = np.linspace(0, 1, 5)
B_LV = np.linspace(0, 1, 5)
CASES = [(a, b) for a in A_LV for b in B_LV]
PROD = np.array([a * b for a, b in CASES])
SUM = np.array([(a + b) / 2 for a, b in CASES])


def ones(n=1):
    return np.ones((n, 1)).tolist()


def build(theta, a, w, Iext, gsyn=2.0):
    pop = WilsonCowan(dt=DT, params={
        "tau": 10.0, "a": a, "theta": theta, "w": w,
        "I_ext": Iext, "max_rate": MAX_RATE,
    })
    g = NetworkGraph(dt=DT)
    g.declare_input("in", 1)
    g.add_population("E", pop)
    g.add_synapse("in->E", StaticSynapse(
        n_pre=1, n_post=1, dt=DT,
        params={"gsyn_max": gsyn, "pconn": ones(), "e_r": 1.0}),
        src="in", tgt="E")
    g.validate()
    return g, NetworkRNN(g, integrator=EulerIntegrator())


def run(g, net, drive):  # drive: [n_cases] в [0,1]
    n = len(drive)
    T = HOLD * n
    r_in = np.repeat(1000.0 * drive, HOLD)  # Hz -> I_syn = gsyn*e_r*drive
    inp = g.pack_inputs({"in": tf.constant(r_in[None, :, None], dtype=tf.float64)})
    ts = tf.constant((np.arange(T) * DT)[None, :, None], dtype=tf.float64)

    @tf.function(reduce_retracing=True)
    def go():
        return net(ts, inputs=inp, training=False).firing_rates["E"]

    r = go().numpy()[0, :, 0]
    return np.array([r[i * HOLD:(i + 1) * HOLD][-int(HOLD * 0.4):].mean()
                     for i in range(n)])


def metrics(y, target):
    corr = float(np.corrcoef(target, y)[0, 1]) if np.std(y) > 1e-12 else 0.0
    # R2 proportional (no offset): r = beta*T
    beta = float((target @ y) / (target @ target + 1e-12))
    r2p = 1 - np.sum((y - beta * target) ** 2) / (np.sum((y - y.mean()) ** 2) + 1e-12)
    return corr, r2p


def floor_of(y):
    zero = [i for i, (a, b) in enumerate(CASES) if a == 0 or b == 0]
    return float(np.mean(y[zero]))


print("=" * 78)
print("ЧАСТЬ 1: f-I кривые WC (I_syn-скан -> r_E). Какая линейна?")
print("=" * 78)
levels = np.linspace(0, 1, 6)
for theta, a, Iext in [(0.5, 4.0, 0.0), (0.5, 2.0, 0.0), (0.5, 1.0, -1.5),
                       (0.5, 0.6, -2.5), (0.5, 0.4, -3.5)]:
    g, net = build(theta, a, 0.0, Iext)
    y = run(g, net, levels)
    print(f"  a={a:4.2f} theta={theta} Iext={Iext:5.1f}: "
          + " ".join(f"{v:6.1f}" for v in y) + "  Hz")

print()
print("=" * 78)
print("ЧАСТЬ 2: вход = ПРОИЗВЕДЕНИЕ (I ∝ A*B). Восстанавливается ли r∝A*B?")
print("=" * 78)
print(f"{'a':>5} {'theta':>6} {'Iext':>6} | {'corr':>6} {'R2prop':>7} {'floor':>7} {'max':>7}")
for theta, a, Iext in [(0.5, 4.0, 0.0), (0.5, 2.0, 0.0), (0.5, 1.0, -1.5),
                       (0.5, 0.6, -2.5), (0.5, 0.4, -3.5)]:
    g, net = build(theta, a, 0.0, Iext)
    y = run(g, net, 2.0 * PROD)   # I_syn = gsyn*e_r*(r_in/1000) = 2*PROD
    c, r2p = metrics(y, PROD)
    print(f"{a:5.2f} {theta:6.2f} {Iext:6.1f} | {c:6.3f} {r2p:7.3f} "
          f"{floor_of(y):7.2f} {y.max():7.2f}")

print()
print("=" * 78)
print("ЧАСТЬ 3: идеальная линейная (ReLU) f-I на том же входе-произведении")
print("=" * 78)
# r = MAX_RATE * (I / I_max)_+ , I=2*PROD, I_max=2 -> r = MAX_RATE*PROD
y_relu = MAX_RATE * np.clip(2.0 * PROD / 2.0, 0, None)
c, r2p = metrics(y_relu, PROD)
print(f"  ReLU f-I: corr={c:.4f} R2prop={r2p:.4f} floor={floor_of(y_relu):.3f}")

print()
print("=" * 78)
print("ЧАСТЬ 4: КОНТРОЛЬ — вход = СУММА (A+B)/2. Даёт ли произведение хоть какая f-I?")
print("=" * 78)
print(f"{'a':>5} {'theta':>6} {'Iext':>6} | {'corr':>6} {'R2prop':>7}")
for theta, a, Iext in [(0.5, 4.0, 0.0), (0.5, 2.0, 0.0), (0.5, 1.0, -1.5)]:
    g, net = build(theta, a, 0.0, Iext)
    y = run(g, net, 2.0 * SUM)
    c, r2p = metrics(y, PROD)
    print(f"{a:5.2f} {theta:6.2f} {Iext:6.1f} | {c:6.3f} {r2p:7.3f}")
