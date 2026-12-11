"""Build the model-vs-experiment comparison figure for the manuscript.

The figure compares the analytic tuning-curve models and the Fokker-Planck
conjunctive responses with published MEC measurements: HD/CB half-width and
MVL, CD slope, grid spacing/field area/gridness, and multiplicative scaling of
HD tuning by centre bearing.

Run from the repository root:

    PYTHONPATH=. .venv/bin/python paper/make_comparison_fig.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter

from sim.inputs import _grid_rate_at, compute_input_rates, load_params
from sim.fp_sim import make_conj_params, pathway_gain
from fp.physio import population_rate

FIG = Path("paper/figs")
PREV = FIG / "preview"
FIG.mkdir(parents=True, exist_ok=True)
PREV.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42,
    "font.family": "DejaVu Sans",
})
BLUE, RED, TEAL, GREY = "#1f5fa9", "#c43d1f", "#2a9d8f", "#777777"
GOLD = "#d9a21b"


# --------------------------------------------------------------------------- #
# Tuning-curve metrics
# --------------------------------------------------------------------------- #
def von_mises(angle, b, p, kappa, pref=0.0):
    return b + p * np.exp(kappa * (np.cos(angle - pref) - 1.0))


def vm_metrics(b, p, kappa):
    """Mean vector length and half-width at half maximum (degrees)."""
    th = np.linspace(-np.pi, np.pi, 400001, endpoint=False)
    r = von_mises(th, b, p, kappa)
    mvl = float(abs(np.mean(r * np.exp(1j * th))) / np.mean(r))
    half = b + p / 2.0
    pos = th >= 0
    below = np.where(r[pos] < half)[0]
    hwhm = float(np.degrees(th[pos][below[0]])) if below.size else 180.0
    return mvl, hwhm


# --------------------------------------------------------------------------- #
# Grid metrics
# --------------------------------------------------------------------------- #
def grid_map(L=2.0, n=161, spacing=0.35, kappa=0.98, orient=0.0,
             phase=(0.123, 0.234)):
    ax = np.linspace(0.0, L, n)
    X, Y = np.meshgrid(ax, ax, indexing="xy")
    R = _grid_rate_at(X, Y, spacing, kappa, np.deg2rad(orient), phase=phase)
    return X, Y, R


def autocorr2d(Z):
    n = Z.shape[0]
    Z = Z - Z.mean()
    pad = np.zeros((2 * n, 2 * n))
    pad[:n, :n] = Z
    F = np.fft.fft2(pad)
    ac = np.fft.ifft2(F * np.conj(F)).real
    ac = np.fft.fftshift(ac)
    return ac / ac.max()


def gridness_and_spacing(R, L, spacing):
    """Orientation-invariant gridness and first-ring radius (metres)."""
    n = R.shape[0]
    R = gaussian_filter(R, 1.5)
    ac = autocorr2d(R)
    c = ac.shape[0] // 2
    bin_m = L / (n - 1)
    yy, xx = np.indices(ac.shape)
    dx = (xx - c) * bin_m
    dy = (yy - c) * bin_m
    rr = np.hypot(dx, dy)
    ang = np.degrees(np.arctan2(dy, dx)) % 360.0

    def ring(r, a, half=6.0):
        m = (np.abs(rr - r) < 0.012) & (np.abs(((ang - a + 180) % 360) - 180) < half)
        return ac[m].mean() if m.any() else np.nan

    expected = 2.0 * spacing / np.sqrt(3.0)
    radii = np.arange(0.75 * expected, 1.30 * expected, 0.005)
    prof = np.array([np.nanmean([ring(r, a, 180) for a in range(0, 360, 30)])
                     for r in radii])
    r0 = radii[int(np.argmax(prof))]
    angs = np.arange(0.0, 360.0, 0.5)
    vals = np.array([ring(r0, a, 2.5) for a in angs])
    k = np.ones(9) / 9.0
    vals = np.convolve(np.r_[vals[-4:], vals, vals[:4]], k, "same")[4:-4]
    phi = angs[int(np.argmax(vals))]
    peaks = [ring(r0, (phi + d) % 360, 8) for d in (0, 60, 120, 180, 240, 300)]
    saddles = [ring(r0, (phi + d + 30) % 360, 8) for d in (0, 60, 120, 180, 240, 300)]
    return float(min(peaks) - max(saddles)), float(r0)


def field_area_cm2(R, L):
    """Area of the connected field containing the global maximum."""
    from scipy.ndimage import label
    n = R.shape[0]
    mask = R >= 0.5 * R.max()
    lab, _ = label(mask)
    i, j = np.unravel_index(np.argmax(R), R.shape)
    area = np.sum(lab == lab[i, j]) * (L / (n - 1)) ** 2
    return float(area * 1e4)


# --------------------------------------------------------------------------- #
# Conjunctive scaling
# --------------------------------------------------------------------------- #
def conditional_hd_curves(r, hd_angle, cb_input, n_q=5, n_bins=18):
    qs = np.quantile(cb_input, np.linspace(0, 1, n_q + 1))
    bins = np.linspace(-np.pi, np.pi, n_bins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    curves, amps, means = [], [], []
    for q in range(n_q):
        m = (cb_input >= qs[q]) & (cb_input < qs[q + 1])
        idx = np.clip(np.digitize(hd_angle[m], bins) - 1, 0, n_bins - 1)
        cnt = np.bincount(idx, minlength=n_bins)
        rr = np.bincount(idx, weights=r[m], minlength=n_bins) / np.maximum(cnt, 1)
        curves.append(rr)
        amps.append(float(rr.max() - rr.min()))
        means.append(float(cb_input[m].mean()))
    return centers, np.array(curves), np.array(amps), np.array(means)


def model_scaling_distribution(rates, params, p, n_hd=12, n_cb=12, stride=10):
    """Amplitude ratio top/bottom CB quintile across model cell pairs."""
    from scipy.interpolate import RegularGridInterpolator
    Ag = np.linspace(0, 10, 41)
    Bg = np.linspace(0, 10, 41)
    M = np.array([[population_rate(a, b, p) for b in Bg] for a in Ag])
    interp = RegularGridInterpolator((Ag, Bg), M, bounds_error=False, fill_value=None)

    d = np.load("data/trajectory.npz")
    pos, h = d["pos"], d["heading"]
    t = d["t"]
    sl = slice(0, None, stride)
    hd = h[sl]
    cb_ang = (np.arctan2(0.5 - pos[sl, 1], 0.5 - pos[sl, 0]) - h[sl] + np.pi) % (2 * np.pi) - np.pi
    gA = pathway_gain(rates["hd"])
    gB = pathway_gain(rates["cb"])
    prefs_hd = np.linspace(-np.pi, np.pi, 60, endpoint=False)
    prefs_cb = np.linspace(-np.pi, np.pi, 36, endpoint=False)
    ratios = []
    bins = np.linspace(-np.pi, np.pi, 19)
    for i in np.linspace(0, 59, n_hd).astype(int):
        A = gA * von_mises(hd, params["hd"]["baseline_hz"],
                           params["hd"]["peak_hz"], params["hd"]["kappa"],
                           prefs_hd[i])
        for j in np.linspace(0, 35, n_cb).astype(int):
            B = gB * von_mises(cb_ang, params["cb"]["baseline_hz"],
                               params["cb"]["peak_hz"], params["cb"]["kappa"],
                               prefs_cb[j])
            r = interp(np.column_stack([A, B]))
            qs = np.quantile(B, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
            amps = []
            for q in range(5):
                m = (B >= qs[q]) & (B < qs[q + 1])
                idx = np.clip(np.digitize(hd[m], bins) - 1, 0, 17)
                cnt = np.bincount(idx, minlength=18)
                rr = np.bincount(idx, weights=r[m], minlength=18) / np.maximum(cnt, 1)
                amps.append(rr.max() - rr.min())
            ratios.append(amps[-1] / max(amps[0], 1e-9))
    return np.array(ratios)


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def main():
    params = load_params()
    d = np.load("data/trajectory.npz")
    t, pos, hd = d["t"], d["pos"], d["heading"]
    rates = compute_input_rates(t, pos, hd, params)

    # --- input tuning metrics ------------------------------------------- #
    hd_mvl, hd_hw = vm_metrics(params["hd"]["baseline_hz"],
                               params["hd"]["peak_hz"], params["hd"]["kappa"])
    cb_mvl, cb_hw = vm_metrics(params["cb"]["baseline_hz"],
                               params["cb"]["peak_hz"], params["cb"]["kappa"])

    # --- grid metrics ---------------------------------------------------- #
    modules = [(0.35, 0.98, 0.0, (0.123, 0.234)),
               (0.45, 1.47, 15.0, (0.173, 0.284)),
               (0.60, 2.45, 30.0, (0.223, 0.334))]
    grid_results = []
    for spacing, kappa, orient, phase in modules:
        _, _, R = grid_map(2.0, 161, spacing, kappa, orient, phase)
        g, r0 = gridness_and_spacing(R, 2.0, spacing)
        area = field_area_cm2(R, 2.0)
        grid_results.append(dict(spacing_param=spacing, kappa=kappa,
                                 orient=orient, gridness=g, measured_spacing=r0,
                                 field_area=area, map=R))

    # --- conjunctive metrics -------------------------------------------- #
    fp = np.load("data/fp_conjunctive.npz")
    r_fp = fp["r_fp_HD_x_CB"]
    cb_angle = (np.arctan2(0.5 - pos[:, 1], 0.5 - pos[:, 0]) - hd + np.pi) % (2 * np.pi) - np.pi
    cb_pref = -np.pi
    hd_pref = -np.pi          # preferred direction of HD cell 0
    hd_rel = (hd - hd_pref + np.pi) % (2 * np.pi) - np.pi
    centers, curves, amps, cb_means = conditional_hd_curves(
        r_fp, hd_rel, rates["cb"][:, 0])
    ratio = amps[-1] / max(amps[0], 1e-9)

    ratios = model_scaling_distribution(rates, params, make_conj_params())

    # -------------------------------------------------------------------- #
    fig = plt.figure(figsize=(7.8, 6.8))
    gs = fig.add_gridspec(2, 3, hspace=0.46, wspace=0.62)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 0])
    ax_e = fig.add_subplot(gs[1, 1])
    ax_f = fig.add_subplot(gs[1, 2])

    # (a) HD tuning ------------------------------------------------------- #
    th = np.linspace(-np.pi, np.pi, 2000)
    r_hd = von_mises(th, params["hd"]["baseline_hz"], params["hd"]["peak_hz"],
                     params["hd"]["kappa"])
    ax_a.plot(np.degrees(th), r_hd, color=BLUE, lw=1.8)
    ax_a.axvspan(-58, -52, color=BLUE, alpha=0.10, lw=0)
    ax_a.axvspan(52, 58, color=BLUE, alpha=0.10, lw=0)
    ax_a.axhline(params["hd"]["baseline_hz"] + params["hd"]["peak_hz"] / 2,
                 color=GREY, ls="--", lw=0.6)
    ax_a.set_xlim(-180, 180); ax_a.set_ylim(0, 8.6)
    ax_a.set_xticks([-180, -90, 0, 90, 180])
    ax_a.set_xlabel("heading (deg)"); ax_a.set_ylabel("rate (Hz)")
    ax_a.set_title("(a) head direction")
    ax_a.text(0.98, 0.97,
              f"HWHM {hd_hw:.1f}$^\\circ$ (exp 52-58)\n"
              f"MVL {hd_mvl:.2f} (exp 0.42$\\pm$0.01)",
              transform=ax_a.transAxes, va="top", ha="right", fontsize=7.0,
              bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5))

    # (b) CB tuning ------------------------------------------------------- #
    phi = np.linspace(-np.pi, np.pi, 2000)
    r_cb = von_mises(phi, params["cb"]["baseline_hz"], params["cb"]["peak_hz"],
                     params["cb"]["kappa"])
    ax_b.plot(np.degrees(phi), r_cb, color=RED, lw=1.8)
    ax_b.axvspan(-65, -55, color=RED, alpha=0.10, lw=0)
    ax_b.axvspan(55, 65, color=RED, alpha=0.10, lw=0)
    ax_b.axhline(params["cb"]["baseline_hz"] + params["cb"]["peak_hz"] / 2,
                 color=GREY, ls="--", lw=0.6)
    ax_b.set_xlim(-180, 180); ax_b.set_ylim(0, 8.2)
    ax_b.set_xticks([-180, -90, 0, 90, 180])
    ax_b.set_xlabel("centre bearing (deg)"); ax_b.set_ylabel("rate (Hz)")
    ax_b.set_title("(b) centre bearing")
    ax_b.text(0.98, 0.97,
              f"HWHM {cb_hw:.1f}$^\\circ$ (exp 55-65)\n"
              f"MVL {cb_mvl:.2f} (exp 0.51-0.55)",
              transform=ax_b.transAxes, va="top", ha="right", fontsize=7.0,
              bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5))

    # (c) CD tuning ------------------------------------------------------- #
    dd = np.linspace(0, 0.71, 200)
    r_cd = np.clip(params["cd"]["baseline_hz"] + params["cd"]["slope_hz_per_m"] * dd,
                   0, params["cd"]["peak_hz"])
    ax_c.plot(dd, r_cd, color=TEAL, lw=1.8)
    for s in (5.0, 7.5, 10.0):
        ax_c.plot(dd, np.clip(1.0 + s * dd, 0, 18), color=GREY, lw=0.6, alpha=0.5)
    ax_c.set_xlim(0, 0.72); ax_c.set_ylim(0, 18.5)
    ax_c.set_xlabel("distance to centre (m)"); ax_c.set_ylabel("rate (Hz)")
    ax_c.set_title("(c) centre distance")
    ax_c.text(0.03, 0.97,
              "slope 10 Hz/m (exp 5-10)\nlinear $R^2\\approx1$ (exp 0.6-0.9)",
              transform=ax_c.transAxes, va="top", fontsize=7.0,
              bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5))

    # (d) grid map and gridness ------------------------------------------ #
    g0 = grid_results[0]
    im = ax_d.imshow(g0["map"] * 15.0, origin="lower", extent=[0, 2, 0, 2],
                     cmap="viridis", vmin=0, vmax=15)
    ax_d.set_xlim(0.2, 1.45); ax_d.set_ylim(0.2, 1.45)
    ax_d.set_xlabel("x (m)"); ax_d.set_ylabel("y (m)")
    ax_d.set_title("(d) grid cell")
    ax_d.set_aspect("equal")
    fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.02, label="Hz")
    inset = ax_d.inset_axes([0.55, 0.06, 0.41, 0.32])
    xs = np.arange(3)
    gv = [g["gridness"] for g in grid_results]
    inset.bar(xs, gv, color=[TEAL, "#3a8f83", "#246b62"], width=0.62)
    inset.axhline(0.57, color=RED, ls="--", lw=0.7)
    inset.set_xticks(xs); inset.set_xticklabels(["1", "2", "3"], fontsize=6.0)
    inset.set_ylim(0, 1.05); inset.set_yticks([])
    inset.set_ylabel("gridness", fontsize=6.0, labelpad=1)
    inset.tick_params(axis="x", length=0, labelsize=6.0)
    for x, v in zip(xs, gv):
        inset.text(x, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8)

    # (e) conjunctive scaling -------------------------------------------- #
    cmap = plt.get_cmap("viridis")
    labels = ["CB low", "", "CB mid", "", "CB high"]
    for q in range(curves.shape[0]):
        ax_e.plot(np.degrees(centers), curves[q], color=cmap(q / 4.0),
                  lw=1.3, label=labels[q] or None)
    ax_e.set_xlim(-180, 180); ax_e.set_xticks([-180, -90, 0, 90, 180])
    ax_e.set_xlabel("heading relative to preferred (deg)")
    ax_e.set_ylabel("rate (Hz)")
    ax_e.set_title("(e) HD $\\times$ CB conjunction")
    ax_e.legend(frameon=False, fontsize=6.0, loc="upper left",
                handlelength=1.0, borderpad=0.1, labelspacing=0.25)


    # (f) summary --------------------------------------------------------- #
    metrics = [
        ("HD half-width", hd_hw, 52, 58, "deg"),
        ("HD MVL", hd_mvl, 0.41, 0.43, ""),
        ("CB half-width", cb_hw, 55, 65, "deg"),
        ("CB MVL", cb_mvl, 0.51, 0.55, ""),
        ("CD slope", params["cd"]["slope_hz_per_m"], 5, 10, "Hz/m"),
        ("Grid spacing", grid_results[1]["measured_spacing"], 0.35, 0.73, "m"),
        ("Field area", grid_results[0]["field_area"], 326, 709, "cm$^2$"),
    ]
    ys = np.arange(len(metrics))[::-1]
    for y, (lab, val, lo, hi, unit) in zip(ys, metrics):
        mid = 0.5 * (lo + hi)
        lo_r, hi_r = lo / mid, hi / mid
        ax_f.hlines(y, lo_r, hi_r, color=GREY, lw=2.0, alpha=0.55)
        rel = (val - hi) / mid if val > hi else ((lo - val) / mid if val < lo else 0.0)
        color = BLUE if rel <= 0.05 else (GOLD if rel <= 0.15 else RED)
        ax_f.plot(val / mid, y, "o", color=color, ms=4.0)
        ax_f.text(1.52, y, f"{val:.2f} vs {lo:g}-{hi:g}", va="center", fontsize=6.5)
    ax_f.axvline(1.0, color=RED, ls="--", lw=0.8)
    ax_f.set_yticks(ys); ax_f.set_yticklabels([m[0] for m in metrics], fontsize=6.0)
    ax_f.set_xscale("log")
    ax_f.set_xlim(0.45, 2.6)
    ax_f.set_xlabel("model / experiment midpoint")
    ax_f.set_title("(f) summary")

    fig.savefig(FIG / "fig4_comparison.pdf", bbox_inches="tight")
    fig.savefig(PREV / "fig4_comparison.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("saved fig4_comparison")
    print("HD MVL %.3f HWHM %.1f; CB MVL %.3f HWHM %.1f" % (hd_mvl, hd_hw, cb_mvl, cb_hw))
    for g in grid_results:
        print("grid lam %.2f: gridness %.3f spacing %.3f area %.0f cm2"
              % (g["spacing_param"], g["gridness"], g["measured_spacing"], g["field_area"]))
    print("conjunctive amplitude ratio %.2f; model scaling fraction %.2f; "
          "median ratio %.2f" % (ratio, np.mean(ratios > 1.2), np.median(ratios)))


if __name__ == "__main__":
    main()
