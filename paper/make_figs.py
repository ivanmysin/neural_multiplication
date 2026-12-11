"""Publication figures (English) for the bioRxiv paper.

Saves vector PDFs into paper/figs/ and PNG previews into paper/figs/preview/.

    PYTHONPATH=. .venv/bin/python paper/make_figs.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle, FancyBboxPatch

from fp.physio import (population_rate, stationary, drift, _grid,
                       synaptic_fractions, PhysioParams)
from fp.dual import matrix as dual_matrix, conjunctivity as dual_conj
from sim.fp_sim import make_conj_params, pathway_gain
from sim.inputs import compute_input_rates, load_params, tuning_report

FIG = Path("paper/figs"); PREV = FIG / "preview"
FIG.mkdir(parents=True, exist_ok=True); PREV.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42,
    "font.family": "DejaVu Sans",
})
BLUE, RED, TEAL, GREY = "#1f5fa9", "#c43d1f", "#2a9d8f", "#888888"


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(PREV / f"{name}.png", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("saved", name)


# --------------------------------------------------------------------------- #
def fig1_mechanism():
    p = make_conj_params()
    V = np.linspace(-70, -40, 500)
    B = p.B(V); drive = p.E_NMDA - V; gain = B * drive

    fig = plt.figure(figsize=(7.2, 2.35))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.35, 1, 1, 1], wspace=0.55)

    # (a) schematic
    ax = fig.add_subplot(gs[0]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.05, 7.0), 2.6, 1.5, boxstyle="round,pad=0.10",
                                fc="#dbe7f5", ec=BLUE, lw=1))
    ax.text(1.35, 7.75, "Input A", ha="center", va="center", fontsize=6.5, color=BLUE)
    ax.add_patch(FancyBboxPatch((0.05, 1.5), 2.6, 1.5, boxstyle="round,pad=0.10",
                                fc="#f6ddd4", ec=RED, lw=1))
    ax.text(1.35, 2.25, "Input B", ha="center", va="center", fontsize=6.5, color=RED)
    ax.add_patch(Circle((7.7, 5.0), 1.35, fc="#e8f3ee", ec=TEAL, lw=1.2))
    ax.text(7.7, 5.0, "E", ha="center", va="center", fontsize=10, color=TEAL)
    ax.add_patch(FancyArrowPatch((2.8, 7.5), (6.3, 5.7), arrowstyle="-|>",
                                 mutation_scale=9, lw=1.1, color=BLUE))
    ax.add_patch(FancyArrowPatch((2.8, 2.5), (6.3, 4.3), arrowstyle="-|>",
                                 mutation_scale=9, lw=1.1, color=RED))
    ax.text(5.05, 7.15, "NMDA", fontsize=6.5, color=BLUE, ha="center")
    ax.text(5.05, 2.75, "AMPA", fontsize=6.5, color=RED, ha="center")
    ax.text(4.15, 6.05, "Mg$^{2+}$\nblock", fontsize=5.5, color=GREY, ha="center",
            va="center")
    ax.add_patch(FancyArrowPatch((9.05, 5.0), (9.85, 5.0), arrowstyle="-|>",
                                 mutation_scale=9, lw=1.1, color="k"))
    ax.text(9.45, 5.55, "r", fontsize=7, ha="center")
    ax.text(5.0, 0.35, r"$r \propto A\cdot B$", fontsize=8.5, ha="center")
    ax.set_title("(a) Circuit", fontsize=9)

    for k, (y, lab, col) in enumerate([
            (B, r"$B(V)$", BLUE),
            (drive, r"$E_{\mathrm{NMDA}}-V$", RED),
            (gain, r"$B(V)(E_{\mathrm{NMDA}}-V)$", TEAL)]):
        ax = fig.add_subplot(gs[k + 1])
        ax.plot(V, y, color=col, lw=2)
        ax.axvspan(-60, -45, color=col, alpha=0.10)
        ax.axvline(-60, color=GREY, ls="--", lw=0.6)
        ax.axvline(-45, color=GREY, ls="--", lw=0.6)
        ax.set_xlim(-70, -40)
        ax.set_xlabel("V (mV)")
        ax.set_title(f"({'bcd'[k]}) {lab}", fontsize=9)
    fig.savefig(FIG / "fig1_mechanism.pdf", bbox_inches="tight")
    fig.savefig(PREV / "fig1_mechanism.png", bbox_inches="tight", dpi=160)
    plt.close(fig); print("saved fig1_mechanism")


# --------------------------------------------------------------------------- #
def fig2_matrix():
    p = make_conj_params()
    rAs = np.array([0, 1, 2, 4, 6, 8], float)
    rBs = np.array([0, 1, 2, 4, 6, 8], float)
    M = np.array([[population_rate(a, b, p) for b in rBs] for a in rAs])
    A, B = np.meshgrid(rAs, rBs, indexing="ij")
    X = (A * B).ravel(); y = M.ravel()
    k = (X @ y) / (X @ X)
    pred = (k * A * B)
    r2 = 1 - np.sum((y - pred.ravel()) ** 2) / np.sum((y - y.mean()) ** 2)
    corr = np.corrcoef(X, y)[0, 1]

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
    for ax, mat, title in [(axes[0], M, "(a) FP model"),
                           (axes[1], pred, f"(b) $k\\,r_A r_B$\n$R^2$={r2:.3f}")]:
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="viridis",
                       extent=[-0.5, len(rBs) - 0.5, -0.5, len(rAs) - 0.5])
        ax.set_xticks(range(len(rBs))); ax.set_xticklabels([f"{b:.0f}" for b in rBs])
        ax.set_yticks(range(len(rAs))); ax.set_yticklabels([f"{a:.0f}" for a in rAs])
        ax.set_xlabel("input B (AMPA), Hz"); ax.set_ylabel("input A (NMDA), Hz")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, label="Hz")
    ax = axes[2]
    ax.scatter(y, pred.ravel(), s=18, color=BLUE)
    lim = [0, max(y.max(), pred.max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=0.7)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("FP model, Hz"); ax.set_ylabel("$k\\,r_A r_B$, Hz")
    ax.set_title(f"(c) corr={corr:.3f}")

    fig.tight_layout()
    save(fig, "fig2_matrix")


# --------------------------------------------------------------------------- #
def fig3_trajectory():
    d = np.load("data/fp_conjunctive.npz")
    types = [("HD_x_CB", "HD × CB"), ("CB_x_CD", "CB × CD"), ("HD_x_grid", "HD × grid")]
    fig = plt.figure(figsize=(8.6, 7.2))
    gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 1.2], hspace=0.55, wspace=0.62)
    for row, (key, lab) in enumerate(types):
        m_fp = np.nan_to_num(d[f"map_fp_{key}"]); m_pr = np.nan_to_num(d[f"map_pred_{key}"])
        r_fp = d[f"r_fp_{key}"]; r_pr = d[f"r_pred_{key}"]
        vmax = np.nanpercentile(np.r_[m_fp.ravel(), m_pr.ravel()], 99)
        ax = fig.add_subplot(gs[row, 0])
        im = ax.imshow(m_fp.T, origin="lower", aspect="auto", cmap="viridis",
                       extent=[0, 1, 0, 1], vmin=0, vmax=vmax)
        ax.set_title(f"FP model — {lab}")
        ax.set_xlabel("normalized input A"); ax.set_ylabel("normalized input B")
        ax2 = fig.add_subplot(gs[row, 1])
        ax2.imshow(m_pr.T, origin="lower", aspect="auto", cmap="magma",
                   extent=[0, 1, 0, 1], vmin=0, vmax=vmax)
        ax2.set_title("product $k f_A f_B$")
        ax2.set_xlabel("normalized input A"); ax2.set_ylabel("normalized input B")
        fig.colorbar(im, ax=ax2, fraction=0.040, pad=0.02, label="Hz")
        ax3 = fig.add_subplot(gs[row, 2])
        n = min(len(r_fp), 6000); sl = slice(0, n, 5)
        t = np.arange(len(r_fp[sl])) * 0.05
        ax3.plot(t, r_fp[sl], color=BLUE, lw=0.9, label="FP")
        ax3.plot(t, r_pr[sl], color=RED, lw=0.8, ls="--", label="product")
        ax3.set_xlabel("time (s)"); ax3.set_ylabel("Hz")
        ax3.set_title(f"traces — {lab}")
        ax3.legend(frameon=False, fontsize=6)
    save(fig, "fig3_trajectory")


# --------------------------------------------------------------------------- #
def fig4_dual():
    p = make_conj_params()
    R = np.arange(0, 11, 0.5)
    bvals = np.array([0.0, 0.25, 0.5, 0.75, 1.0]); G = 0.5
    CV = np.zeros((5, 5))
    for i, bA in enumerate(bvals):
        for j, bB in enumerate(bvals):
            M = dual_matrix(R, R, p, G * (1 - bA), G * bA, G * (1 - bB), G * bB)
            CV[i, j] = dual_conj(M, R, R)["acv"]

    fig = plt.figure(figsize=(8.6, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1, 1], wspace=0.6)
    ax = fig.add_subplot(gs[0])
    im = ax.imshow(CV, origin="lower", cmap="magma", vmin=0, vmax=0.6)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{b:.2f}" for b in bvals])
    ax.set_yticks(range(5)); ax.set_yticklabels([f"{b:.2f}" for b in bvals])
    ax.set_xlabel("NMDA fraction, input B"); ax.set_ylabel("NMDA fraction, input A")
    ax.set_title("(a) interaction (CV)")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{CV[i,j]:.2f}", ha="center", va="center",
                    fontsize=6.5, color="white" if CV[i, j] < 0.35 else "black")
    ax.plot([-0.5, 4.5], [-0.5, 4.5], "w--", lw=0.7, alpha=0.6)
    fig.colorbar(im, ax=ax, fraction=0.046, label="CV")

    # slices along rA+rB=10
    def sl(bA, bB, ssum=10.0):
        rA = np.arange(0, ssum + 0.01, 0.5); rB = ssum - rA
        from fp.dual import rate_dual
        return rA, np.array([rate_dual(a, b, p, G * (1 - bA), G * bA,
                                       G * (1 - bB), G * bB) for a, b in zip(rA, rB)])
    ax = fig.add_subplot(gs[1])
    for (bA, bB, lab, col) in [(0.5, 0.5, "symmetric 50/50 (additive)", BLUE),
                               (1.0, 0.0, "A=NMDA, B=AMPA", RED),
                               (0.0, 1.0, "A=AMPA, B=NMDA", TEAL)]:
        rA, r = sl(bA, bB)
        ax.plot(rA, r, color=col, lw=1.8, label=lab)
    ax.set_xlabel("input A, Hz  ($r_A+r_B$=10 Hz)"); ax.set_ylabel("rate, Hz")
    ax.set_title("(b) along equal input sum"); ax.legend(frameon=False, fontsize=6)
    ax = fig.add_subplot(gs[2])
    for ssum, col in [(4, "#8ecae6"), (6, "#219ebc"), (8, "#023047")]:
        rA, r = sl(1.0, 0.0, ssum); ax.plot(rA, r, color=col, lw=1.6, label=f"sum={ssum}")
        rA2, r2 = sl(0.5, 0.5, ssum); ax.plot(rA2, r2, "--", color=col, lw=0.9, alpha=0.7)
    ax.set_xlabel("input A, Hz"); ax.set_ylabel("rate, Hz")
    ax.set_title("(c) asymmetric vs additive"); ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    save(fig, "fig5_dual")


# --------------------------------------------------------------------------- #
def figS1_inputs():
    d = np.load("data/trajectory.npz")
    t, pos, hd = d["t"], d["pos"], d["heading"]
    params = load_params(); rates = compute_input_rates(t, pos, hd, params)
    tr = tuning_report(params)
    nshow = 2000
    tmax = t[nshow - 1]

    fig = plt.figure(figsize=(8.8, 5.6))
    gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.55)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(pos[:, 0], pos[:, 1], color=GREY, lw=0.3, alpha=0.6)
    sc = ax.scatter(pos[::20, 0], pos[::20, 1], c=d["speed"][::20], s=0.5, cmap="viridis")
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.set_title("(a) foraging trajectory")
    fig.colorbar(sc, ax=ax, fraction=0.040, pad=0.02)

    for k, (pop, lab) in enumerate([("hd", "(b) HD population"),
                                    ("cb", "(c) CB population")]):
        ax = fig.add_subplot(gs[0, k + 1])
        nunit = rates[pop].shape[1]
        ax.imshow(rates[pop][:nshow].T, origin="lower", aspect="auto", cmap="magma",
                  extent=[t[0], tmax, -0.5, nunit - 0.5])
        ax.set_xlabel("time (s)"); ax.set_ylabel("unit"); ax.set_title(lab)
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(t[:nshow], rates["cd"][:nshow, 0], color=RED, lw=0.8)
    ax.set_xlabel("time (s)"); ax.set_ylabel("Hz"); ax.set_title("(d) CD cell")
    ax = fig.add_subplot(gs[1, 1])
    nunit = rates["grid"].shape[1]
    ax.imshow(rates["grid"][:nshow].T, origin="lower", aspect="auto", cmap="viridis",
              extent=[t[0], tmax, -0.5, nunit - 0.5])
    ax.set_xlabel("time (s)"); ax.set_ylabel("unit"); ax.set_title("(e) grid population")
    ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
    txt = (f"HD: kappa={tr['hd_kappa']:.2f}, FWHM={tr['hd_fwhm_deg']:.0f} deg\n"
           f"CB: kappa={tr['cb_kappa']:.2f}, FWHM={tr['cb_fwhm_deg']:.0f} deg\n"
           f"CD slope={tr['cd_slope_hz_per_m']:.0f} Hz/m\n"
           f"grid spacings={tr['grid_spacings_m']} m\n"
           f"grid field radius={tr['grid_field_radius_m'][0]:.2f} m")
    ax.text(0.0, 0.9, txt, fontsize=7, va="top", family="monospace")
    ax.set_title("(f) tuning summary")
    save(fig, "figS1_inputs")


# --------------------------------------------------------------------------- #
def fig5_validation():
    p = make_conj_params(sigma_I=0.4)
    V, dV, n = _grid(p)
    Ivals = np.array([1.0, 1.2, 1.3, 1.4, 1.6, 2.0])
    fp = []
    for I in Ivals:
        p2 = make_conj_params(sigma_I=0.4); p2.I_inj = I
        V2, dV2, _ = _grid(p2)
        a = drift(V2, p2)
        fp.append(1000 * stationary(V2, a, p2.D, p2.V_reset, p2.tau_rp)[1])
    fp = np.array(fp)
    # analytic (Brunel) in absolute frame
    from scipy.special import erfcx
    def analytic(mu, sig, tau, trp):
        y1 = (p.V_th - mu) / sig; y0 = (p.V_reset - mu) / sig
        u = np.linspace(y0, y1, 4000)
        return 1e3 / (trp + tau * np.sqrt(np.pi) * np.trapezoid(erfcx(-u), u))
    mu = p.E_L + Ivals / p.g_L
    # The standard Brunel formula uses the noise parameter sigma with
    # sigma^2 = 2 D tau_m; the stationary voltage s.d. is sqrt(D tau_m).
    sig = np.sqrt(2.0 * p.D * p.tau_m)
    an = np.array([analytic(m, sig, p.tau_m, p.tau_rp) for m in mu])

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6))
    ax = axes[0]
    ax.plot(Ivals, fp, "o", color=BLUE, label="Fokker–Planck")
    ax.plot(Ivals, an, "-", color=RED, label="analytic (Brunel)")
    ax.set_xlabel(r"$I_{\mathrm{inj}}$ ($\mu$A/cm$^2$)"); ax.set_ylabel("rate (Hz)")
    ax.set_title("(a) f–I validation"); ax.legend(frameon=False, fontsize=7)

    ax = axes[1]
    if Path("data/fp_speed_sweep.json").exists():
        d = json.load(open("data/fp_speed_sweep.json"))
        sp = [r["speed"] for r in d["runs"]]
        for key, lab, col in [("HD_x_CB", "HD×CB", BLUE),
                              ("CB_x_CD", "CB×CD", RED),
                              ("HD_x_grid", "HD×grid", TEAL)]:
            y = [r["types"][key]["metrics"]["r2"] for r in d["runs"]]
            ax.plot(sp, y, "-o", color=col, label=lab)
        ax.set_xlabel("running speed (m/s)"); ax.set_ylabel(r"$R^2$ vs approximate product")
        ax.set_title("(b) physiological speeds"); ax.legend(frameon=False, fontsize=7)
        ax.set_ylim(0, 1.0)
    fig.tight_layout()
    save(fig, "fig6_validation")


def fig4_comparison():
    """Model-vs-experiment comparison figure (see make_comparison_fig.py)."""
    from make_comparison_fig import main as _main
    _main()


# --------------------------------------------------------------------------- #
def figS2_controls():
    """Supplementary control: remove the voltage dependence of the Mg block."""
    from scipy.optimize import curve_fit

    r = np.array([0, 1, 2, 4, 6, 8.0])
    A, B = np.meshgrid(r, r, indexing="ij")
    x, y = A.ravel(), B.ravel()

    def matrix(p):
        return np.array([[population_rate(a, b, p) for b in r] for a in r])

    def r2(z, pred):
        return float(1 - np.sum((z - pred) ** 2) / np.sum((z - z.mean()) ** 2))

    def logistic(X, R, s0, w):
        a, b = X
        return R / (1 + np.exp(-(a + b - s0) / w))

    def product_r2(z):
        k = (x * y @ z) / ((x * y) @ (x * y))
        return r2(z, k * x * y)

    def sum_r2(z):
        popt, _ = curve_fit(logistic, (x, y), z, p0=[60, 8, 2], maxfev=20000)
        return r2(z, logistic((x, y), *popt))

    p = make_conj_params()
    M = matrix(p)
    p_fixed = make_conj_params()
    p_fixed.B = lambda V: np.full_like(np.asarray(V, dtype=float), 0.13)
    M_fixed = matrix(p_fixed)
    p_mg = make_conj_params()
    p_mg.Mg = 0.0
    M_mg = matrix(p_mg)

    conditions = [("B(V)", M), ("B fixed", M_fixed), ("[Mg]=0", M_mg)]
    prod = [product_r2(m.ravel()) for _, m in conditions]
    summ = [sum_r2(m.ravel()) for _, m in conditions]

    fig = plt.figure(figsize=(7.4, 2.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.55)
    for k, (name, mat) in enumerate(conditions[:2]):
        ax = fig.add_subplot(gs[0, k])
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="viridis",
                       vmin=0, vmax=45,
                       extent=[-0.5, len(r) - 0.5, -0.5, len(r) - 0.5])
        ax.set_xticks(range(len(r))); ax.set_xticklabels([f"{v:.0f}" for v in r])
        ax.set_yticks(range(len(r))); ax.set_yticklabels([f"{v:.0f}" for v in r])
        ax.set_xlabel("input B (AMPA), Hz"); ax.set_ylabel("input A (NMDA), Hz")
        ax.set_title(f"({chr(97+k)}) {name}")
        fig.colorbar(im, ax=ax, fraction=0.046, label="Hz")

    ax = fig.add_subplot(gs[0, 2])
    xs = np.arange(len(conditions)); w = 0.36
    ax.bar(xs - w / 2, prod, width=w, color=BLUE, label="product")
    ax.bar(xs + w / 2, summ, width=w, color=RED, label="saturating sum")
    ax.set_xticks(xs); ax.set_xticklabels([c[0] for c in conditions])
    ax.set_ylim(0, 1.05); ax.set_ylabel("$R^2$")
    ax.set_title("(c) descriptive fits")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "figS2_controls")


if __name__ == "__main__":
    fig1_mechanism()
    fig2_matrix()
    fig3_trajectory()
    fig4_comparison()
    fig4_dual()
    figS1_inputs()
    figS2_controls()
    fig5_validation()
