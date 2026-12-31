"""
figures/generate_all_figures.py

Regenerates Figures 1-5 of the paper exactly as published. Run after the optimisation
scripts in optimization/ have produced their .npz result files (see README.md for the
full run order).

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "reactor"))
sys.path.insert(0, os.path.join(HERE, "..", "kinetics"))
sys.path.insert(0, os.path.join(HERE, "..", "data"))
sys.path.insert(0, os.path.join(HERE, "..", "optimization"))

plt.rcParams.update({
    "font.family": "serif", "font.size": 10.5, "axes.labelsize": 11,
    "axes.titlesize": 11.5, "legend.fontsize": 9, "figure.dpi": 300, "savefig.dpi": 300,
    "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight",
})
OUT = os.path.join(HERE)


def fig1_xt_diagnosis():
    import reactor_model_reference as ref
    beds = ref.corrected_baseline_design()
    Ts = np.linspace(380, 700, 150)

    def X_eq(Tc, n0):
        x_max = min(n0["SO2"], 2 * n0["O2"]) * 0.9999
        g = lambda x: ref.rate(ref.flows(n0, x), Tc, ref.P_FEED)
        return brentq(g, 1e-9, x_max) / n0["SO2"]

    Xe = [X_eq(t, ref.FEED) for t in Ts]
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ax.plot(Ts, Xe, color="black", lw=2, label="Adiabatic equilibrium (beds 1-3, feed gas)")
    cols = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    for b, c in zip(beds, cols):
        r = b["res"]
        X = 1 - np.array([ref.flows(b["n_in"], x)["SO2"] for x in r["xi"]]) / ref.SO2_0
        ax.plot(r["T"], X, color=c, lw=2.2, label=f"Bed {b['bed']} (corrected model)")
    T_pt = 693 - 273.15 + (303.84 * 0.74 / (1 + 0.0246 * 0.74))
    ax.scatter([T_pt], [0.74], marker="X", s=75, color="#9400D3", zorder=6,
               label="Original report, bed 1 outlet\n(X = 0.74; beyond equilibrium)")
    ax.set_xlabel("Temperature (C)"); ax.set_ylabel("Cumulative SO2 conversion, X")
    ax.set_xlim(390, 660); ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7.5, loc="lower left")
    fig.savefig(os.path.join(OUT, "Fig1_XT_diagnosis.png"))
    plt.close(fig)
    print("Fig. 1 written.")


def fig2_kinetics_parity():
    from doering_data import T, P, ys, yo, X, r_exp
    from kinetics_models import partial_pressures, equilibrium_constant, rate_calderbank, rate_hougen_watson
    theta = np.load(os.path.join(HERE, "..", "kinetics", "hw_theta_bestfit.npy"))
    pS2, pO2, pS3 = partial_pressures(ys, yo, X, P)
    Kp = equilibrium_constant(T)
    phi = pS3 / (Kp * pS2 * np.sqrt(pO2))
    ok = phi < 1
    r_fit = rate_hougen_watson(theta, T, pS2, pO2, pS3)
    r_rep = rate_calderbank(T, pS2, pO2, pS3, unit_factor=1000.0)

    fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.6))
    fig.subplots_adjust(wspace=0.32)
    for ax, r, ttl, ylim in [(axs[0], r_rep, "(a) Original report kinetics", (1e-7, 3e-2)),
                              (axs[1], r_fit, "(b) Refitted Hougen-Watson model", (1e-7, 3e-4))]:
        sc = ax.scatter(r_exp[ok], np.maximum(r[ok], 1e-9), c=P[ok], cmap="viridis",
                         s=18, edgecolor="k", linewidth=0.2)
        lim = np.array([1e-7, 3e-4])
        ax.plot(lim, lim, "k-", lw=1.1); ax.plot(lim, 2 * lim, "k--", lw=.6); ax.plot(lim, lim / 2, "k--", lw=.6)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1e-7, 3e-4); ax.set_ylim(*ylim)
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("Experimental rate (mol SO2 / kg.s)")
    axs[0].set_ylabel("Predicted rate (mol SO2 / kg.s)")
    fig.colorbar(sc, ax=axs, label="Pressure (atm)", fraction=0.05, pad=0.02)
    fig.savefig(os.path.join(OUT, "Fig2_kinetics_parity.png"))
    plt.close(fig)
    print("Fig. 2 written.")


def fig3_kinetics_crosscheck():
    from reactor_model import simulate
    from kinetics_models import rate_calderbank, rate_hougen_watson
    from kiss2010_kinetics import rate_kiss2010
    theta = np.load(os.path.join(HERE, "..", "kinetics", "hw_theta_bestfit.npy"))
    base = np.array([[420, 438, 438, 420, 0.423, 0.714, 1.202, 0.336]])

    def f_rep(Tk, a, b, c, kin): return rate_calderbank(Tk, a, b, c, unit_factor=1000.0)
    def f_fit(Tk, a, b, c, kin): return rate_hougen_watson(theta, Tk, a, b, c)
    def f_kiss(Tk, a, b, c, kin): return rate_kiss2010(Tk, a, b, c)

    vals = []
    for f in (f_rep, f_fit, f_kiss):
        r = simulate(base, f, n_step=1500)
        vals.append([float(bd["X"][0]) for bd in r["beds"]])

    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    x = np.arange(4); w = 0.25
    labels = ["Original report\n(Calderbank const.)", "Refitted to\nDoering et al. data",
              "Kiss et al. (2010)\nplant-fitted"]
    colors = ["#4c72b0", "#dd8452", "#55a868"]
    for j, (lab, v, c) in enumerate(zip(labels, vals, colors)):
        ax.bar(x + (j - 1) * w, v, width=w, label=lab, color=c, edgecolor="k", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels(["Bed 1", "Bed 2", "Bed 3", "Bed 4"])
    ax.set_ylabel("Cumulative SO2 conversion"); ax.set_ylim(0, 1.08)
    ax.legend(fontsize=7.6, loc="upper left")
    fig.savefig(os.path.join(OUT, "Fig3_kinetics_crosscheck.png"))
    plt.close(fig)
    print("Fig. 3 written.", vals)


def fig4_pareto_with_eta():
    from reactor_model_eta import simulate_eta
    d = np.load(os.path.join(HERE, "..", "optimization", "pareto_deterministic_eta.npz"))
    X, Xc, W = d["X"], d["Xc"], d["W"] / 1000
    o = np.argsort(W)
    base = np.array([[420, 438, 438, 420, 0.423, 0.714, 1.202, 0.336]])
    rb = simulate_eta(base, n_step=1200)
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.plot(W[o], Xc[o], "o-", ms=3.3, color="#4c72b0", mfc="white", mew=0.8,
            label="Pareto-optimal designs\n(NSGA-II, with eta)")
    ax.scatter([rb["W"][0] / 1000], [rb["X"][0]], marker="X", s=95, color="#c44e52", zorder=5,
               label="Baseline design\n(corrected report bed lengths)")
    ax.set_xlabel("Catalyst mass (t)"); ax.set_ylabel("Overall SO2 conversion, X")
    ax.legend(fontsize=8.3, loc="lower right")
    fig.savefig(os.path.join(OUT, "Fig4_pareto_with_eta.png"))
    plt.close(fig)
    print("Fig. 4 written.")


def fig5_robust_pareto():
    from reactor_model import simulate
    from kinetics_models import rate_hougen_watson
    d = np.load(os.path.join(HERE, "..", "optimization", "pareto_robust.npz"))
    X, Xw, W = d["X"], d["Xworst"], d["W"] / 1000
    o = np.argsort(W)
    sets = np.load(os.path.join(HERE, "..", "kinetics", "hw_theta_sets.npy"), allow_pickle=True).item()

    def f(Tk, a, b, c, kin): return rate_hougen_watson(kin, Tk, a, b, c)
    base = np.array([[420, 438, 438, 420, 0.423, 0.714, 1.202, 0.336]])
    xw_base = min(simulate(base, f, n_step=1500, kin=sets[k])["X"][0] for k in ("low", "best", "high"))

    fig, ax = plt.subplots(figsize=(5.6, 4.1))
    ax.plot(W[o], Xw[o], "o-", ms=3.3, color="#c44e52", mfc="white", mew=0.8,
            label="Robust front\n(worst-case over kinetic\nuncertainty set)")
    ax.scatter([11.35], [xw_base], marker="X", s=95, color="k", zorder=5,
               label="Baseline design\n(worst-case)")
    ax.set_xlabel("Catalyst mass (t)"); ax.set_ylabel("SO2 conversion, X")
    ax.set_ylim(0.93, 1.001)
    ax.legend(fontsize=7.8, loc="lower right")
    fig.savefig(os.path.join(OUT, "Fig5_robust_pareto.png"))
    plt.close(fig)
    print("Fig. 5 written.")


def fig6_mounaam_validation():
    """Imports and runs the standalone validation figure script (kept separate since it
    has its own small set of helper imports); see that file's docstring for details."""
    import runpy
    runpy.run_path(os.path.join(HERE, "fig6_mounaam_validation.py"), run_name="__main__")


if __name__ == "__main__":
    fig1_xt_diagnosis()
    fig2_kinetics_parity()
    fig3_kinetics_crosscheck()
    fig4_pareto_with_eta()
    fig5_robust_pareto()
    fig6_mounaam_validation()
