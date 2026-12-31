"""
figures/fig6_mounaam_validation.py

Generates Fig. 6 of the paper: the primary real-industrial-plant validation figure
(Section IV-E), overlaying the real 4-bed plant data of Mounaam et al. [paper ref. 9]
on the model-predicted temperature-conversion path computed purely from the energy
balance (Eqs. 3-4) -- see validation/mounaam2021_validation.py for the underlying
numerical check (Tables VI-VII of the paper).

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "validation"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reactor"))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from mounaam2021_validation import FEED, SO2_0, T_adiabatic, PLANT_DATA, SO3_ABSORPTION

plt.rcParams.update({
    "font.family": "serif", "font.size": 10.5, "axes.labelsize": 11,
    "axes.titlesize": 11.5, "legend.fontsize": 9, "figure.dpi": 300, "savefig.dpi": 300,
    "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight",
})

# equilibrium curve (beds 1-3, feed gas) and model trajectory, for plotting
from reactor_model_reference import rate as rate_report  # reuse report kinetics just for an
# illustrative equilibrium/trajectory backdrop (plant comparison itself is kinetics-free)

Ts = np.linspace(380, 660, 150)

def X_eq(Tc, n0_frac):
    # local equilibrium (rate=0) on a 100-mol basis matching FEED's normalisation
    n0 = {"SO2": n0_frac["SO2"], "O2": n0_frac["O2"], "SO3": n0_frac["SO3"], "N2": n0_frac["N2"]}
    x_max = min(n0["SO2"], 2 * n0["O2"]) * 0.9999
    g = lambda x: rate_report({"SO2": n0["SO2"]-x, "O2": n0["O2"]-0.5*x, "SO3": n0["SO3"]+x, "N2": n0["N2"]}, Tc, 1.5)
    try:
        return brentq(g, 1e-6, x_max) / n0["SO2"]
    except Exception:
        return np.nan

Xe = [X_eq(t, FEED) for t in Ts]

fig, ax = plt.subplots(figsize=(5.4, 4.1))
ax.plot(Ts, Xe, color="black", lw=1.6, ls="--", label="Illustrative equilibrium\n(report kinetics, this feed)")

# model-predicted trajectory through each bed (Eqs. 3-4 + reported X endpoints => smooth path)
n = dict(FEED); Xprev = 0.0
cols = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
for (bed, Tin, Tout_rep, Xcum), c in zip(PLANT_DATA, cols):
    if bed == 4:
        n["SO3"] *= (1 - SO3_ABSORPTION)
    Xtarget = Xcum/100
    xs = np.linspace(Xprev, Xtarget, 30)
    Ts_path = []
    for xfrac in xs:
        xi = (xfrac - Xprev) * SO2_0
        T, _ = T_adiabatic(n, Tin, xi)
        Ts_path.append(T)
    ax.plot(Ts_path, xs, color=c, lw=2.2, label=f"Bed {bed} (model path, Eqs. 3-4)")
    xi_full = (Xtarget - Xprev) * SO2_0
    _, n = T_adiabatic(n, Tin, xi_full)
    Xprev = Xtarget

# overlay plant-reported points
plant_T = [p[2] for p in PLANT_DATA]
plant_X = [p[3]/100 for p in PLANT_DATA]
ax.scatter(plant_T, plant_X, marker="o", s=70, facecolor="none", edgecolor="black",
           linewidth=1.6, zorder=6, label="Plant data (Mounaam et al. 2021)")

ax.set_xlabel("Temperature (°C)"); ax.set_ylabel("Cumulative SO$_2$ conversion, $X$")
ax.set_xlim(380, 660); ax.set_ylim(0.55, 1.02)
ax.legend(fontsize=7.2, loc="lower left")
fig.savefig("Fig6_mounaam_validation.png")
print("Fig. 6 written.")
