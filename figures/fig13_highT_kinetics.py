"""figures/fig13_highT_kinetics.py -- extrapolation uncertainty of the kinetics (sensitivity/high_T_kinetics.py)."""
import numpy as np, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(__file__)
plt.rcParams.update({"font.family": "serif", "font.size": 10.5, "axes.labelsize": 11, "figure.dpi": 300, "savefig.dpi": 300,
                     "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight"})
d = np.load(os.path.join(HERE, "..", "sensitivity", "high_T_results.npz"), allow_pickle=True)
A = d["A"]; T = A[:, 0]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.9)); fig.subplots_adjust(wspace=0.28)
ax = axs[0]
ax.axvspan(361, 404, color="0.85", label="Lab-data range (361-404 C)")
ax.fill_between(T, A[:, 1], A[:, 2], color="#4c72b0", alpha=0.35, label="Bootstrap 5-95% band (HW refit)")
ax.plot(T, np.ones_like(T), "-", color="#4c72b0", lw=1.5, label="HW best fit")
ax.plot(T, A[:, 4], "s-", color="#55a868", ms=4, lw=1.4, label="Kiss et al. plant-fitted")
ax.plot(T, A[:, 5], "^-", color="#dd8452", ms=4, lw=1.4, label="Calderbank (original report)")
ax.set_yscale("log"); ax.set_xlabel("Temperature (C)"); ax.set_ylabel("Rate relative to HW best fit (X = 30% gas)")
ax.set_title("(a) Rate prediction uncertainty", fontsize=10.5); ax.legend(fontsize=7.2, loc="lower left")
ax = axs[1]
deltas = d["deltas"] * 100; names = list(d["designs"]); res = d["res"]
for n, row, c in zip(names, res, ["#c44e52", "0.4", "#4c72b0", "#55a868"]):
    ax.plot(deltas, row, "o-", color=c, lw=1.6, ms=4, label=n.replace(" (rigorous eta)", "").replace("practical optimum", "practical opt."))
ax.axvline(-26, color="k", ls=":", lw=1); ax.text(-25.5, 0.9, "Kiss slope", fontsize=7.5, rotation=90, va="bottom")
ax.set_xlabel("Change of slope $\\theta_1$ (%); rate at 387 C fixed"); ax.set_ylabel("Overall conversion $X$ (simplified $\\eta$)")
ax.set_title("(b) Design sensitivity to extrapolation slope", fontsize=10.5); ax.legend(fontsize=7, loc="lower right")
fig.savefig(os.path.join(HERE, "Fig13_highT_kinetics.png")); print("Fig. 13 written")
