"""figures/fig10_nsga2_convergence.py -- NSGA-II convergence (HV) and reproducibility (5 seeds)."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.size": 10.5, "axes.labelsize": 11,
    "figure.dpi": 300, "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.3,
    "savefig.bbox": "tight",
})

conv = np.load("../sensitivity/nsga2_convergence.npz")
repro = np.load("../sensitivity/nsga2_reproducibility.npz")

fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.8))
fig.subplots_adjust(wspace=0.3)

hv = conv["hv_per_gen"]
axs[0].plot(np.arange(1, len(hv)+1), hv, color="#4c72b0", lw=1.8)
axs[0].axhline(hv[-1], color="k", ls="--", lw=1, alpha=0.6)
axs[0].set_xlabel("Generation"); axs[0].set_ylabel("Hypervolume indicator")
axs[0].set_title("(a) Convergence (seed 1)", fontsize=10.5)

cols = plt.cm.viridis(np.linspace(0.1, 0.9, 5))
for i, s in enumerate((1,2,3,4,5)):
    Xc, W = repro[f"Xc_s{s}"], repro[f"W_s{s}"]/1000
    o = np.argsort(W)
    axs[1].plot(W[o], Xc[o], '-', lw=1.3, color=cols[i], label=f"seed {s}")
axs[1].set_xlabel("Catalyst mass (t)"); axs[1].set_ylabel("Overall SO$_2$ conversion, $X$")
axs[1].set_title("(b) Reproducibility (5 seeds)", fontsize=10.5)
axs[1].legend(fontsize=7.5, loc="lower right")

fig.savefig("Fig7_nsga2_convergence.png")
print("Fig. 7 written.")
