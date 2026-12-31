"""figures/fig8_monte_carlo.py -- Monte Carlo kinetic-uncertainty propagation figure."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.size": 10.5, "axes.labelsize": 11,
    "figure.dpi": 300, "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.3,
    "savefig.bbox": "tight",
})

d = np.load("../sensitivity/monte_carlo_results.npz")
Xb, Xo = d["X_baseline"], d["X_optimum"]

fig, ax = plt.subplots(figsize=(5.6, 4.0))
bins = np.linspace(0.90, 1.00, 60)
ax.hist(Xb, bins=bins, alpha=0.6, color="#c44e52", label=f"Baseline (11.35 t)\nmean={Xb.mean():.4f}, sd={Xb.std():.4f}", density=True)
ax.hist(Xo, bins=bins, alpha=0.6, color="#4c72b0", label=f"Optimised (6.04 t)\nmean={Xo.mean():.4f}, sd={Xo.std():.4f}", density=True)
ax.axvline(0.95, color="k", ls=":", lw=1.2, label="X = 0.95 reference")
ax.set_xlabel("Overall SO$_2$ conversion, $X$ (1000 samples)")
ax.set_ylabel("Probability density")
ax.legend(fontsize=8, loc="upper left")
ax.set_title("Monte Carlo propagation of kinetic-parameter uncertainty", fontsize=10.5)
fig.savefig("Fig8_monte_carlo.png")
print("Fig. 8 written.")
