"""figures/fig9_sobol.py -- Sobol sensitivity indices bar chart."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.size": 10.5, "axes.labelsize": 11,
    "figure.dpi": 300, "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.3,
    "savefig.bbox": "tight",
})

d = np.load("../sensitivity/sobol_results.npz", allow_pickle=True)
names_map = {"theta0": "$\\theta_0$ (kinetic pre-exp.)", "theta1": "$\\theta_1$ (kinetic $E_a$-term)",
             "theta2": "$\\theta_2$ (SO$_3$ inhibition)", "eps_p": "$\\varepsilon_p$ (pellet porosity)",
             "tau": "$\\tau$ (tortuosity)", "eps_bed": "$\\varepsilon_{bed}$ (bed voidage)"}
names = [names_map[n] for n in d["names"]]
S1, S1c, ST, STc = d["S1"], d["S1_conf"], d["ST"], d["ST_conf"]

fig, ax = plt.subplots(figsize=(6.2, 3.8))
x = np.arange(len(names)); w = 0.35
ax.bar(x-w/2, S1, width=w, yerr=S1c, color="#4c72b0", capsize=3, label="First-order $S_1$")
ax.bar(x+w/2, ST, width=w, yerr=STc, color="#dd8452", capsize=3, label="Total-order $S_T$")
ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
ax.set_ylabel("Sobol sensitivity index")
ax.legend(fontsize=9)
ax.set_title("Global Sobol sensitivity of overall conversion $X$\n(baseline design, kinetics vs. effectiveness-factor parameters)", fontsize=10)
fig.savefig("Fig9_sobol.png")
print("Fig. 9 written.")
