"""figures/fig10_eta_sensitivity.py -- tornado diagram for effectiveness-factor OAT sensitivity."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sensitivity"))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from effectiveness_sensitivity import main as run_sens

plt.rcParams.update({
    "font.family": "serif", "font.size": 10.5, "axes.labelsize": 11,
    "figure.dpi": 300, "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.3,
    "savefig.bbox": "tight",
})

rows = run_sens()
labels_map = {"eps_p": "Pellet porosity $\\varepsilon_p$", "tau": "Tortuosity $\\tau$",
              "OD": "Ring outer diameter", "ID_": "Ring inner diameter",
              "H": "Ring height", "eps_bed": "Bed void fraction $\\varepsilon_{bed}$"}
names = [labels_map[r[0]] for r in rows]
lo = [r[1] for r in rows]; base = rows[0][2]; hi = [r[3] for r in rows]
order = np.argsort([abs(h-l) for l, h in zip(lo, hi)])
names = [names[i] for i in order]; lo = [lo[i] for i in order]; hi = [hi[i] for i in order]

fig, ax = plt.subplots(figsize=(6.0, 3.6))
y = np.arange(len(names))
for i, (l, h) in enumerate(zip(lo, hi)):
    ax.barh(i, h-l, left=min(l,h), height=0.55, color="#4c72b0", edgecolor="k", linewidth=0.5)
ax.axvline(base, color="k", lw=1.2, ls="--", label=f"Base case (avg $\\eta$={base:.3f})")
ax.set_yticks(y); ax.set_yticklabels(names)
ax.set_xlabel("Average effectiveness factor, $\\eta$ (over six representative bed points)")
ax.legend(fontsize=8, loc="lower right")
ax.set_title("Effectiveness-factor sensitivity to pellet/bed parameters (\u00B120%)", fontsize=10.5)
fig.savefig("Fig10_eta_sensitivity.png")
print("Fig. 10 written.")
