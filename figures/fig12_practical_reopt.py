"""figures/fig12_practical_reopt.py -- Fig. 12: re-optimisation with rigorous eta and practical constraints."""
import numpy as np, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(__file__)
OPT = os.path.join(HERE, "..", "optimization")
sys.path.insert(0, os.path.join(HERE, "..", "reactor"))
from reactor_model_rig import simulate_rig
plt.rcParams.update({"font.family": "serif", "font.size": 10.5, "axes.labelsize": 11, "figure.dpi": 300,
                     "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.3, "savefig.bbox": "tight"})

def load(name):
    d = np.load(os.path.join(OPT, name + ".npz"))
    m = d["feasible"] if "feasible" in d.files else np.ones(len(d["W"]), bool)
    o = np.argsort(d["W"][m]); return d["W"][m][o] / 1000, d["Xc"][m][o], (d["power_W"][m][o] / 1e3 if "power_W" in d.files else None)

base = np.array([420, 438, 438, 420, 0.423, 0.714, 1.202, 0.336])
bs = simulate_rig(base, "simplified", n_step=600); br = simulate_rig(base, "rigorous", n_step=600)

fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0)); fig.subplots_adjust(wspace=0.28)
ax = axs[0]
old = np.load(os.path.join(OPT, "pareto_deterministic_eta.npz")); o = np.argsort(old["W"])
ax.plot(old["W"][o] / 1000, old["Xc"][o], "-", color="0.6", lw=1.4, label="Table IV: simplified $\\eta$, $T_{max}$<=650 C, $L$>=0.05 m")
for name, lab, c, ls in [("practical_simplified_L0.3_s1", "Simplified $\\eta$, practical, $L$>=0.3 m", "#dd8452", "-"),
                         ("practical_rigorous_L0.3_s1", "Rigorous $\\eta$, practical, $L$>=0.3 m", "#4c72b0", "-"),
                         ("practical_rigorous_L0.5_s1", "Rigorous $\\eta$, practical, $L$>=0.5 m", "#55a868", "--"),
                         ("practical_rigorous_L0.2_s1", "Rigorous $\\eta$, practical, $L$>=0.2 m", "#8172b2", ":")]:
    W, X, _ = load(name); ax.plot(W, X, ls, color=c, lw=1.8, label=lab)
ax.scatter([11.35], [bs["X"][0]], marker="X", s=80, color="k", zorder=5, label="Baseline, simplified $\\eta$")
ax.scatter([11.35], [br["X"][0]], marker="X", s=80, color="#c44e52", zorder=5, label="Baseline, rigorous $\\eta$")
ax.set_xlim(2, 20); ax.set_ylim(0.90, 1.0)
ax.set_xlabel("Catalyst mass (t)"); ax.set_ylabel("Overall SO$_2$ conversion, $X$"); ax.set_title("(a) Pareto fronts", fontsize=10.5)
ax.legend(fontsize=6.6, loc="lower right")
ax = axs[1]
for name, lab, c in [("practical_simplified_L0.3_s1", "Simplified $\\eta$, practical", "#dd8452"), ("practical_rigorous_L0.3_s1", "Rigorous $\\eta$, practical", "#4c72b0")]:
    W, X, Pw = load(name); ax.plot(X, Pw, "-", color=c, lw=1.8, label=lab)
ax.scatter([bs["X"][0]], [bs["power_W"][0] / 1e3], marker="X", s=80, color="k", zorder=5, label="Baseline, simplified $\\eta$")
ax.scatter([br["X"][0]], [br["power_W"][0] / 1e3], marker="X", s=80, color="#c44e52", zorder=5, label="Baseline, rigorous $\\eta$")
ax.set_xlim(0.94, 1.0); ax.set_xlabel("Overall SO$_2$ conversion, $X$"); ax.set_ylabel("Bed blower power (kW)")
ax.set_title("(b) Blower power for bed pressure drop", fontsize=10.5); ax.legend(fontsize=7, loc="upper left")
fig.savefig(os.path.join(HERE, "Fig12_practical_reopt.png")); print("Fig. 12 written")
