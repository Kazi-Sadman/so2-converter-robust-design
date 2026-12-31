"""figures/fig11_maxwell_stefan.py -- Maxwell-Stefan pellet profile and eta comparison."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "maxwell_stefan"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reactor"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kinetics"))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ms_pellet_model import solve_pellet, LC
import effectiveness_factor as ef
from kinetics_models import partial_pressures, rate_hougen_watson

plt.rcParams.update({
    "font.family": "serif", "font.size": 10.5, "axes.labelsize": 11,
    "figure.dpi": 300, "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.3,
    "savefig.bbox": "tight",
})
THETA = np.load("../kinetics/hw_theta_bestfit.npy")
POINTS = [(420, 0.01), (480, 0.20), (550, 0.45), (600, 0.62), (450, 0.85), (430, 0.95)]

fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.8))
fig.subplots_adjust(wspace=0.32)

# (a) concentration profile at a representative condition (T=550C, X=0.45)
Tc, Xc = 550, 0.45
Tk = Tc + 273.15
a, b, c = partial_pressures(10.44, 10.56, Xc*100, 1.184)
x_bulk = dict(SO2=a/1.184, O2=b/1.184, SO3=c/1.184); x_bulk["N2"] = 1-sum(x_bulk.values())
out = solve_pellet(Tk, 1.184, x_bulk, 600.0)
z = np.linspace(0, LC, 100)*1000  # mm
y = out["sol"].sol(np.linspace(0, LC, 100))
axs[0].plot(z, y[0]/x_bulk["SO2"], color="#4c72b0", lw=2, label="$x_{SO_2}/x_{SO_2,bulk}$")
axs[0].plot(z, y[1]/x_bulk["O2"], color="#55a868", lw=2, label="$x_{O_2}/x_{O_2,bulk}$")
axs[0].plot(z, y[2]/x_bulk["SO3"], color="#dd8452", lw=2, label="$x_{SO_3}/x_{SO_3,bulk}$")
axs[0].set_xlabel("Distance from pellet centre, $z$ (mm)")
axs[0].set_ylabel("Local / bulk mole fraction")
axs[0].set_title("(a) Pellet concentration profile\n(T=550\u00B0C, X=0.45)", fontsize=10)
axs[0].legend(fontsize=8, loc="center left")
axs[0].axvline(LC*1000, color='gray', lw=0.8, ls=':')

# (b) eta comparison across representative points
eta_simple, eta_rig = [], []
for Tc_, Xc_ in POINTS:
    Tk_ = Tc_+273.15
    a_,b_,c_ = partial_pressures(10.44,10.56,Xc_*100,1.184)
    r = rate_hougen_watson(THETA, Tk_, a_, b_, c_)
    C_SO2 = a_*101325.0/(8.314*Tk_)
    e_s,_ = ef.effectiveness_factor(r, C_SO2, Tk_, 1.184, 600.0)
    xb = dict(SO2=a_/1.184, O2=b_/1.184, SO3=c_/1.184); xb["N2"]=1-sum(xb.values())
    o = solve_pellet(Tk_, 1.184, xb, 600.0)
    eta_simple.append(e_s); eta_rig.append(o["eta_rigorous"])

x = np.arange(len(POINTS))
w = 0.35
axs[1].bar(x-w/2, eta_simple, width=w, color="#c44e52", label="Simplified (pseudo-1st-order)\nThiele modulus, Eqs. (11)-(15)")
axs[1].bar(x+w/2, eta_rig, width=w, color="#4c72b0", label="Rigorous Stefan-Maxwell\n(this section)")
axs[1].set_xticks(x); axs[1].set_xticklabels([f"{t}\u00B0C\nX={xc}" for t,xc in POINTS], fontsize=7.5)
axs[1].set_ylabel("Effectiveness factor, $\\eta$")
axs[1].set_title("(b) Simplified vs. rigorous $\\eta$", fontsize=10)
axs[1].legend(fontsize=7.5, loc="upper left")

fig.savefig("Fig11_maxwell_stefan.png")
print("Fig. 11 written.")
print("eta_simple:", np.round(eta_simple,3))
print("eta_rig:   ", np.round(eta_rig,3))
