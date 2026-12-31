"""
sensitivity/rigorous_eta_bounding.py

Bounding study of the design impact of the rigorous (Stefan-Maxwell) effectiveness factor
(maxwell_stefan/ms_pellet_model.py, Section IV-J). The rigorous eta is LOWER than the
simplified eta of Eqs. (11)-(15) by a factor of 0.52-0.91 (mean ~0.78) at the six
representative bed conditions. Rather than re-running the whole optimisation with a
boundary-value solve at every integration step (not done here), this script re-evaluates
two fixed designs -- the corrected baseline and the deterministic optimum at the X=0.98
target (Table IV) -- with the simplified eta multiplied by uniform scale factors spanning
that range (1.00 = simplified model; 0.78 = mean rigorous/simplified ratio; 0.52 = worst
case), to bound how much overall conversion would change.

This is a BOUNDING estimate, not a full re-optimisation: the true rigorous/simplified
ratio varies with local temperature and composition (0.52 at 600 C vs 0.91 at 430 C).

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reactor"))
from reactor_model_eta import simulate_eta

baseline = np.array([[420, 438, 438, 420, 0.423, 0.714, 1.202, 0.336]])
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "optimization"))
from design_library import table4_optimum
optimum98 = table4_optimum()[None, :]

if __name__ == "__main__":
    print(f"{'eta scale':>10} {'X baseline (11.35 t)':>22} {'X optimum (6.04 t)':>20}")
    for sc in (1.00, 0.91, 0.78, 0.52):
        xb = simulate_eta(baseline, n_step=400, eta_scale=sc)["X"][0]
        xo = simulate_eta(optimum98, n_step=400, eta_scale=sc)["X"][0]
        print(f"{sc:10.2f} {xb:22.4f} {xo:20.4f}")
