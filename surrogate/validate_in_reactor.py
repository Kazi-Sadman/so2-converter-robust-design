"""surrogate/validate_in_reactor.py -- end-to-end check: reactor conversion with the surrogate-based
rigorous eta vs. a Stefan-Maxwell BVP solved at every integration step ('direct' mode), for several
designs. Reported in the paper (Section IV-K)."""
import numpy as np, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reactor")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "optimization"))
from reactor_model_rig import simulate_rig
designs = np.array([
    [420, 438, 438, 420, 0.423, 0.714, 1.202, 0.336],        # corrected baseline
    list(__import__('design_library').table4_optimum()),     # Table IV analogue optimum (X=0.98)
    [470, 470, 460, 440, 0.30, 0.50, 0.60, 0.70],
    [450, 455, 450, 430, 0.40, 0.60, 0.80, 0.50],
])
if __name__ == "__main__":
    print(f"{'design':>7} {'X simplified':>13} {'X rigorous (surrogate)':>23} {'X rigorous (direct BVP)':>24} {'surr-direct':>12}")
    for k, d in enumerate(designs):
        xs = simulate_rig(d, "simplified", n_step=40)["X"][0]
        xr = simulate_rig(d, "rigorous", n_step=40)["X"][0]
        xd = simulate_rig(d, "direct", n_step=40)["X"][0]
        print(f"{k+1:7d} {xs:13.4f} {xr:23.4f} {xd:24.4f} {xr-xd:+12.5f}")
