"""
optimization/optimize_practical.py

NSGA-II optimisation (Eq. 18) of the 3+1-bed converter under PRACTICAL operating constraints, with
either the simplified effectiveness factor (Eqs. 11-15) or the rigorous Stefan-Maxwell effectiveness
factor (via the ratio surrogate of surrogate/build_surrogate.py).  Paper Section IV-K.

Objectives (minimise):  [1 - X_overall,  W_catalyst (t)]
Decision vector:        x = [T_in,1..4 (C), L_1..4 (m)],  T_in in [390, 480] C,  L_i in [L_min, 3.0] m
Constraints:
    T_max            <= 630 C    (conservative margin below the ~650 C range at which V2O5 catalyst
                                   damage is reported; Table IV of the paper allowed 650 C)
    total dP         <= 15 kPa   (as before)
    phi_out,i        <= 0.95     each bed's outlet approach to equilibrium (Eq. 6) -- an operating margin
                                   so no bed is run AT equilibrium (assumed value)
    X_overall        >= 0.85
    L_i              >= L_min    minimum bed depth (ASSUMED engineering limit; sensitivity: 0.2/0.3/0.5 m)

CLI:  python optimize_practical.py <eta_mode: simplified|rigorous> <L_min> <seed> [tag] [T_in,max (C), default 480]

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np, os, sys, time
HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "reactor"))
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from reactor_model_rig import simulate_rig

T_MAX, DP_MAX, PHI_MAX, X_MIN = 630.0, 15e3, 0.95, 0.85
L_MAX, TIN_MIN, TIN_MAX = 3.0, 390.0, 480.0


class Practical(Problem):
    def __init__(self, eta_mode, L_min, n_step=80, tin_max=TIN_MAX):
        super().__init__(n_var=8, n_obj=2, n_ieq_constr=4,
                         xl=np.array([TIN_MIN] * 4 + [L_min] * 4), xu=np.array([tin_max] * 4 + [L_MAX] * 4))
        self.mode, self.n_step = eta_mode, n_step

    def _evaluate(self, x, out, *a, **k):
        r = simulate_rig(x, self.mode, n_step=self.n_step)
        out["F"] = np.column_stack([1 - r["X"], r["W"] / 1000.0])
        out["G"] = np.column_stack([r["Tmax"] - T_MAX, r["dP"] - DP_MAX,
                                    r["phi_out"].max(axis=1) - PHI_MAX, X_MIN - r["X"]])


def run(eta_mode, L_min, seed, pop=120, gens=150, tag=None, tin_max=TIN_MAX):
    t0 = time.time()
    res = minimize(Practical(eta_mode, L_min, tin_max=tin_max), NSGA2(pop_size=pop), ("n_gen", gens), seed=seed, verbose=False)
    X = res.X
    fine = simulate_rig(X, eta_mode, n_step=600)
    ok = (fine["Tmax"] <= T_MAX + 0.5) & (fine["phi_out"].max(axis=1) <= PHI_MAX + 0.005) & (fine["dP"] <= DP_MAX)
    print(f"[{eta_mode}, Lmin={L_min}, seed={seed}] {len(X)} Pareto pts ({ok.sum()} feasible on fine re-evaluation), "
          f"{time.time()-t0:.0f}s, X range {fine['X'].min():.4f}-{fine['X'].max():.4f}")
    name = tag or f"practical_{eta_mode}_L{L_min}_s{seed}"
    np.savez(os.path.join(HERE, name + ".npz"), X=X, Xc=fine["X"], W=fine["W"], dP=fine["dP"], Tmax=fine["Tmax"],
             phi_out=fine["phi_out"], power_W=fine["power_W"], eta_avg=fine["eta_avg"], feasible=ok)


if __name__ == "__main__":
    mode, Lmin, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    run(mode, Lmin, seed, tag=sys.argv[4] if len(sys.argv) > 4 else None,
        tin_max=float(sys.argv[5]) if len(sys.argv) > 5 else TIN_MAX)
