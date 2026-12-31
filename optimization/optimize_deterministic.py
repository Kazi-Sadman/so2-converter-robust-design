"""
optimization/optimize_deterministic.py

Deterministic multi-objective (NSGA-II) optimisation of the converter's four bed inlet
temperatures and four bed lengths, with the internal-diffusion effectiveness factor
applied to the intrinsic kinetics (reactor/reactor_model_eta.py). Reproduces Table III
and Fig. 4 of the paper.

    Eq. (18)  F(x) = [ 1 - X_overall(x),  W_catalyst(x) ]            objectives (minimise)
              x = [T1..T4 (C), L1..L4 (m)]
              subject to:  T_max(x) <= 650 C
                            dP(x)    <= 15 kPa
                            X_overall(x) >= 0.85

Solved with NSGA-II [ref. 8], as implemented in the pymoo library [ref. 9].

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reactor"))
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from reactor_model_eta import simulate_eta          # noqa: E402

T_MAX, DP_MAX, X_MIN = 650.0, 15e3, 0.85
L_MIN, L_MAX, TIN_MAX = 0.05, 4.0, 480.0


class ConverterEta(Problem):
    def __init__(self, n_step=80):
        super().__init__(
            n_var=8, n_obj=2, n_ieq_constr=3,
            xl=np.array([390, 390, 390, 390, L_MIN, L_MIN, L_MIN, L_MIN]),
            xu=np.array([TIN_MAX] * 4 + [L_MAX] * 4),
        )
        self.n_step = n_step

    def _evaluate(self, x, out, *args, **kwargs):
        r = simulate_eta(x, n_step=self.n_step)
        out["F"] = np.column_stack([1 - r["X"], r["W"] / 1000.0])
        out["G"] = np.column_stack([r["Tmax"] - T_MAX, r["dP"] - DP_MAX, X_MIN - r["X"]])


def run(pop=100, gens=100, seed=1):
    t0 = time.time()
    res = minimize(ConverterEta(), NSGA2(pop_size=pop), ("n_gen", gens), seed=seed, verbose=False)
    X = res.X
    fine = simulate_eta(X, n_step=1200)      # re-evaluate the Pareto set at high accuracy
    print(f"Pareto set size = {len(X)}, wall time = {time.time()-t0:.0f} s")
    out = dict(X=X, Xc=fine["X"], W=fine["W"], dP=fine["dP"], Tmax=fine["Tmax"],
               eta_avg=fine["eta_avg"], eta_min=fine["eta_min"])
    np.savez(os.path.join(os.path.dirname(__file__), "pareto_deterministic_eta.npz"), **out)
    return out


if __name__ == "__main__":
    run()
