"""
sensitivity/nsga2_convergence.py

NSGA-II convergence and reproducibility analysis for the deterministic optimisation of
Eq. (18) (optimization/optimize_deterministic.py).

(a) Convergence: for a single representative run, tracks the hypervolume indicator [ref]
    of the population's non-dominated front after every generation, using a fixed
    reference point (F = [1-0.80, 25.0 t], i.e. 80% conversion / 25 t catalyst, chosen to
    dominate every point ever produced during the search) to show the search has
    plateaued well before the 100-generation budget used for the paper's results.

(b) Reproducibility: re-solves the full 100-generation problem from 5 different random
    seeds and compares the resulting Pareto fronts, both visually and by the spread in
    catalyst mass needed to reach fixed conversion targets (0.96, 0.98, 0.99) across
    seeds.

Hypervolume indicator: pymoo.indicators.hv.HV (reference: The hypervolume indicator
measures the volume of objective space dominated by a Pareto front relative to a fixed
reference point; larger is better; see N. Beume, C. M. Fonseca, M. Lopez-Ibanez,
L. Paquete and J. Vahrenhold, "On the complexity of computing the hypervolume
indicator," IEEE Trans. Evol. Comput., vol. 13, no. 5, pp. 1075-1082, 2009.)

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reactor"))
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.indicators.hv import HV
from reactor_model_eta import simulate_eta

T_MAX, DP_MAX, X_MIN = 650.0, 15e3, 0.85
L_MIN, L_MAX, TIN_MAX = 0.05, 4.0, 480.0
REF_POINT = np.array([1 - 0.80, 25.0])     # dominates every F ever produced


class ConverterEta(Problem):
    def __init__(self, n_step=80):
        super().__init__(n_var=8, n_obj=2, n_ieq_constr=3,
                          xl=np.array([390, 390, 390, 390, L_MIN, L_MIN, L_MIN, L_MIN]),
                          xu=np.array([TIN_MAX] * 4 + [L_MAX] * 4))
        self.n_step = n_step

    def _evaluate(self, x, out, *args, **kwargs):
        r = simulate_eta(x, n_step=self.n_step)
        out["F"] = np.column_stack([1 - r["X"], r["W"] / 1000.0])
        out["G"] = np.column_stack([r["Tmax"] - T_MAX, r["dP"] - DP_MAX, X_MIN - r["X"]])


def run_with_history(seed, pop=100, gens=100):
    res = minimize(ConverterEta(), NSGA2(pop_size=pop), ("n_gen", gens),
                    seed=seed, save_history=True, verbose=False)
    hv_ind = HV(ref_point=REF_POINT)
    hv_per_gen = []
    for algo in res.history:
        F = algo.opt.get("F")
        feas = F[np.all(F <= REF_POINT, axis=1)] if F is not None and len(F) else np.empty((0, 2))
        hv_per_gen.append(hv_ind(feas) if len(feas) else 0.0)
    return res, np.array(hv_per_gen)


def convergence_study(seed=1, pop=100, gens=100):
    t0 = time.time()
    res, hv_per_gen = run_with_history(seed, pop, gens)
    print(f"Convergence run (seed={seed}): {time.time()-t0:.0f}s, "
          f"final HV={hv_per_gen[-1]:.4f}, HV at gen 50={hv_per_gen[49]:.4f} "
          f"({100*hv_per_gen[49]/hv_per_gen[-1]:.1f}% of final)")
    np.savez(os.path.join(os.path.dirname(__file__), "nsga2_convergence.npz"),
              hv_per_gen=hv_per_gen)
    return hv_per_gen


def reproducibility_study(seeds=(1, 2, 3, 4, 5), pop=100, gens=100):
    fronts = {}
    for s in seeds:
        t0 = time.time()
        res = minimize(ConverterEta(), NSGA2(pop_size=pop), ("n_gen", gens), seed=s, verbose=False)
        fine = simulate_eta(res.X, n_step=1200)
        fronts[s] = dict(X=res.X, Xc=fine["X"], W=fine["W"])
        print(f"seed={s}: {time.time()-t0:.0f}s, Pareto size={len(res.X)}, "
              f"X range {fine['X'].min():.4f}-{fine['X'].max():.4f}")
    np.savez(os.path.join(os.path.dirname(__file__), "nsga2_reproducibility.npz"),
             **{f"X_s{s}": fronts[s]["X"] for s in seeds},
             **{f"Xc_s{s}": fronts[s]["Xc"] for s in seeds},
             **{f"W_s{s}": fronts[s]["W"] for s in seeds})
    # spread in catalyst mass needed to reach fixed conversion targets, across seeds
    print("\nCatalyst mass (t) needed to reach target X, across 5 seeds:")
    for target in (0.96, 0.98, 0.99):
        masses = []
        for s in seeds:
            Xc, W = fronts[s]["Xc"], fronts[s]["W"] / 1000
            m = Xc >= target
            masses.append(W[m].min() if m.any() else np.nan)
        masses = np.array(masses)
        print(f"  X>={target}: {np.round(masses,2)}  "
              f"(mean={np.nanmean(masses):.2f}, std={np.nanstd(masses):.3f}, "
              f"range={np.nanmax(masses)-np.nanmin(masses):.3f} t)")
    return fronts


if __name__ == "__main__":
    convergence_study()
    reproducibility_study()
