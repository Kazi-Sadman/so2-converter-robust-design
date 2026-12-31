"""
optimization/optimize_robust.py

Robust (worst-case-over-kinetic-uncertainty) multi-objective optimisation. Because the
refitted intrinsic kinetics (kinetics/fit_kinetics.py) carries appreciable parameter
uncertainty (Table II), this module maximises the WORST-CASE overall conversion across
three bootstrap kinetic-parameter sets (slow / best-fit / fast, from
kinetics/bootstrap_kinetics.py) rather than optimising against a single point estimate.
Reproduces Table IV and Fig. 5 of the paper.

    Eq. (19)  F_robust(x) = [ 1 - min_{k in {slow,best,fast}} X_k(x),  W_catalyst(x) ]
              subject to:  T_max,k(x) <= 630 C   for all k
                            dP_k(x)    <= 10 kPa   for all k
                            min_k X_k(x) >= 0.90

Note: this module uses the vectorised reactor/reactor_model.py (intrinsic kinetics only,
NO effectiveness factor) so that the two sources of model uncertainty examined in the
paper -- kinetic-parameter uncertainty (this module) and internal mass-transfer
resistance (optimize_deterministic.py) -- are isolated from each other, as discussed in
paper Section IV-D.

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reactor"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kinetics"))
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from reactor_model import simulate            # noqa: E402
from kinetics_models import rate_hougen_watson  # noqa: E402

T_MAX, DP_MAX = 630.0, 10e3
L_MIN, L_MAX, TIN_MAX = 0.20, 3.0, 480.0

KIN_SETS_PATH = os.path.join(os.path.dirname(__file__), "..", "kinetics", "hw_theta_sets.npy")
KIN_SETS = np.load(KIN_SETS_PATH, allow_pickle=True).item()
KIN_LIST = [KIN_SETS["low"], KIN_SETS["best"], KIN_SETS["high"]]


def _rate_fn(Tk, pS2, pO2, pS3, theta):
    return rate_hougen_watson(theta, Tk, pS2, pO2, pS3)


class RobustConverter(Problem):
    def __init__(self, n_step=100):
        super().__init__(
            n_var=8, n_obj=2, n_ieq_constr=1 + 2 * len(KIN_LIST),
            xl=np.array([390, 390, 390, 390, L_MIN, L_MIN, L_MIN, L_MIN]),
            xu=np.array([TIN_MAX] * 4 + [L_MAX] * 4),
        )
        self.n_step = n_step

    def _evaluate(self, x, out, *args, **kwargs):
        Xs, G = [], []
        for theta in KIN_LIST:
            r = simulate(x, _rate_fn, n_step=self.n_step, kin=theta)
            Xs.append(r["X"])
            G += [r["Tmax"] - T_MAX, r["dP"] - DP_MAX]
        Xs = np.column_stack(Xs)
        X_worst = Xs.min(axis=1)
        W = simulate(x, _rate_fn, n_step=self.n_step, kin=KIN_LIST[1])["W"]
        out["F"] = np.column_stack([1 - X_worst, W / 1000.0])
        out["G"] = np.column_stack(G + [0.90 - X_worst])


def run(pop=140, gens=180, seed=1):
    t0 = time.time()
    res = minimize(RobustConverter(), NSGA2(pop_size=pop), ("n_gen", gens), seed=seed, verbose=False)
    X = res.X
    Xs = np.column_stack([simulate(X, _rate_fn, n_step=1500, kin=th)["X"] for th in KIN_LIST])
    X_worst = Xs.min(axis=1)
    W = simulate(X, _rate_fn, n_step=1500, kin=KIN_LIST[1])["W"]
    print(f"Robust Pareto set size = {len(X)}, wall time = {time.time()-t0:.0f} s, "
          f"worst-case X range {X_worst.min():.4f}-{X_worst.max():.4f}")
    out = dict(X=X, Xworst=X_worst, Xlow=Xs[:, 0], Xbest=Xs[:, 1], Xhigh=Xs[:, 2], W=W)
    np.savez(os.path.join(os.path.dirname(__file__), "pareto_robust.npz"), **out)
    return out


if __name__ == "__main__":
    run()
