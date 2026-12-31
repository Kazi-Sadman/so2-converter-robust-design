"""sensitivity/nsga2_chunked.py -- runs the convergence study and/or individual reproducibility seeds of
nsga2_convergence.py in separate invocations (each saved to its own file), then merges them.
Usage: python nsga2_chunked.py conv | seed <n> | merge"""
import numpy as np, os, sys
HERE = os.path.dirname(__file__)
import nsga2_convergence as nc
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from reactor_model_eta import simulate_eta
mode = sys.argv[1]
if mode == "conv":
    hv = nc.convergence_study(seed=1)
elif mode == "seed":
    s = int(sys.argv[2])
    res = minimize(nc.ConverterEta(), NSGA2(pop_size=100), ("n_gen", 100), seed=s, verbose=False)
    fine = simulate_eta(res.X, n_step=1200)
    np.savez(os.path.join(HERE, f"nsga2_seed{s}.npz"), X=res.X, Xc=fine["X"], W=fine["W"]); print("seed", s, "done")
elif mode == "merge":
    out = {}
    for s in (1, 2, 3, 4, 5):
        d = np.load(os.path.join(HERE, f"nsga2_seed{s}.npz")); out[f"X_s{s}"], out[f"Xc_s{s}"], out[f"W_s{s}"] = d["X"], d["Xc"], d["W"]
    np.savez(os.path.join(HERE, "nsga2_reproducibility.npz"), **out)
    print("Catalyst mass (t) to reach target X, 5 seeds:")
    for t in (0.96, 0.98, 0.99):
        m = [out[f"W_s{s}"][out[f"Xc_s{s}"] >= t].min() / 1000 for s in (1, 2, 3, 4, 5)]
        print(f"  X>={t}: {np.round(m, 2)} mean={np.mean(m):.2f} std={np.std(m):.3f} range={np.ptp(m):.3f}")
