"""optimization/design_library.py -- fixed reference designs used by the analysis scripts (read from the optimisation results).
Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic)."""
import numpy as np, os
HERE = os.path.dirname(__file__)
BASELINE = np.array([420, 438, 438, 420, 0.423, 0.714, 1.202, 0.336])     # corrected report design, 11.35 t


def _pick(tag, target=0.98, feasible=True):
    z = np.load(os.path.join(HERE, tag + ".npz")); m = z["Xc"] >= target
    if feasible and "feasible" in z.files: m &= z["feasible"]
    return z["X"][np.where(m)[0][np.argmin(z["W"][m])]]


def table4_optimum(target=0.98):
    """Deterministic optimum with the simplified eta, original bounds (L>=0.05 m, Tmax<=650 C), X >= target."""
    return _pick("pareto_deterministic_eta", target, feasible=False)


def practical_optimum(tin_max=480, target=0.98):
    return _pick("practical_rigorous_L0.3_s1" if tin_max == 480 else "practical_rigorous_L0.3_Tin450_s1", target)
