"""
kinetics/bootstrap_kinetics.py

Quantifies parameter uncertainty in the refitted Hougen-Watson kinetics (fit_kinetics.py)
by non-parametric bootstrap resampling of the 104 usable data points, and extracts the
"slow" (10th percentile), "best-fit" (point estimate), and "fast" (90th percentile) kinetic
parameter sets used throughout the robust optimisation (paper Section III-D, Eq. 19).

300 bootstrap replicates; each replicate re-fits Eq. (20) on a resample-with-replacement
of the same size as the original data set.

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from fit_kinetics import usable_points, fit                     # noqa: E402
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "..", "data"))
from doering_data import T, P, ys, yo, X, r_exp                  # noqa: E402
from kinetics_models import partial_pressures                     # noqa: E402

N_BOOT = 300
SCORE_PERCENTILES = (10, 50, 90)     # -> "slow", "best-fit"-like, "fast" activity sets


def run(seed=7):
    idx, pS2, pO2, pS3 = usable_points()
    n = len(idx)
    theta_best = np.load(os.path.join(os.path.dirname(__file__), "hw_theta_bestfit.npy"))

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(N_BOOT):
        sample = rng.choice(idx, size=n, replace=True)
        try:
            theta, _ = fit(sample, pS2, pO2, pS3, list(theta_best))
            if np.all(np.isfinite(theta)) and abs(theta[2]) < 8:
                boots.append(theta)
        except Exception:
            continue
    boots = np.array(boots)
    print(f"{len(boots)} successful bootstrap fits (of {N_BOOT} attempts)")

    # Rank replicates by mean predicted log-rate over a set of representative industrial
    # operating points (T, X), then take the requested percentiles as "slow"/"best"/"fast".
    ref_points = [(430, 0.01), (480, 0.20), (550, 0.45), (600, 0.62), (450, 0.85), (430, 0.95)]

    def mean_log_rate(theta):
        from kinetics_models import rate_hougen_watson
        vals = []
        for Tc, Xc in ref_points:
            a, b, c = partial_pressures(10.44, 10.56, Xc * 100, 1.184)
            vals.append(rate_hougen_watson(theta, Tc + 273.15, a, b, c))
        return np.mean(np.log(vals))

    scores = np.array([mean_log_rate(th) for th in boots])
    order = np.argsort(scores)
    sets = {}
    for label, pct in zip(("low", "best", "high"), SCORE_PERCENTILES):
        i = order[int(pct / 100 * (len(order) - 1))]
        sets[label] = boots[i]
    sets["best"] = theta_best     # use the point-estimate fit itself as "best", not a bootstrap draw

    out_path = os.path.join(os.path.dirname(__file__), "hw_theta_sets.npy")
    np.save(out_path, sets, allow_pickle=True)
    for k, v in sets.items():
        print(f"  {k:5s}: theta = {np.round(v, 4)}")
    return sets


if __name__ == "__main__":
    run()
