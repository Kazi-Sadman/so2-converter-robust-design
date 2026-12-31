"""
kinetics/fit_kinetics.py

Refits the Hougen-Watson-type rate law (paper Eq. 7) against the 104 usable Doering et al.
(1988) laboratory rate measurements [ref 5] by non-linear least squares in log-rate space
(paper Eq. 20):

    Eq. (20)   minimise  sum_i [ ln r_pred(theta; T_i,p_i) - ln r_exp,i ]^2

The one data point whose reported (T, X) lies beyond this model's equilibrium line
(phi >= 1) is excluded, since it cannot correspond to a forward reaction rate under this
kinetic form.

Reproduces Table II (RMS log-error, "typical factor error" = exp(RMS log-error)) and the
right-hand panel of Fig. 2.

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np
from scipy.optimize import least_squares
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from doering_data import T, P, ys, yo, X, r_exp          # noqa: E402
from kinetics_models import partial_pressures, equilibrium_constant, rate_hougen_watson  # noqa: E402


def usable_points():
    pS2, pO2, pS3 = partial_pressures(ys, yo, X, P)
    Kp = equilibrium_constant(T)
    phi = pS3 / (Kp * pS2 * np.sqrt(pO2))
    return np.where(phi < 1.0)[0], pS2, pO2, pS3


def fit(idx, pS2, pO2, pS3, theta0):
    def residual(theta):
        r = np.maximum(rate_hougen_watson(theta, T[idx], pS2[idx], pO2[idx], pS3[idx]), 1e-30)
        return np.log(r) - np.log(r_exp[idx])
    sol = least_squares(residual, theta0, method="lm", max_nfev=20000)
    sse = float(np.sum(sol.fun ** 2))
    return sol.x, sse


def main():
    idx, pS2, pO2, pS3 = usable_points()
    n = len(idx)
    best = None
    for lnA0 in (-10, -5, 0, 5, 10, 15):           # multi-start to avoid local minima
        theta0 = [lnA0, 15000.0, 0.0]
        theta, sse = fit(idx, pS2, pO2, pS3, theta0)
        if best is None or sse < best[1]:
            best = (theta, sse)
    theta, sse = best
    rms = float(np.sqrt(sse / n))
    print(f"n = {n} points used (of {len(T)})")
    print(f"theta (best fit) = {np.round(theta, 4)}")
    print(f"  k = exp({theta[0]:.3f} - {theta[1]:.1f}/T)   [Ea = {theta[1]*8.314/1000:.1f} kJ/mol]")
    print(f"  K = exp({theta[2]:.3f}) = {np.exp(theta[2]):.3f} atm^-1")
    print(f"RMS log-error = {rms:.3f}  (typical factor error = {np.exp(rms):.2f}x)")
    np.save(os.path.join(os.path.dirname(__file__), "hw_theta_bestfit.npy"), theta)
    return theta, rms


if __name__ == "__main__":
    main()
