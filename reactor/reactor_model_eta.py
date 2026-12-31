"""
reactor/reactor_model_eta.py

As reactor_model.py, but with the internal-diffusion effectiveness factor of
effectiveness_factor.py applied to the INTRINSIC (Doering-refitted) kinetics at every
integration step (paper Section III-C). Used for the "with eta" deterministic
optimisation (optimization/optimize_deterministic.py, Table III, Fig. 4).

Effective rate = eta(T, C_SO2, rho_bulk) * r_intrinsic(T, p)

IMPORTANT: eta is applied to the intrinsic (laboratory-fitted) kinetics only, never to
the plant-fitted (apparent) kinetics of kinetics/kiss2010_kinetics.py -- see the
docstring of that module and kinetics/validate_effectiveness_factor.py for why combining
the two double-counts internal diffusion resistance.

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kinetics"))
from reactor_model import CP, MW, DH_R, FEED, SO2_0, adiabatic_temperature, ergun_pressure_drop  # noqa: E402
from effectiveness_factor import effectiveness_factor            # noqa: E402
from kinetics_models import rate_hougen_watson                    # noqa: E402

_THETA = np.load(os.path.join(os.path.dirname(__file__), "..", "kinetics", "hw_theta_bestfit.npy"))


def rate_intrinsic(Tk, pS2, pO2, pS3):
    """Intrinsic (lab-fitted) rate, Eq. (7)-(8), evaluated at the refitted best-fit theta."""
    return rate_hougen_watson(_THETA, Tk, pS2, pO2, pS3)


def simulate_eta(X, P=1.184, D=3.0, rho_bulk=600.0, n_step=80, absorb_fraction=0.99, eta_scale=1.0):
    """Same signature/return structure as reactor_model.simulate(), with eta applied."""
    X = np.atleast_2d(X)
    N = X.shape[0]
    A = np.pi * D ** 2 / 4
    n = {k: np.full(N, v) for k, v in FEED.items()}
    Tmax = np.zeros(N)
    dP = np.zeros(N)
    W = A * rho_bulk * X[:, 4:8].sum(axis=1)
    eta_min = np.ones(N)
    eta_num = np.zeros(N)
    eta_den = np.zeros(N)
    beds = []
    for i in range(4):
        Tin, L = X[:, i], X[:, 4 + i]
        h = L / n_step
        n0 = dict(n)

        def rhs(xi):
            T, nn = adiabatic_temperature(n0, Tin, xi)
            tot = sum(nn.values())
            pS2 = np.maximum(P * nn["SO2"] / tot, 1e-9)
            pO2 = P * nn["O2"] / tot
            pS3 = P * nn["SO3"] / tot
            Tk = T + 273.15
            r = rate_intrinsic(Tk, pS2, pO2, pS3)
            C_SO2 = pS2 * 101325.0 / (8.314 * Tk)
            eta, _ = effectiveness_factor(r, C_SO2, Tk, P, rho_bulk)
            eta = eta * eta_scale      # eta_scale=1.0 -> unchanged; <1 used for bounding studies
            return A * rho_bulk * eta * r, eta

        xi = np.zeros(N)
        xi_cap = np.minimum(n0["SO2"], 2 * n0["O2"]) * 0.9999
        for _ in range(n_step):
            k1, e1 = rhs(xi)
            k2, _ = rhs(np.minimum(xi + 0.5 * h * k1, xi_cap))
            k3, _ = rhs(np.minimum(xi + 0.5 * h * k2, xi_cap))
            k4, _ = rhs(np.minimum(xi + h * k3, xi_cap))
            xi = np.minimum(xi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), xi_cap)
            eta_min = np.minimum(eta_min, e1)
            eta_num += e1 * h
            eta_den += h
        Tout, n = adiabatic_temperature(n0, Tin, xi)
        Tmax = np.maximum(Tmax, Tout)
        dP += ergun_pressure_drop(n0, 0.5 * (Tin + Tout), P, D, L)
        beds.append(dict(Tin=Tin, Tout=Tout, X=1 - n["SO2"] / SO2_0))
        if i == 2:
            n["SO3"] = n["SO3"] * (1 - absorb_fraction)
    X_overall = 1 - n["SO2"] / SO2_0
    eta_avg = eta_num / np.maximum(eta_den, 1e-12)
    return dict(X=X_overall, W=W, dP=dP, Tmax=Tmax, beds=beds, eta_min=eta_min, eta_avg=eta_avg)
