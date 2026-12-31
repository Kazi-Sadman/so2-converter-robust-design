"""
reactor/reactor_model_rig.py

Reactor model (same equations as reactor_model_eta.py) with a selectable effectiveness factor
and the additional outputs needed for the practical-constraint optimisation of Section IV-K:

  eta_mode = "simplified"  : eta of Eqs. (11)-(15)
  eta_mode = "rigorous"    : eta_rigorous = f(phi_T, phi_eq, T) * eta_simplified, with f the
                              Stefan-Maxwell/simplified ratio surrogate (surrogate/build_surrogate.py)
  eta_mode = "direct"      : Stefan-Maxwell BVP solved at EVERY integration step (slow; used only
                              to validate the surrogate end-to-end, surrogate/validate_in_reactor.py)

Extra outputs: per-bed outlet approach to equilibrium phi_out (Eq. 6; a design margin), bed-wise
and total pressure drop, and the compressor/blower shaft power needed to overcome the converter
bed pressure drop  P_blower = sum_i dP_i * Q_i / eta_blower  (Q_i: volumetric flow at the bed mean
temperature; eta_blower = 0.70 ASSUMED). Only bed pressure drop is counted (heat exchangers,
ducting and absorbers are not modelled), so this is a lower bound on the plant's blower power.

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np, os, sys
HERE = os.path.dirname(__file__)
for sub in ("reactor", "kinetics", "surrogate", "maxwell_stefan"):
    sys.path.insert(0, os.path.join(HERE, "..", sub))
from reactor_model import FEED, SO2_0, adiabatic_temperature, ergun_pressure_drop
from effectiveness_factor import effectiveness_factor
from kinetics_models import rate_hougen_watson, equilibrium_constant

_THETA = np.load(os.path.join(HERE, "..", "kinetics", "hw_theta_bestfit.npy"))
ETA_BLOWER = 0.70


def _ratio_fn():
    from build_surrogate import make_ratio_fn
    return make_ratio_fn()


def simulate_rig(X, eta_mode="simplified", P=1.184, D=3.0, rho_bulk=600.0, n_step=80,
                 absorb_fraction=0.99, eta_scale=1.0):
    X = np.atleast_2d(X); N = X.shape[0]
    A = np.pi * D ** 2 / 4
    ratio_fn = _ratio_fn() if eta_mode == "rigorous" else None
    if eta_mode == "direct":
        from ms_pellet_model import solve_pellet
    n = {k: np.full(N, v) for k, v in FEED.items()}
    Tmax = np.zeros(N); dP = np.zeros(N); power = np.zeros(N)
    W = A * rho_bulk * X[:, 4:8].sum(axis=1)
    eta_num = np.zeros(N); eta_den = np.zeros(N)
    phi_out = np.zeros((N, 4)); beds = []
    for i in range(4):
        Tin, L = X[:, i], X[:, 4 + i]; h = L / n_step; n0 = dict(n)

        def rhs(xi):
            T, nn = adiabatic_temperature(n0, Tin, xi)
            tot = sum(nn.values())
            pS2 = np.maximum(P * nn["SO2"] / tot, 1e-9); pO2 = P * nn["O2"] / tot; pS3 = P * nn["SO3"] / tot
            Tk = T + 273.15
            r = rate_hougen_watson(_THETA, Tk, pS2, pO2, pS3)
            C = pS2 * 101325.0 / (8.314 * Tk)
            e_s, phiT = effectiveness_factor(r, C, Tk, P, rho_bulk)
            if eta_mode == "simplified":
                eta = e_s
            elif eta_mode == "rigorous":
                phi_eq = pS3 / (equilibrium_constant(Tk) * pS2 * np.sqrt(np.maximum(pO2, 1e-12)))
                eta = e_s * ratio_fn(phiT, np.minimum(phi_eq, 0.97), Tk)
            else:  # direct BVP at every point
                eta = np.empty_like(e_s)
                for j in range(len(eta)):
                    xb = dict(SO2=pS2[j] / P, O2=pO2[j] / P, SO3=pS3[j] / P); xb["N2"] = 1 - xb["SO2"] - xb["O2"] - xb["SO3"]
                    out = solve_pellet(Tk[j], P, xb, rho_bulk)
                    eta[j] = out["eta_rigorous"] if (out["success"] and np.isfinite(out["eta_rigorous"]) and r[j] > 0) else e_s[j]
            eta = eta * eta_scale
            return A * rho_bulk * eta * r, eta

        xi = np.zeros(N); xcap = np.minimum(n0["SO2"], 2 * n0["O2"]) * 0.9999
        for _ in range(n_step):
            k1, e1 = rhs(xi); k2, _ = rhs(np.minimum(xi + 0.5 * h * k1, xcap))
            k3, _ = rhs(np.minimum(xi + 0.5 * h * k2, xcap)); k4, _ = rhs(np.minimum(xi + h * k3, xcap))
            xi = np.minimum(xi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), xcap)
            eta_num += e1 * h; eta_den += h
        Tout, n_out = adiabatic_temperature(n0, Tin, xi)
        Tk_out = Tout + 273.15; tot = sum(n_out.values())
        pS2o = np.maximum(P * n_out["SO2"] / tot, 1e-9); pO2o = P * n_out["O2"] / tot; pS3o = P * n_out["SO3"] / tot
        phi_out[:, i] = pS3o / (equilibrium_constant(Tk_out) * pS2o * np.sqrt(np.maximum(pO2o, 1e-12)))
        Tmax = np.maximum(Tmax, Tout)
        dPi = ergun_pressure_drop(n0, 0.5 * (Tin + Tout), P, D, L); dP += dPi
        n_in_tot = sum(n0.values())
        Q = n_in_tot * 8.314 * (0.5 * (Tin + Tout) + 273.15) / (P * 101325.0)   # m3/s
        power += dPi * Q / ETA_BLOWER
        beds.append(dict(Tin=Tin, Tout=Tout, X=1 - n_out["SO2"] / SO2_0, dP=dPi))
        n = n_out
        if i == 2:
            n["SO3"] = n["SO3"] * (1 - absorb_fraction)
    return dict(X=1 - n["SO2"] / SO2_0, W=W, dP=dP, Tmax=Tmax, phi_out=phi_out, power_W=power,
                beds=beds, eta_avg=eta_num / np.maximum(eta_den, 1e-12))
