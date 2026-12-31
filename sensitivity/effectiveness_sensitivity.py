"""
sensitivity/effectiveness_sensitivity.py

One-at-a-time (OAT) local sensitivity analysis of the internal-diffusion effectiveness
factor (Eqs. 11-15) to its five physical input parameters: pellet porosity (eps_p),
tortuosity (tau), ring outer/inner diameter and height (-> characteristic length L_c via
Eq. 13), and bed void fraction (eps_bed, -> apparent pellet density). Each parameter is
perturbed +/-20% from its literature base value (Gomez-Garcia et al. [ref 8]) with all
others held fixed, and the resulting change in eta is evaluated at six representative
bed operating points (same points used in Table III of the paper).

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reactor"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kinetics"))
import effectiveness_factor as ef
from kinetics_models import partial_pressures, rate_hougen_watson

THETA = np.load(os.path.join(os.path.dirname(__file__), "..", "kinetics", "hw_theta_bestfit.npy"))
RHO_B = 600.0
POINTS = [(420, 0.01), (480, 0.20), (550, 0.45), (600, 0.62), (450, 0.85), (430, 0.95)]

BASE = dict(eps_p=ef.EPS_P, tau=ef.TAU, OD=ef.OD, ID_=ef.ID_, H=ef.H, eps_bed=ef.EPS_BED)


def eta_profile(eps_p, tau, OD, ID_, H, eps_bed):
    Vp = np.pi / 4 * (OD ** 2 - ID_ ** 2) * H
    Ap = np.pi * OD * H + np.pi * ID_ * H + 2 * (np.pi / 4 * (OD ** 2 - ID_ ** 2))
    Lc = Vp / Ap
    etas = []
    for Tc, Xc in POINTS:
        Tk = Tc + 273.15
        a, b, c = partial_pressures(10.44, 10.56, Xc * 100, 1.184)
        r = rate_hougen_watson(THETA, Tk, a, b, c)
        C_SO2 = a * 101325.0 / (8.314 * Tk)
        Dm = ef.D_REF * (Tk / ef.T_REF) ** 1.75 / 1.184
        Deff = (eps_p / tau) * Dm
        rho_p = RHO_B / (1 - eps_bed)
        kv = abs(r) * rho_p / max(C_SO2, 1e-6)
        phi_T = max(Lc * np.sqrt(kv / Deff), 1e-6)
        etas.append(np.tanh(phi_T) / phi_T)
    return np.array(etas)


def main():
    eta_base = eta_profile(**BASE)
    eta_base_avg = eta_base.mean()
    print(f"Base case: avg eta = {eta_base_avg:.4f}  (per-point: {np.round(eta_base,3)})\n")
    print(f"{'Parameter':12s} {'-20%':>10s} {'base':>10s} {'+20%':>10s} {'sensitivity*':>14s}")
    rows = []
    for name in BASE:
        lo = dict(BASE); hi = dict(BASE)
        lo[name] = BASE[name] * 0.8
        hi[name] = BASE[name] * 1.2
        eta_lo = eta_profile(**lo).mean()
        eta_hi = eta_profile(**hi).mean()
        # normalized (elasticity) sensitivity: %change in eta / %change in parameter
        elasticity = ((eta_hi - eta_lo) / eta_base_avg) / 0.4
        rows.append((name, eta_lo, eta_base_avg, eta_hi, elasticity))
        print(f"{name:12s} {eta_lo:10.4f} {eta_base_avg:10.4f} {eta_hi:10.4f} {elasticity:14.3f}")
    print("\n* elasticity = (relative change in avg eta) / (relative change in parameter); "
          "e.g. +1.0 means eta scales linearly with the parameter, -1.0 inversely so.")
    np.save(os.path.join(os.path.dirname(__file__), "eta_sensitivity_results.npy"),
            dict(rows=rows, eta_base=eta_base), allow_pickle=True)
    return rows


if __name__ == "__main__":
    main()
