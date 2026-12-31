"""
reactor/reactor_model_reference.py

Scalar, adaptive-step (SciPy LSODA + Brent root-finding) implementation of the same
governing equations as reactor_model.py (Eqs. 1-4, 10), used as an independent numerical
cross-check of the vectorised RK4 model, and to derive the "corrected baseline design"
of paper Section IV-A / Table I / Fig. 1.

This module reproduces, bed by bed, the original report's own bed inlet temperatures
(420/438/438/420 C) but integrates the mass and energy balances self-consistently (unlike
the original hand calculation, which produced the inconsistencies listed in Table I),
stopping each of beds 1-3 at 95% of the local adiabatic-equilibrium conversion and sizing
bed 4 to reach the 98% overall-conversion design target.

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kinetics"))
from kinetics_models import rate_calderbank          # noqa: E402  (original-report kinetics, Eq. 9)

R_CAL = 1.987
DH_R = -98.28
CP = {
    "N2":  (29.00e-3, 0.2199e-5,  0.5723e-8, -2.871e-12),
    "O2":  (29.10e-3, 1.158e-5,  -0.6076e-8,  1.311e-12),
    "SO2": (38.91e-3, 3.904e-5,  -3.104e-8,   8.606e-12),
    "SO3": (48.50e-3, 9.188e-5,  -8.540e-8,  32.40e-12),
}
kmolh = 1000.0 / 3600.0
FEED = dict(SO2=63.74 * kmolh, O2=64.49 * kmolh, N2=482.38 * kmolh, SO3=0.0)
SO2_0 = FEED["SO2"]
P_FEED = 1.184
D_REACTOR = 3.0
RHO_B = 600.0


def H(sp, Tc):
    a, b, c, d = CP[sp]
    return a * (Tc - 25) + b / 2 * (Tc ** 2 - 625) + c / 3 * (Tc ** 3 - 25 ** 3) + d / 4 * (Tc ** 4 - 25 ** 4)


def flows(n0, xi):
    return {"SO2": n0["SO2"] - xi, "O2": n0["O2"] - 0.5 * xi, "SO3": n0["SO3"] + xi, "N2": n0["N2"]}


def T_adiabatic(n0, Tin_C, xi):
    """Eq. (3), solved exactly (to solver tolerance) via Brent's method."""
    h_in = sum(n0[k] * H(k, Tin_C) for k in n0)
    def g(Tc):
        n = flows(n0, xi)
        return sum(n[k] * H(k, Tc) for k in n) + xi * DH_R - h_in
    return brentq(g, Tin_C - 100, Tin_C + 800)


def rate(n, Tc, P_atm):
    """Eq. (9) wrapper matching this module's local dict-based state representation."""
    Tk = Tc + 273.15
    tot = sum(n.values())
    pS2 = max(P_atm * n["SO2"] / tot, 1e-12)
    pO2 = P_atm * n["O2"] / tot
    pS3 = P_atm * n["SO3"] / tot
    return rate_calderbank(Tk, pS2, pO2, pS3, unit_factor=1.0)   # raw (unscaled) Calderbank rate


def xi_equilibrium(n0, Tin_C, P_atm):
    """Adiabatic-equilibrium extent of reaction (net rate = 0 along the adiabat)."""
    x_max = min(n0["SO2"], 2 * n0["O2"]) * 0.999999
    g = lambda x: rate(flows(n0, x), T_adiabatic(n0, Tin_C, x), P_atm)
    if g(1e-9) <= 0:
        return 0.0
    if g(x_max) > 0:
        return x_max
    return brentq(g, 1e-9, x_max, xtol=1e-12)


def run_bed(n0, Tin_C, P_atm, D, rho_B, approach=None, xi_target=None, z_max=40.0, n_pts=200):
    """Integrates one adiabatic bed (Eqs. 1-4) via LSODA to a target extent of reaction."""
    A = np.pi * D ** 2 / 4
    xe = xi_equilibrium(n0, Tin_C, P_atm)
    if xi_target is None:
        xi_target = approach * xe

    def rhs(z, y):
        xi = y[0]
        return [A * rho_B * 1000.0 * rate(flows(n0, xi), T_adiabatic(n0, Tin_C, xi), P_atm)]

    event = lambda z, y: y[0] - xi_target
    event.terminal = True
    event.direction = 1
    sol = solve_ivp(rhs, [0, z_max], [0.0], events=event, rtol=1e-8, atol=1e-10,
                     method="LSODA", dense_output=True)
    L = sol.t_events[0][0] if sol.t_events[0].size else np.nan
    z = np.linspace(0, L if np.isfinite(L) else z_max, n_pts)
    xi = sol.sol(z)[0]
    T = np.array([T_adiabatic(n0, Tin_C, x) for x in xi])
    return dict(z=z, xi=xi, T=T, L=L, xi_eq=xe, T_eq=T_adiabatic(n0, Tin_C, xe))


def corrected_baseline_design(Tins=(420, 438, 438, 420), approach=0.95,
                               X_overall_target=0.98, so3_removal=0.99):
    """
    Reproduces the "corrected baseline" design of paper Table I/Section IV-A: beds 1-3
    stopped at `approach` of their local adiabatic equilibrium, SO3 removed between
    beds 3 and 4, bed 4 sized to reach X_overall_target.
    """
    n = dict(FEED)
    beds = []
    for i in range(3):
        r = run_bed(n, Tins[i], P_FEED, D_REACTOR, RHO_B, approach=approach)
        xi = r["xi"][-1]
        n_out = flows(n, xi)
        beds.append(dict(bed=i + 1, Tin=Tins[i], Tout=r["T"][-1], L=r["L"],
                          X_out=1 - n_out["SO2"] / SO2_0, res=r, n_in=dict(n)))
        n = n_out
    n["SO3"] *= (1 - so3_removal)
    SO2_target = SO2_0 * (1 - X_overall_target)
    xi4 = n["SO2"] - SO2_target
    r = run_bed(n, Tins[3], P_FEED, D_REACTOR, RHO_B, xi_target=xi4)
    n_out = flows(n, r["xi"][-1])
    beds.append(dict(bed=4, Tin=Tins[3], Tout=r["T"][-1], L=r["L"],
                      X_out=1 - n_out["SO2"] / SO2_0, res=r, n_in=dict(n)))
    return beds


if __name__ == "__main__":
    beds = corrected_baseline_design()
    A = np.pi * D_REACTOR ** 2 / 4
    total_L = sum(b["L"] for b in beds)
    print("Corrected baseline design (report's own bed inlet temperatures, "
          "self-consistent integration):")
    for b in beds:
        print(f"  bed {b['bed']}: Tin={b['Tin']:.0f} C  Tout={b['Tout']:.1f} C  "
              f"L={b['L']:.3f} m  X_out={b['X_out']:.4f}")
    print(f"  total bed length = {total_L:.2f} m, catalyst = {total_L*A:.1f} m3 "
          f"({total_L*A*RHO_B/1000:.2f} t)")
