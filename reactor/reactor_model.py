"""
reactor/reactor_model.py

Vectorised (population-evaluated) steady-state adiabatic plug-flow model of the 3+1-bed
SO2 converter. Evaluates an entire NSGA-II population of candidate designs in one call,
which is what makes the optimisation runs in optimization/ tractable.

Implements the core reactor equations of paper Section III-A:

    Eq. (1)   SO2 + 1/2 O2 <-> SO3                                    reaction stoichiometry
    Eq. (2)   d(xi)/dz = A . rho_B . r(T, p)                          mole (extent) balance
    Eq. (3)   sum_i n_i,0 H_i(Tin) = sum_i n_i(xi) H_i(T) + xi.dHrxn  adiabatic energy balance
    Eq. (4)   Cp,i(T) = a_i + b_i.T + c_i.T^2 + d_i.T^3               heat-capacity polynomials
    Eq. (10)  dP/dz = 150.mu.(1-eps)^2.u/(eps^3.dp^2)
                       + 1.75.(1-eps).rho.u^2/(eps^3.dp)              Ergun equation

Eq. (3) is solved at every integration step with a 2-iteration Newton correction (the
heat-capacity polynomials are smooth enough that this converges to machine precision in
practice; reactor_model_reference.py cross-validates this against a full adaptive-step
(LSODA) / bisection (Brent) solution of the same equations).

Feed composition and conditions are the plant's own material-balance basis (10.44 mol%
SO2, 10.56 mol% O2, balance N2; inlet pressure 1.184 atm) [ref. 1, Ch. 9].

Decision vector convention (used throughout optimization/):
    x = [T_in,1, T_in,2, T_in,3, T_in,4, L1, L2, L3, L4]   (degrees C, metres)

Thermodynamic basis: NASA-7 (Cantera) -- the original report's Cp polynomials, dH=-98.28 kJ/mol and the Kp correlation
exp(-10.68+11300/T) were replaced after an independent check (notes/thermo_basis_check.md).

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np

# ---- heat-capacity polynomials (Eq. 4) and reaction enthalpy: NASA-7 derived constants, reactor/thermo_nasa.py
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from thermo_nasa import CP, DH_R          # CP: kJ/(mol K) cubic in T [C];  DH_R: kJ/mol SO2 at 25 C
MW = {"N2": 28.01, "O2": 32.0, "SO2": 64.06, "SO3": 80.06}

kmolh = 1000.0 / 3600.0
FEED = dict(SO2=63.74 * kmolh, O2=64.49 * kmolh, N2=482.38 * kmolh, SO3=0.0)   # mol/s
SO2_0 = FEED["SO2"]


def _H(species, Tc):
    """Specific enthalpy [kJ/mol] of `species` at Tc [deg C] relative to 25 C, Eq. (4) integrated."""
    a, b, c, d = CP[species]
    return a * (Tc - 25) + b / 2 * (Tc ** 2 - 625) + c / 3 * (Tc ** 3 - 25 ** 3) + d / 4 * (Tc ** 4 - 25 ** 4)


def _Cp(species, Tc):
    a, b, c, d = CP[species]
    return a + b * Tc + c * Tc ** 2 + d * Tc ** 3


def adiabatic_temperature(n0, Tin_C, xi):
    """
    Eq. (3): outlet gas temperature [deg C] and composition dict for an adiabatic
    extent-of-reaction xi [mol/s] starting from composition n0 at Tin_C. Vectorised over
    xi / Tin_C (numpy broadcasting). Two Newton iterations from a linearised starting
    guess; validated against a full Brent-bracketed root find in reactor_model_reference.py.
    """
    h_in = sum(n0[k] * _H(k, Tin_C) for k in n0)
    n = {"SO2": n0["SO2"] - xi, "O2": n0["O2"] - 0.5 * xi, "SO3": n0["SO3"] + xi, "N2": n0["N2"]}
    dT0 = -DH_R * xi / sum(n[k] * _Cp(k, Tin_C) for k in n)
    T = Tin_C + dT0
    for _ in range(4):
        g = sum(n[k] * _H(k, T) for k in n) + xi * DH_R - h_in
        T = T - g / sum(n[k] * _Cp(k, T) for k in n)
    return T, n


def ergun_pressure_drop(n_in, T_mean_C, P_atm, D, L, dp=6e-3, eps=0.40):
    """Eq. (10): bed pressure drop [Pa] for the Ergun equation, given bed inlet gas state."""
    A = np.pi * D ** 2 / 4
    mdot = sum(n_in[k] * MW[k] for k in n_in) / 1000.0     # kg/s  (n in mol/s, MW in g/mol)
    n_tot = sum(n_in.values())
    M_avg = mdot / n_tot * 1000.0                           # g/mol
    Tk = T_mean_C + 273.15
    rho = P_atm * 101325.0 * (M_avg / 1000.0) / (8.314 * Tk)
    mu = 3.35e-5 * (Tk / 683.15) ** 0.7                      # Pa.s, scaled from a reference value
    u = mdot / rho / A
    dPdz = (150 * mu * (1 - eps) ** 2 * u / (eps ** 3 * dp ** 2)
            + 1.75 * (1 - eps) * rho * u ** 2 / (eps ** 3 * dp))
    return dPdz * L


def simulate(X, rate_fn, a=1.0, P=1.184, D=3.0, rho_bulk=600.0, n_step=80,
             absorb_fraction=0.99, kin=None):
    """
    Integrate the 3+1-bed converter for a population of designs.

    Parameters
    ----------
    X : (N, 8) array of decision vectors [T1..T4 (C), L1..L4 (m)]
    rate_fn : callable(T_K, pSO2, pO2, pSO3, kin) -> rate [mol/(kg.s)] (kinetics-module
              function; `kin` is passed through unchanged, e.g. Arrhenius parameters array)
    a : optional uniform kinetic-rate scale factor (sensitivity studies)
    absorb_fraction : fraction of SO3 removed between bed 3 and bed 4 (DCDA interpass
                       absorption), default 0.99

    Returns dict with overall conversion X, catalyst mass W [kg], pressure drop dP [Pa],
    maximum bed outlet temperature Tmax [C], and per-bed detail in 'beds'.
    """
    X = np.atleast_2d(X)
    N = X.shape[0]
    A = np.pi * D ** 2 / 4
    n = {k: np.full(N, v) for k, v in FEED.items()}
    Tmax = np.zeros(N)
    dP = np.zeros(N)
    W = A * rho_bulk * X[:, 4:8].sum(axis=1)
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
            return a * A * rho_bulk * rate_fn(T + 273.15, pS2, pO2, pS3, kin)

        xi = np.zeros(N)
        xi_cap = np.minimum(n0["SO2"], 2 * n0["O2"]) * 0.9999
        for _ in range(n_step):     # classical RK4 along bed depth
            k1 = rhs(xi)
            k2 = rhs(np.minimum(xi + 0.5 * h * k1, xi_cap))
            k3 = rhs(np.minimum(xi + 0.5 * h * k2, xi_cap))
            k4 = rhs(np.minimum(xi + h * k3, xi_cap))
            xi = np.minimum(xi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), xi_cap)
        Tout, n = adiabatic_temperature(n0, Tin, xi)
        Tmax = np.maximum(Tmax, Tout)
        dP += ergun_pressure_drop(n0, 0.5 * (Tin + Tout), P, D, L)
        beds.append(dict(Tin=Tin, Tout=Tout, X=1 - n["SO2"] / SO2_0, n_in=n0))
        if i == 2:
            n["SO3"] = n["SO3"] * (1 - absorb_fraction)     # interpass SO3 absorption
    X_overall = 1 - n["SO2"] / SO2_0
    return dict(X=X_overall, W=W, dP=dP, Tmax=Tmax, beds=beds)
