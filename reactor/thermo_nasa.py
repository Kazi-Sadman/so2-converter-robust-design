"""
reactor/thermo_nasa.py

SINGLE SOURCE OF TRUTH for the thermodynamic data used by the reactor model (energy balance, Eqs. 3-4) and the
rate laws (equilibrium constant, Eqs. 5-6).  The constants come from NASA-7 polynomials (Cantera nasa_gas.yaml,
JANAF-derived) -- see reactor/generate_thermo_nasa.py -- and replace the earlier basis taken from the original
design report (Felder-type Cp polynomials, dH = -98.28 kJ/mol) and the Kp correlation exp(-10.68 + 11300/T) that
was found to be inconsistent with it (sensitivity/thermo_basis_sensitivity.py, notes/thermo_basis_check.md).

    CP[species] = (a, b, c, d):  Cp = a + b T + c T^2 + d T^3   [kJ/(mol K)], T in deg C     (Eq. 4)
    DH_R                         reaction enthalpy at 25 C, kJ/mol SO2                       (Eq. 3)
    equilibrium_constant(T)      Kp(T) = exp(a + b/T + c ln T), T in K, atm^-1/2             (Eq. 5)

The LEGACY_* objects reproduce the earlier basis and are used only for comparison and for reproducing the original
design report (reactor/reactor_model_reference.py, which deliberately stays on the report's own basis).

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np

CP = {
    "N2":  (2.918989e-02, -1.374195e-06,  1.621827e-08, -1.055540e-11),   # max Cp fit error 0.14%
    "O2":  (2.908337e-02,  7.786434e-06,  7.069996e-09, -9.494476e-12),   # max Cp fit error 0.33%
    "SO2": (3.876114e-02,  4.221607e-05, -3.705820e-08,  1.189373e-11),   # max Cp fit error 0.18%
    "SO3": (4.865907e-02,  8.136144e-05, -8.649437e-08,  3.597863e-11),   # max Cp fit error 0.10%
}
DH_R = -98.9176          # kJ/mol SO2 at 25 C
LNKP_COEF = (-1.43263172e+01, 1.21525306e+04, 4.00227531e-01)   # max |error in ln Kp| = 5e-4 over 600-1000 K


def equilibrium_constant(T):
    """Eq. (5): Kp(T) [atm^-1/2] for SO2 + 1/2 O2 <-> SO3, T in K (NASA-7 derived)."""
    T = np.asarray(T, dtype=float)
    return np.exp(LNKP_COEF[0] + LNKP_COEF[1] / T + LNKP_COEF[2] * np.log(T))


# ---------------- legacy basis (original report / Collina-Kiss correlation) ----------------
LEGACY_CP = {
    "N2":  (29.00e-3, 0.2199e-5,  0.5723e-8, -2.871e-12),
    "O2":  (29.10e-3, 1.158e-5,  -0.6076e-8,  1.311e-12),
    "SO2": (38.91e-3, 3.904e-5,  -3.104e-8,   8.606e-12),
    "SO3": (48.50e-3, 9.188e-5,  -8.540e-8,  32.40e-12),
}
LEGACY_DH_R = -98.28


def legacy_equilibrium_constant(T):
    return np.exp(-10.68 + 11300.0 / np.asarray(T, dtype=float))
