"""
validation/industrial_validation.py

Attempted validation of the reactor energy balance (Eqs. 3-4) against real industrial
4-bed converter plant data, as discussed in paper Section IV-E (Limitations).

Plant data and reactor specifications: M.-A. Gomez-Garcia, I. Dobrosz-Gomez, E. GilPavas
and J. Rynkowski, "Simulation of an industrial adiabatic multi-bed catalytic reactor for
sulfur dioxide oxidation using the Maxwell-Stefan model," Chem. Eng. J., vol. 282,
pp. 101-107, 2015 [paper ref. 7], who in turn cite the original plant measurements of
G. Olson, R. Schuler and J. Smith, Chem. Eng. Prog., vol. 46, 1950.

Method: given the plant-reported bed OUTLET temperature and conversion for each bed, and
the feed composition / reactor inlet temperature T0, solve the adiabatic energy balance
(Eq. 3) BACKWARD for the bed INLET temperature that is thermodynamically consistent with
the reported outlet state. This isolates the energy-balance / thermodynamics from the
reaction kinetics entirely (no rate law or catalyst volume is used in this check).

RESULT (reported in the paper): beds 2 and 3 back-calculate to plausible DCDA inlet
temperatures (~450-500 C) and plot sensibly below the adiabatic-equilibrium curve for
this feed. Bed 1 does NOT: the back-calculated inlet temperature (~484 C) is far above
the plant's stated T0 = 683 K (410 C), a ~70 K / 9% energy-balance inconsistency. Given
that the plant's reported total gas flow rate (5000 kg/h) also appears implausibly small
for the stated 10.7 m reactor diameter, this is most plausibly a transcription or unit
error in the secondary source for the bed-1 entry specifically, rather than an error in
the energy-balance model used here (which is internally consistent with beds 2-3 and
with reactor_model_reference.py elsewhere in this repository). This data set was
therefore NOT used as a quantitative validation target in the paper; it is retained here
for transparency and reproducibility.

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np
from scipy.optimize import brentq

MW = {"N2": 28.01, "O2": 32.0, "SO2": 64.06, "SO3": 80.06}
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reactor"))
from thermo_nasa import CP, DH_R          # NASA-7 derived thermodynamic basis, as in reactor/reactor_model.py

# Plant feed and reactor (Gomez-Garcia et al. 2015, Table 1)
Y = dict(SO2=0.0836, O2=0.089, N2=0.8274)
M_AVG = sum(Y[k] * MW[k] for k in Y)
MASS_FLOW_KG_H = 5000.0         # as reported -- flagged as implausible, see module docstring
F_TOT = MASS_FLOW_KG_H / M_AVG * 1000.0     # mol/h
F0 = {k: Y[k] * F_TOT for k in Y}
F0["SO3"] = 0.0
SO2_0 = F0["SO2"]
T0_K = 683.0     # reactor (bed-1) inlet temperature, as reported

# Plant-reported bed-outlet conversion [%] and temperature [K] (Olson et al. 1950,
# via Gomez-Garcia et al. 2015)
PLANT_X = [0.543, 0.838, 0.917, 0.997]
PLANT_T_K = [887.0, 839.0, 749.0, 738.0]
SO3_REMOVAL_ASSUMED = 0.999      # typical DCDA interpass absorption, not separately reported


def _H(sp, Tc):
    a, b, c, d = CP[sp]
    return a * (Tc - 25) + b / 2 * (Tc ** 2 - 625) + c / 3 * (Tc ** 3 - 25 ** 3) + d / 4 * (Tc ** 4 - 25 ** 4)


def T_adiabatic(n0, Tin_K, xi):
    Tin_C = Tin_K - 273.15
    h_in = sum(n0[k] * _H(k, Tin_C) for k in n0)
    n = {"SO2": n0["SO2"] - xi, "O2": n0["O2"] - 0.5 * xi, "SO3": n0["SO3"] + xi, "N2": n0["N2"]}
    g = lambda Tc: sum(n[k] * _H(k, Tc) for k in n) + xi * DH_R - h_in
    Tc = brentq(g, Tin_C - 50, Tin_C + 700)
    return Tc + 273.15, n


def back_calculate_inlet_temperatures(so3_removal=SO3_REMOVAL_ASSUMED):
    """
    For each bed, solves Eq. (3) backward for T_in given the plant-reported T_out and the
    conversion increment implied by PLANT_X. Returns a list of dicts with bed number,
    back-calculated T_in, and the (matching, by construction) T_out.
    """
    n = dict(F0)
    X_prev = 0.0
    results = []
    for i, (X_cum, T_out_target) in enumerate(zip(PLANT_X, PLANT_T_K)):
        if i == 3:
            n["SO3"] *= (1 - so3_removal)
        dX = X_cum - X_prev
        xi = dX * SO2_0
        f = lambda Tin_K: T_adiabatic(n, Tin_K, xi)[0] - T_out_target
        T_in = brentq(f, 300, T_out_target)
        T_out, n = T_adiabatic(n, T_in, xi)
        results.append(dict(bed=i + 1, X_in=X_prev, X_out=X_cum, T_in_K=T_in, T_out_K=T_out))
        X_prev = X_cum
    return results


if __name__ == "__main__":
    print(f"Mass-flow-derived total molar feed: {F_TOT:.1f} mol/h "
          f"(flagged as implausible for a 10.7 m diameter reactor -- see module docstring)")
    for r in back_calculate_inlet_temperatures():
        print(f"  bed {r['bed']}: X {r['X_in']:.3f} -> {r['X_out']:.3f}   "
              f"back-calculated T_in = {r['T_in_K']:.1f} K ({r['T_in_K']-273.15:.1f} C)   "
              f"T_out = {r['T_out_K']:.1f} K (target {PLANT_T_K[r['bed']-1]:.1f} K)")
    print(f"\nReactor design T0 (as reported) = {T0_K:.1f} K ({T0_K-273.15:.1f} C) "
          f"-- compare to bed-1 result above.")
