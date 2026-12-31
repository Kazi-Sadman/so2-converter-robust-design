"""
validation/mounaam2021_validation.py

Validation of the reactor energy balance (Eqs. 3-4) against real industrial 4-bed
converter plant data -- the PRIMARY quantitative validation used in the paper
(Section IV-F).

Plant and model source: A. Mounaam, R. Oulhiq, A. Souissi, M. Salouhi, K. Benjelloun,
and A. Bichri, "A Model-Driven Digital Twin Framework Development for Sulfur Dioxide
Conversion Units Simulation," Adv. Sci. Technol. Eng. Syst. J., vol. 6, no. 2,
pp. 122-131, 2021, doi:10.25046/aj060215 [paper ref. 17]. Open access,
CC BY-SA 4.0. A digital-twin model of a real four-catalytic-bed industrial SO2
converter (OCP phosphate-industry sulfuric acid plant, Morocco) built in Unisim
Design R451 and validated against live plant measurements over 24 h
(R^2 = 0.971-0.984, MAE 4.0-7.8 C, RMSE 1.3-2.4 C per bed -- their Table 5).

Unlike the Gomez-Garcia/Olson data used in industrial_validation.py (where bed 1
could not be reconciled with the stated feed and is flagged as a probable
transcription error in that secondary source), THIS data set is fully self-consistent
with Eqs. (3)-(4) at every one of the four beds (see RESULT below), and is used as the
paper's primary real-plant validation point.

Data (Mounaam et al. 2021):
  Table 3 -- feed (stream G1) to bed 1: 440 C, 150 kPa, 572.6 m3/h,
             79.16% N2, 9.70% O2, 10.87% SO2, 0.27% SO3 (mol%)
  Table 4 -- steady-state simulation results (validated against plant data):
             bed  Tin(C)  Tout(C)  dP(kPa)  cumulative X(%)
              1    440     634.7    1.707      63.43
              2    440     522.0    1.735      89.99
              3    440     460.5    2.084      96.59
              4    390     403.8    1.662      99.97
             (intermediate SO3 absorption before bed 4, reported ~99.98% removal)

RESULT (NASA-7 thermodynamic basis, current): forward-integrating Eqs. (3)-(4) from each bed's reported T_in, by the
reported cumulative-conversion increment, reproduces the reported T_out to within about 3.3 K (bed 1 +3.3, bed 2 +1.8,
bed 3 +0.5, bed 4 +0.3 K). With the earlier report-based basis the differences were -1.5/-0.7/-0.2/0.0 K; the
difference between the two bases (a few K) is itself an estimate of the thermodynamic-basis uncertainty. NOTE: Table 4 of
Mounaam et al. holds simulator results (validated by the authors against plant data), not raw plant measurements.

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np
from scipy.optimize import brentq

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reactor"))
from thermo_nasa import CP, DH_R          # NASA-7 derived thermodynamic basis, as in reactor/reactor_model.py

FEED = dict(SO2=10.87, O2=9.70, N2=79.16, SO3=0.27)     # mol%, basis 100 mol (Table 3)
SO2_0 = FEED["SO2"]
SO3_ABSORPTION = 0.9998        # "~99.98%" interpass absorption, as reported

# (bed, T_in [C], T_out reported [C], cumulative X reported [%])
PLANT_DATA = [
    (1, 440, 634.7, 63.43),
    (2, 440, 522.0, 89.99),
    (3, 440, 460.5, 96.59),
    (4, 390, 403.8, 99.97),
]


def _H(sp, Tc):
    a, b, c, d = CP[sp]
    return a * (Tc - 25) + b / 2 * (Tc ** 2 - 625) + c / 3 * (Tc ** 3 - 25 ** 3) + d / 4 * (Tc ** 4 - 25 ** 4)


def T_adiabatic(n0, Tin_C, xi):
    """Eq. (3), solved exactly via Brent's method (same formulation as the rest of this repo)."""
    h_in = sum(n0[k] * _H(k, Tin_C) for k in n0)
    n = {"SO2": n0["SO2"] - xi, "O2": n0["O2"] - 0.5 * xi, "SO3": n0["SO3"] + xi, "N2": n0["N2"]}
    g = lambda Tc: sum(n[k] * _H(k, Tc) for k in n) + xi * DH_R - h_in
    Tc = brentq(g, Tin_C - 50, Tin_C + 700)
    return Tc, n


def forward_check():
    """
    Forward-predicts each bed's outlet temperature from its reported inlet temperature
    and reported conversion increment (Eqs. 3-4 only -- no kinetics or catalyst volume
    involved), and compares to the reported outlet temperature.
    """
    n = dict(FEED)
    X_prev = 0.0
    results = []
    for bed, Tin, Tout_reported, X_cum in PLANT_DATA:
        if bed == 4:
            n["SO3"] *= (1 - SO3_ABSORPTION)
        dX = X_cum / 100 - X_prev
        xi = dX * SO2_0
        Tout_calc, n2 = T_adiabatic(n, Tin, xi)
        results.append(dict(bed=bed, Tin=Tin, X_prev=X_prev, X_cum=X_cum / 100,
                             Tout_calc=Tout_calc, Tout_reported=Tout_reported,
                             diff_K=Tout_calc - Tout_reported))
        n = n2
        X_prev = X_cum / 100
    return results


if __name__ == "__main__":
    print("Forward energy-balance check (Eqs. 3-4) vs. Mounaam et al. (2021) plant data:\n")
    print(f"{'bed':>3} {'Tin(C)':>7} {'X: prev->cum':>14} {'Tout_calc(C)':>13} "
          f"{'Tout_reported(C)':>17} {'diff(K)':>8}")
    for r in forward_check():
        print(f"{r['bed']:3d} {r['Tin']:7.0f} {r['X_prev']:6.4f}->{r['X_cum']:6.4f}   "
              f"{r['Tout_calc']:13.1f} {r['Tout_reported']:17.1f} {r['diff_K']:+8.1f}")
    worst = max(abs(r["diff_K"]) for r in forward_check())
    print(f"\nLargest absolute difference: {worst:.1f} K (source paper's own simulator-vs-plant MAE: 4-8 C per bed).")
