"""
validation/cantera_energy_balance_check.py

Independent check of the thermodynamic basis of the reactor energy balance (Eqs. 3-4) using Cantera's
NASA-7 polynomial thermodynamics (nasa_gas.yaml, JANAF-derived coefficients) for N2, O2, SO2 and SO3 -- a
thermodynamic data set entirely separate from the Cp polynomials and reaction enthalpy used in this repository
(reactor/reactor_model.py).  Compares (i) species heat capacities, (ii) the reaction enthalpy, and (iii)
adiabatic outlet temperatures for (a) the baseline design's first bed and (b) the Mounaam et al. (2021 and
2020) data sets.

This is a check of the THERMODYNAMIC BASIS only (it does not involve kinetics, catalyst, or plant measurements).

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np, os, sys
import cantera as ct
from scipy.optimize import brentq
HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "reactor"))
import reactor_model as rm

sp = [ct.Species.from_yaml if False else None]
gas = ct.Solution(thermo="ideal-gas", kinetics="none",
                  species=ct.Species.list_from_file("nasa_gas.yaml"), name="so2")
NAMES = ["N2", "O2", "SO2", "SO3"]
gas = ct.Solution(thermo="ideal-gas", species=[s for s in ct.Species.list_from_file("nasa_gas.yaml") if s.name in NAMES])
idx = {n: gas.species_index(n) for n in NAMES}
P_BAR = 1.2    # pressure only matters through the (ideal-gas, pressure-independent) enthalpy


def mixture_enthalpy_flow(n, T_K):
    """Total enthalpy flow [J/s] for species flows n (mol/s) at T_K (ideal gas, NASA-7)."""
    ntot = sum(n.values()); X = np.zeros(gas.n_species)
    for k, v in n.items(): X[idx[k]] = v / ntot
    gas.TPX = T_K, ct.one_atm, X
    return ntot * gas.enthalpy_mole / 1000.0     # J/kmol -> J/mol, times mol/s


def T_adiabatic_ct(n0, Tin_C, xi):
    n = {"SO2": n0["SO2"] - xi, "O2": n0["O2"] - 0.5 * xi, "SO3": n0["SO3"] + xi, "N2": n0["N2"]}
    h_in = mixture_enthalpy_flow(n0, Tin_C + 273.15)
    f = lambda Tk: mixture_enthalpy_flow(n, Tk) - h_in
    return brentq(f, Tin_C + 273.15 - 100, Tin_C + 273.15 + 800) - 273.15


def dH_rxn_ct(T_K):
    """J/mol SO2 for SO2 + 1/2 O2 -> SO3 at T_K."""
    h = {}
    for k in ("SO2", "O2", "SO3"):
        X = np.zeros(gas.n_species); X[idx[k]] = 1; gas.TPX = T_K, ct.one_atm, X; h[k] = gas.enthalpy_mole / 1000.0
    return h["SO3"] - h["SO2"] - 0.5 * h["O2"]


def dH_rxn_repo(T_K):
    Tc = T_K - 273.15
    return (rm._H("SO3", Tc) - rm._H("SO2", Tc) - 0.5 * rm._H("O2", Tc)) * 1000.0 + rm.DH_R * 1000.0   # kJ->J ; DH_R at 25 C is added as reference


if __name__ == "__main__":
    print("(i) Heat capacities [J/(mol K)]: repo polynomial vs NASA-7 (Cantera)")
    print(f"{'T(C)':>6} " + " ".join(f"{n+' repo/NASA':>16}" for n in NAMES))
    for Tc in (100, 300, 450, 600):
        row = []
        for n in NAMES:
            X = np.zeros(gas.n_species); X[idx[n]] = 1; gas.TPX = Tc + 273.15, ct.one_atm, X
            row.append(f"{rm._Cp(n, Tc)*1000:7.2f}/{gas.cp_mole/1000:6.2f}")
        print(f"{Tc:6d} " + " ".join(f"{r:>16}" for r in row))
    print("\n(ii) Reaction enthalpy SO2 + 1/2 O2 -> SO3 [kJ/mol]: repo vs NASA-7")
    for Tc in (25, 300, 450, 600):
        print(f"  {Tc:4d} C: repo {dH_rxn_repo(Tc+273.15)/1000:8.2f}   NASA-7 {dH_rxn_ct(Tc+273.15)/1000:8.2f}   diff {100*(dH_rxn_repo(Tc+273.15)-dH_rxn_ct(Tc+273.15))/abs(dH_rxn_ct(Tc+273.15)):+.2f}%")

    print("\n(iii-a) Baseline design, bed 1 (Tin 420 C, feed 10.44% SO2): adiabatic outlet T vs conversion")
    n0 = {k: v for k, v in rm.FEED.items()}
    print(f"{'X':>6} {'repo model (C)':>15} {'NASA-7 (C)':>12} {'diff (K)':>9}")
    for Xc in (0.2, 0.4, 0.6, 0.65):
        xi = Xc * rm.SO2_0
        T_repo = float(rm.adiabatic_temperature({k: np.array([v]) for k, v in n0.items()}, np.array([420.0]), np.array([xi]))[0][0])
        T_ct = T_adiabatic_ct(n0, 420.0, xi)
        print(f"{Xc:6.2f} {T_repo:15.1f} {T_ct:12.1f} {T_repo-T_ct:+9.2f}")

    FEED_M = dict(SO2=10.87, O2=9.70, N2=79.16, SO3=0.27)
    sets = {"Mounaam 2021 (Table 4)": [(1, 440, 634.7, 63.43), (2, 440, 522.0, 89.99), (3, 440, 460.5, 96.59), (4, 390, 403.8, 99.97)],
            "Mounaam 2020 (text)": [(1, 440, 643.0, 63.43), (2, 440, 527.0, 89.95), (3, 440, 462.0, 96.54), (4, 400, 404.0, 99.97)]}
    for label, data in sets.items():
        print(f"\n(iii-b) {label}: reported vs repo model vs NASA-7 outlet temperatures [C]")
        n = dict(FEED_M); Xp = 0.0
        print(f"{'bed':>4} {'reported':>9} {'repo':>8} {'NASA-7':>8} {'repo-rep':>9} {'NASA-rep':>9}")
        for bed, Tin, Trep, Xc in data:
            if bed == 4: n["SO3"] *= (1 - 0.9998)
            xi = (Xc / 100 - Xp) * FEED_M["SO2"]
            Tr = rm.adiabatic_temperature({k: np.array([v]) for k, v in n.items()}, np.array([float(Tin)]), np.array([xi]))
            T_repo, n_after = float(Tr[0][0]), n
            T_ct = T_adiabatic_ct(n, float(Tin), xi)
            print(f"{bed:4d} {Trep:9.1f} {T_repo:8.1f} {T_ct:8.1f} {T_repo-Trep:+9.1f} {T_ct-Trep:+9.1f}")
            n = {"SO2": n["SO2"] - xi, "O2": n["O2"] - 0.5 * xi, "SO3": n["SO3"] + xi, "N2": n["N2"]}
            Xp = Xc / 100
