"""
sensitivity/thermo_basis_sensitivity.py

How much do the results depend on the thermodynamic basis of the reactor model?  The repository's heat-capacity
polynomials, reaction enthalpy (-98.28 kJ/mol) and equilibrium-constant correlation (Eq. 5) were compared with
independent NASA-7 data (validation/cantera_energy_balance_check.py): Eq. (5) is 4-20% low in Kp at 400-600 C, and
the polynomial SO3 Cp is up to ~8% high at 600 C, which makes the reaction enthalpy ~2.5% too small at high T.
This script re-evaluates four fixed designs under four bases:

  case 0  current basis (Eq. 5, repository Cp polynomials, dH=-98.28 kJ/mol), kinetics theta as fitted
  case 1  NASA-7 heat capacities and reaction enthalpy only (cubic Cp fits to NASA-7, dH(25 C) from NASA-7)
  case 2  case 1 + NASA-7 equilibrium constant (fitted ln Kp = a + b/T + c ln T), theta UNCHANGED (internally
          inconsistent: the rate constant was fitted with the old Kp)
  case 3  case 2 with the kinetic parameters RE-FITTED to the same lab data using the NASA-7 Kp (consistent basis)

All conversions use the simplified effectiveness factor.

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np, os, sys
import cantera as ct
HERE = os.path.dirname(__file__)
for sub in ("data", "kinetics", "reactor", "surrogate", "maxwell_stefan", "validation"):
    sys.path.insert(0, os.path.join(HERE, "..", sub))
import reactor_model as rm
import kinetics_models as km
import fit_kinetics as fk
import reactor_model_rig as rrig
import cantera_energy_balance_check as cb

THETA0 = np.load(os.path.join(HERE, "..", "kinetics", "hw_theta_bestfit.npy"))
CP_ORIG, DH_ORIG, KP_ORIG = dict(rm.CP), rm.DH_R, km.equilibrium_constant


def nasa_cp_poly(species, Tmin=25.0, Tmax=750.0):
    Tc = np.linspace(Tmin, Tmax, 60); cp = []
    for t in Tc:
        X = np.zeros(cb.gas.n_species); X[cb.idx[species]] = 1; cb.gas.TPX = t + 273.15, ct.one_atm, X; cp.append(cb.gas.cp_mole / 1e6)  # kJ/mol/K
    c = np.polyfit(Tc, cp, 3)[::-1]          # a, b, c, d
    err = np.max(np.abs(np.polyval(c[::-1], Tc) - cp) / np.array(cp)) * 100
    return tuple(c), err


def nasa_Kp_fit():
    T = np.linspace(640, 960, 80); lnK = []
    i = {n: cb.gas.species_index(n) for n in ("O2", "SO2", "SO3")}
    for t in T:
        cb.gas.TP = t, ct.one_atm; g = cb.gas.standard_gibbs_RT
        lnK.append(-(g[i["SO3"]] - g[i["SO2"]] - 0.5 * g[i["O2"]]))
    A = np.column_stack([np.ones_like(T), 1 / T, np.log(T)]); coef = np.linalg.lstsq(A, np.array(lnK), rcond=None)[0]
    err = np.max(np.abs(A @ coef - lnK))
    return coef, err


def set_basis(case):
    """Patch module-level thermodynamic data in place (restored by case 0)."""
    rm.CP.update(CP_ORIG); rm.DH_R = DH_ORIG
    for mod in (km, rrig, fk): mod.equilibrium_constant = KP_ORIG
    if case >= 1:
        for s in ("N2", "O2", "SO2", "SO3"): rm.CP[s] = nasa_cp_poly(s)[0]
        rm.DH_R = cb.dH_rxn_ct(298.15) / 1000.0
    if case >= 2:
        coef, _ = nasa_Kp_fit()
        f = lambda T: np.exp(coef[0] + coef[1] / T + coef[2] * np.log(T))
        for mod in (km, rrig, fk): mod.equilibrium_constant = f


def designs():
    d = {"baseline": np.array([420, 438, 438, 420, 0.423, 0.714, 1.202, 0.336]),
         "Table IV optimum (X=0.98)": np.array([477.8, 477.5, 478.3, 479.9, 0.18, 0.433, 0.123, 0.687])}
    for name, tag in (("practical optimum, Tin<=480", "practical_rigorous_L0.3_s1"), ("practical optimum, Tin<=450", "practical_rigorous_L0.3_Tin450_s1")):
        z = np.load(os.path.join(HERE, "..", "optimization", tag + ".npz")); m = (z["Xc"] >= 0.98) & z["feasible"]
        d[name] = z["X"][np.where(m)[0][np.argmin(z["W"][m])]]
    return d


if __name__ == "__main__":
    for s in ("N2", "O2", "SO2", "SO3"):
        c, e = nasa_cp_poly(s); print(f"NASA-7 cubic Cp fit {s}: max error {e:.2f}%")
    coef, e = nasa_Kp_fit(); print(f"NASA-7 ln Kp fit (a + b/T + c ln T): max |error in ln Kp| = {e:.4f}\n")
    des = designs(); out = {}
    th3 = None
    for case in (0, 1, 2, 3):
        set_basis(case if case < 3 else 2)
        theta = THETA0
        if case == 3:
            idx, pS2, pO2, pS3 = fk.usable_points()
            best = None
            for lnA0 in (-10, -5, 0, 5, 10, 15):
                th, sse = fk.fit(idx, pS2, pO2, pS3, [lnA0, 15000.0, 0.0])
                if best is None or sse < best[1]: best = (th, sse)
            theta = best[0]; th3 = theta
            print(f"case 3 refit with NASA-7 Kp: theta = {np.round(theta, 3)} (old {np.round(THETA0, 3)}), RMS log error {np.sqrt(best[1]/len(idx)):.3f}, Ea = {theta[1]*8.314/1000:.1f} kJ/mol")
        rrig._THETA = np.array(theta)
        row = {}
        for name, x in des.items():
            r = rrig.simulate_rig(x, "simplified", n_step=300)
            row[name] = (r["X"][0], r["Tmax"][0], r["phi_out"][0].max())
        out[case] = row
    set_basis(0); rrig._THETA = THETA0
    labels = {0: "0 current basis", 1: "1 NASA Cp + dH", 2: "2 + NASA Kp (theta unchanged)", 3: "3 + NASA Kp, theta refitted"}
    print(f"\n{'design':32s} " + " | ".join(f"{labels[c]:>28s}" for c in out))
    for name in des:
        print(f"{name:32s} " + " | ".join(f"X={out[c][name][0]:.4f} Tmax={out[c][name][1]:5.1f} phi={out[c][name][2]:.2f}" for c in out))
