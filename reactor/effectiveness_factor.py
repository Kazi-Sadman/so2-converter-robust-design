"""
reactor/effectiveness_factor.py

Internal-diffusion effectiveness factor (paper Section III-C, Eqs. 11-15) and the
non-isothermal-pellet check (Section III-C, Eqs. 16-17).

Catalyst geometry: industrial V2O5 hollow ring, OD = 13 mm, ID = 5 mm, H = 14 mm, pellet
porosity eps_p = 0.43, tortuosity tau = 3.5 -- all taken from the real industrial
converter catalyst reported by:
    [7] M.-A. Gomez-Garcia, I. Dobrosz-Gomez, E. GilPavas and J. Rynkowski, "Simulation
        of an industrial adiabatic multi-bed catalytic reactor for sulfur dioxide
        oxidation using the Maxwell-Stefan model," Chem. Eng. J., vol. 282, pp. 101-107,
        2015.
The reference SO2-N2 binary diffusivity (3.4183e-5 m2/s at 720 K, 1 atm) is also taken
from [7] and scaled to other conditions via the Fuller correlation, Eq. (15).

    Eq. (11)  eta = tanh(phi_T) / phi_T                         (slab-equivalent particle)
    Eq. (12)  phi_T = Lc . sqrt(kv / Deff)                       generalised Thiele modulus
    Eq. (13)  Lc = Vp / Ap                                       equivalent slab length
    Eq. (14)  Deff = (eps_p / tau) . Dm                          effective diffusivity
    Eq. (15)  Dm(T,P) = Dm,ref . (T/Tref)^1.75 . (1/P)           Fuller correlation scaling

    Eq. (16)  beta = (-dH) . Deff . Cs / (lambda_eff . T)        Prater number
    Eq. (17)  |beta . gamma| < 0.75,  gamma = Ea / (R.T)         Anderson (1963) criterion
              for negligible intraparticle temperature gradients

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np

# ---- ring geometry -> equivalent-slab characteristic length, Eq. (13) ----
OD, ID_, H = 13e-3, 5e-3, 14e-3   # m
_Vp = np.pi / 4 * (OD ** 2 - ID_ ** 2) * H
_Ap = np.pi * OD * H + np.pi * ID_ * H + 2 * (np.pi / 4 * (OD ** 2 - ID_ ** 2))
LC = _Vp / _Ap                    # m  (~1.56 mm)

EPS_P, TAU = 0.43, 3.5
D_REF, T_REF, P_REF = 3.4183e-5, 720.0, 1.0      # m2/s, K, atm  (SO2-N2, ref. [7])
EPS_BED = 0.40                     # packed-bed void fraction (rings), assumed


def rho_particle(rho_bulk):
    """Apparent (pellet) density from the bed bulk density, assuming EPS_BED voidage."""
    return rho_bulk / (1.0 - EPS_BED)


def effective_diffusivity(T, P_atm):
    """Eqs. (14)-(15): effective intraparticle SO2 diffusivity [m2/s]."""
    Dm = D_REF * (T / T_REF) ** 1.75 / max(P_atm, 1e-6)
    return (EPS_P / TAU) * Dm


def effectiveness_factor(r_mol_kg_s, C_SO2, T, P_atm, rho_bulk):
    """
    Eqs. (11)-(12): internal (slab-equivalent, pseudo-first-order) effectiveness factor.

    Parameters
    ----------
    r_mol_kg_s : intrinsic reaction rate [mol SO2 / (kg cat . s)] at the local conditions
    C_SO2      : bulk-gas SO2 molar concentration [mol/m3]
    T          : local gas temperature [K]
    P_atm      : total pressure [atm]
    rho_bulk   : catalyst bulk (bed) density [kg/m3]

    Returns
    -------
    (eta, phi_T) : effectiveness factor [-] and the generalised Thiele modulus [-]
    """
    Deff = effective_diffusivity(T, P_atm)
    rho_p = rho_particle(rho_bulk)
    kv = np.abs(r_mol_kg_s) * rho_p / np.maximum(C_SO2, 1e-6)     # 1/s, pseudo-1st-order
    phi_T = LC * np.sqrt(np.maximum(kv / Deff, 0.0))
    phi_T = np.maximum(phi_T, 1e-6)
    return np.tanh(phi_T) / phi_T, phi_T


# ---------------------------------------------------------------------------
# Non-isothermal (Prater-number / Anderson-criterion) check, Eqs. (16)-(17)
# ---------------------------------------------------------------------------
from thermo_nasa import DH_R as _DH_R
DH_RXN = -_DH_R * 1e3     # J/mol SO2 (magnitude; exothermic), NASA-7 basis as in reactor_model.py
LAMBDA_EFF = 0.20      # W/(m.K), representative porous supported-oxide pellet value


def nonisothermal_check(r_mol_kg_s, C_SO2, T, P_atm, rho_bulk, Ea_J_mol):
    """
    Eqs. (16)-(17). Returns a dict with the Prater number, the maximum possible
    intraparticle temperature rise, the dimensionless activation energy gamma, the
    product beta*gamma, and a boolean 'isothermal_ok' flag (True if |beta.gamma| < 0.75).
    """
    Deff = effective_diffusivity(T, P_atm)
    beta = DH_RXN * Deff * C_SO2 / (LAMBDA_EFF * T)
    gamma = Ea_J_mol / (8.314 * T)
    bg = beta * gamma
    return dict(beta=beta, dT_max_K=beta * T, gamma=gamma, beta_gamma=bg,
                isothermal_ok=bool(abs(bg) < 0.75))


if __name__ == "__main__":
    # Reproduces the non-isothermal check reported in paper Section IV (max ~3.5 K,
    # |beta.gamma| <= 0.11 across representative bed conditions).
    import sys
    sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/kinetics")
    from kinetics_models import partial_pressures, rate_hougen_watson
    theta = np.load(__file__.rsplit("/", 2)[0] + "/kinetics/hw_theta_bestfit.npy")
    Ea = theta[1] * 8.314   # J/mol, from the refitted intrinsic kinetics

    pts = [(420, 0.01), (480, 0.20), (550, 0.45), (600, 0.62), (450, 0.85), (430, 0.95)]
    print(f"{'T(C)':>6} {'X':>5} {'eta':>6} {'dTmax(K)':>9} {'beta*gamma':>11} {'OK(<0.75)?':>11}")
    for Tc, Xc in pts:
        Tk = Tc + 273.15
        a, b, c = partial_pressures(10.44, 10.56, Xc * 100, 1.184)
        r = rate_hougen_watson(theta, Tk, a, b, c)
        C_SO2 = a * 101325.0 / (8.314 * Tk)
        eta, _ = effectiveness_factor(r, C_SO2, Tk, 1.184, 600.0)
        chk = nonisothermal_check(r, C_SO2, Tk, 1.184, 600.0, Ea)
        ok = "YES" if chk["isothermal_ok"] else "NO"
        print(f"{Tc:6d} {Xc:5.2f} {eta:6.3f} {chk['dT_max_K']:9.2f} {chk['beta_gamma']:11.3f} {ok:>11}")
