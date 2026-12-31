"""
maxwell_stefan/ms_pellet_model.py

Rigorous multicomponent (Stefan-Maxwell) reaction-diffusion model for the catalyst
pellet, replacing the simplified pseudo-first-order generalised Thiele modulus of
reactor/effectiveness_factor.py (paper Eqs. 11-15) with a direct numerical solution of
the coupled species-diffusion and reaction equations across the pellet, in the same
spirit as the rigorous treatment of Gomez-Garcia et al. [paper ref. 8] for a similar
industrial ring catalyst -- though here applied to the equivalent-slab geometry already
used elsewhere in this paper (characteristic half-thickness L_c = V_p/A_p, Eq. 13),
rather than the full 2-D finite-ring geometry, for tractability. This is flagged
explicitly as the scope of the "rigorous" treatment achieved here; a full 2-D ring
solution is noted as further work.

GOVERNING EQUATIONS (steady state, isothermal pellet -- justified by the Prater-number
check of Section III-C/IV, isobaric):

  Stefan-Maxwell flux-composition relations, for species i in a 4-component mixture
  (SO2, O2, SO3, N2), i = 1..3 (the fourth, N2, is linearly dependent):

      dx_i/dz = sum_{j != i} (x_i N_j - x_j N_i) / (C_t D_ij)

  Steady-state species flux divergence (reaction source/sink):

      dN_i/dz = rho_p nu_i r(x_1,x_2,x_3,T)

  with stoichiometric coefficients nu_SO2=-1, nu_O2=-1/2, nu_SO3=+1 (Eq. 1), and r(.) the
  INTRINSIC rate law of Eq. (7)-(8) (refitted Hougen-Watson kinetics).

  By symmetry (no reaction source for N2, and N_N2=0 at the z=0 symmetry plane), N_N2=0
  everywhere, leaving a well-posed system of 6 first-order ODEs (3 mole fractions + 3
  fluxes) in z in [0, L_c], with boundary conditions:

      z=0 (pellet centre / symmetry plane):   N_SO2 = N_O2 = N_SO3 = 0
      z=L_c (external pellet surface):         x_i = x_i,bulk  (no external film
                                                resistance assumed, as elsewhere in
                                                this paper)

  Solved via scipy.integrate.solve_bvp (collocation BVP solver).

  The resulting pellet-averaged effectiveness factor is

      eta_rigorous = N_SO2(z=L_c) / (L_c . rho_p . r(x_bulk, T))

  i.e. the actual (diffusion-limited) SO2 consumption flux into the pellet, divided by
  the flux that would occur if the whole pellet interior were at bulk conditions.

Binary diffusivities: Fuller-correlation estimates (maxwell_stefan/fuller_diffusivities.py)
for all six species pairs, calibrated to the one literature Maxwell-Stefan value
available (D(SO2-N2) = 3.4183e-5 m2/s at 720 K, 1 atm, Gomez-Garcia et al. [ref 8]).

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np
from scipy.integrate import solve_bvp
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kinetics"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reactor"))
from fuller_diffusivities import D_fuller_calibrated
import effectiveness_factor as ef
from kinetics_models import rate_hougen_watson

SPECIES = ["SO2", "O2", "SO3", "N2"]
NU = {"SO2": -1.0, "O2": -0.5, "SO3": 1.0, "N2": 0.0}
THETA = np.load(os.path.join(os.path.dirname(__file__), "..", "kinetics", "hw_theta_bestfit.npy"))

LC = ef.LC                      # m, same equivalent-slab half-thickness as Eq. (13)
EPS_BED = ef.EPS_BED


def binary_D_matrix(T, P_atm):
    """4x4 matrix of EFFECTIVE Stefan-Maxwell binary diffusivities [m2/s] at pellet T, P.

    Inside a porous pellet, diffusion occurs only through the pore void fraction and along
    tortuous paths, so every molecular binary diffusivity is multiplied by the same
    structural factor eps_p/tau used in Eq. (14) of the simplified model (effective
    Stefan-Maxwell / bulk-diffusion-regime treatment; Knudsen contributions neglected,
    as in the simplified model). Omitting this factor would make the rigorous and
    simplified models inconsistent with each other (an earlier version of this module did
    so; corrected)."""
    D = np.zeros((4, 4))
    struct = ef.EPS_P / ef.TAU
    for i, a in enumerate(SPECIES):
        for j, b in enumerate(SPECIES):
            if i != j:
                D[i, j] = struct * D_fuller_calibrated(a, b, T, P_atm)
    return D


def solve_pellet(T, P_atm, x_bulk, rho_bulk):
    """
    Solves the Stefan-Maxwell reaction-diffusion BVP for one bed condition.

    Parameters
    ----------
    T : pellet (isothermal) temperature [K]
    P_atm : total pressure [atm]
    x_bulk : dict with SO2, O2, SO3, N2 bulk mole fractions (sum to 1)
    rho_bulk : catalyst bulk (bed) density [kg/m3]

    Returns dict with eta_rigorous, the solve_bvp solution object, and z/x/N profiles.
    """
    Ct = P_atm * 101325.0 / (8.314 * T)          # mol/m3, ideal gas
    Dij = binary_D_matrix(T, P_atm)
    rho_p = rho_bulk / (1 - EPS_BED)

    xb = np.array([x_bulk["SO2"], x_bulk["O2"], x_bulk["SO3"]])

    def rate_local(x1, x2, x3):
        x4 = np.maximum(1.0 - x1 - x2 - x3, 1e-9)
        pS2, pO2, pS3 = x1 * P_atm, x2 * P_atm, x3 * P_atm
        return rate_hougen_watson(THETA, T, np.maximum(pS2, 1e-12), np.maximum(pO2, 1e-12), pS3)

    def odes(z, y):
        x1, x2, x3, N1, N2, N3 = y
        x4 = np.maximum(1.0 - x1 - x2 - x3, 1e-6)
        x = [x1, x2, x3, x4]
        N = [N1, N2, N3, np.zeros_like(z)]
        dxdz = []
        for i in range(3):     # SO2, O2, SO3 (N2 row is dependent, skipped)
            s = np.zeros_like(z)
            for j in range(4):
                if j == i:
                    continue
                s = s + (x[i] * N[j] - x[j] * N[i]) / (Ct * Dij[i, j])
            dxdz.append(s)
        r = rate_local(x1, x2, x3)
        dNdz = [rho_p * NU["SO2"] * r, rho_p * NU["O2"] * r, rho_p * NU["SO3"] * r]
        return np.vstack(dxdz + dNdz)

    def bc(ya, yb):
        # ya = values at z=0 (centre): fluxes = 0
        # yb = values at z=Lc (surface): mole fractions = bulk
        return np.array([ya[3], ya[4], ya[5], yb[0] - xb[0], yb[1] - xb[1], yb[2] - xb[2]])

    z = np.linspace(0, LC, 40)
    # initial guess: mole fractions flat at bulk, fluxes ramping linearly from 0 to an
    # estimate from the simplified (pseudo-first-order) model, for faster convergence
    r_bulk = rate_local(xb[0], xb[1], xb[2])
    N_SO2_guess = LC * rho_p * r_bulk
    y0 = np.zeros((6, z.size))
    y0[0] = xb[0]; y0[1] = xb[1]; y0[2] = xb[2]
    y0[3] = N_SO2_guess * (z / LC)
    y0[4] = 0.5 * N_SO2_guess * (z / LC)
    y0[5] = -N_SO2_guess * (z / LC)

    sol = solve_bvp(odes, bc, z, y0, max_nodes=20000, tol=1e-6, verbose=0)

    # N_SO2 at the surface is NEGATIVE in this z-convention (z increases from pellet
    # centre to surface, so SO2 flowing INTO the pellet -- from high concentration at
    # the surface toward the depleted centre -- is a flux in the -z direction); the
    # consumption rate (and hence eta) is therefore -N_SO2(surface).
    N_SO2_surface = sol.y[3, -1]
    eta_rigorous = -N_SO2_surface / (LC * rho_p * r_bulk) if r_bulk > 0 else np.nan
    return dict(sol=sol, eta_rigorous=eta_rigorous, r_bulk=r_bulk, success=sol.success,
                rho_p=rho_p, Ct=Ct)


if __name__ == "__main__":
    from kinetics_models import partial_pressures
    points = [(420, 0.01), (480, 0.20), (550, 0.45), (600, 0.62), (450, 0.85), (430, 0.95)]
    print(f"{'T(C)':>6} {'X':>5} {'eta_simplified':>15} {'eta_rigorous(M-S)':>18} {'ratio':>7} {'bvp_ok':>7}")
    for Tc, Xc in points:
        Tk = Tc + 273.15
        a, b, c = partial_pressures(10.44, 10.56, Xc * 100, 1.184)
        tot = a + b + c + (1.184 - a - b - c)
        x_bulk = dict(SO2=a / 1.184, O2=b / 1.184, SO3=c / 1.184)
        x_bulk["N2"] = 1 - x_bulk["SO2"] - x_bulk["O2"] - x_bulk["SO3"]
        r = rate_hougen_watson(THETA, Tk, a, b, c)
        C_SO2 = a * 101325.0 / (8.314 * Tk)
        eta_simple, _ = ef.effectiveness_factor(r, C_SO2, Tk, 1.184, 600.0)
        out = solve_pellet(Tk, 1.184, x_bulk, 600.0)
        print(f"{Tc:6d} {Xc:5.2f} {eta_simple:15.4f} {out['eta_rigorous']:18.4f} "
              f"{out['eta_rigorous']/eta_simple:7.2f} {str(out['success']):>7}")
