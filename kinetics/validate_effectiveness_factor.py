"""
kinetics/validate_effectiveness_factor.py

Independent consistency check (paper Section IV-B): compares eta(T,X) * r_intrinsic
(the refitted Hougen-Watson kinetics of fit_kinetics.py, with the Thiele-modulus
effectiveness factor of reactor/effectiveness_factor.py applied) against r_Kiss2010
(the independently plant-fitted apparent rate of kinetics/kiss2010_kinetics.py) at six
representative bed operating points spanning the converter's T-X trajectory.

This is NOT a fitting step -- both rates are computed from models that were fitted (or
derived) independently of each other and of this check. Agreement to within the same
order of magnitude is taken as supporting evidence for the effectiveness-factor estimate
(see paper Table, ratio column, Section IV-B).

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reactor"))
sys.path.insert(0, os.path.dirname(__file__))
from kinetics_models import partial_pressures, rate_hougen_watson      # noqa: E402
from kiss2010_kinetics import rate_kiss2010                            # noqa: E402
from effectiveness_factor import effectiveness_factor                  # noqa: E402

REPRESENTATIVE_POINTS = [(420, 0.01), (480, 0.20), (550, 0.45),
                          (600, 0.62), (450, 0.85), (430, 0.95)]
RHO_B = 600.0      # kg/m3, catalyst bulk (bed) density, as used throughout


def main():
    theta = np.load(os.path.join(os.path.dirname(__file__), "hw_theta_bestfit.npy"))
    print(f"{'T(C)':>6} {'X':>5} {'r_intrinsic':>14} {'eta':>7} {'eta*r_intr':>14} "
          f"{'r_Kiss(app.)':>14} {'ratio':>7}")
    for Tc, Xc in REPRESENTATIVE_POINTS:
        Tk = Tc + 273.15
        a, b, c = partial_pressures(10.44, 10.56, Xc * 100, 1.184)
        r_int = rate_hougen_watson(theta, Tk, a, b, c)
        C_SO2 = a * 101325.0 / (8.314 * Tk)
        eta, _ = effectiveness_factor(r_int, C_SO2, Tk, 1.184, RHO_B)
        r_app = rate_kiss2010(Tk, a, b, c)
        print(f"{Tc:6d} {Xc:5.2f} {r_int:14.4e} {eta:7.3f} {eta*r_int:14.4e} "
              f"{r_app:14.4e} {eta*r_int/r_app:7.2f}")


if __name__ == "__main__":
    main()
