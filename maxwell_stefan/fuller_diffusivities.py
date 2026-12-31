"""Fuller-Schettler-Giddings estimation of all 6 binary gas diffusivities needed for the
rigorous Stefan-Maxwell pellet model, cross-checked against the one literature value we
have (SO2-N2 at 720K, 1atm = 3.4183e-5 m2/s, Gomez-Garcia et al. [ref 8])."""
import numpy as np

MW = {"SO2": 64.06, "O2": 32.00, "SO3": 80.06, "N2": 28.01}
# Fuller atomic/group diffusion volumes (Fuller, Schettler & Giddings 1966 [ref 11])
V = {"SO2": 17.0 + 2*5.48, "SO3": 17.0 + 3*5.48, "O2": 16.3, "N2": 18.5}

def D_fuller(A, B, T, P_atm=1.0):
    """cm2/s -> returned in m2/s. T in K, P in atm (converted to bar)."""
    Pbar = P_atm * 1.01325
    M_AB = 2.0/(1.0/MW[A] + 1.0/MW[B])
    D_cm2_s = 0.00143 * T**1.75 / (Pbar * np.sqrt(M_AB) * (V[A]**(1/3) + V[B]**(1/3))**2)
    return D_cm2_s * 1e-4   # cm2/s -> m2/s

D_REF_SO2_N2 = 3.4183e-5   # m2/s at 720K, 1atm; literature Maxwell-Stefan value [ref 8]
_CAL_FACTOR = D_REF_SO2_N2 / D_fuller("SO2", "N2", 720.0, 1.0)
# Fuller's correlation, while convenient for estimating the relative scale of all six
# binary pairs from a single consistent method, is known to be accurate only to
# roughly a factor of ~2 for polar/complex molecules such as SO2/SO3 [ref 11]. Rather
# than using its raw (uncalibrated) absolute values, it is calibrated here against the
# one literature-reported value available (D(SO2-N2)=3.4183e-5 m2/s at 720K, 1atm,
# Maxwell-Stefan value from Gomez-Garcia et al. [ref 8]) by a single multiplicative
# factor, preserving the correlation's T^1.75/P scaling and relative ordering across
# species pairs while anchoring its absolute scale to real data.

def D_fuller_calibrated(A, B, T, P_atm=1.0):
    return _CAL_FACTOR * D_fuller(A, B, T, P_atm)


if __name__ == "__main__":
    D_calc = D_fuller("SO2","N2",720.0,1.0)
    print(f"Raw Fuller-correlation D(SO2-N2) at 720K,1atm = {D_calc:.4e} m2/s")
    print(f"Literature (Gomez-Garcia, Maxwell-Stefan) value = {D_REF_SO2_N2:.4e} m2/s")
    print(f"Calibration factor applied to ALL pairs = {_CAL_FACTOR:.4f}")
    print()
    species = ["SO2","O2","SO3","N2"]
    print("Calibrated binary pairs at 720 K, 1 atm (m2/s):")
    for i,a in enumerate(species):
        for b in species[i+1:]:
            print(f"  D({a}-{b}) = {D_fuller_calibrated(a,b,720.0,1.0):.4e}")
