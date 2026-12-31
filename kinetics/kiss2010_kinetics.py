"""
kinetics/kiss2010_kinetics.py

Independent, plant-fitted SO2-oxidation kinetics of Kiss, Bildea & Grievink (2010)
[paper ref. 3], used as a cross-check against the laboratory-data refit of
fit_kinetics.py (Section IV-B, Fig. 3).

Rate law (as printed in the source paper; same functional form as Eq. 7 of this paper,
with fixed, plant-fitted constants instead of Arrhenius-refitted ones):

    r = k1.pO2.pSO2.(1 - phi) / [22.414.(1 + K2.pSO2 + K3.pSO3)^2]      kmol/(kg cat . s)
    Kp = exp(-10.68 + 11300/T)                     [same Eq. (5) as used throughout]
    k1 = 2.1125e5 . exp(-10682/T)
    K2 = 14.641 atm^-1,  K3 = 6.5775 atm^-1  (constants, no T-dependence, as reported)

IMPORTANT (Section III-C / IV-B of the paper): the reactor model of Kiss et al. (2010)
contains NO explicit internal-diffusion effectiveness-factor term (confirmed from the
governing equations and nomenclature of that paper) -- these k1/K2/K3 constants were
obtained by directly regressing the reactor model against real plant bed-outlet
temperature/conversion data. They are therefore APPARENT (diffusion-resistance-inclusive)
rate constants, not intrinsic ones. Do NOT apply an additional effectiveness factor on
top of rate_kiss2010() -- see validate_effectiveness_factor.py, which applies eta only to
the intrinsic (Doering-fitted) kinetics of kinetics_models.rate_hougen_watson and cross-
checks the result against this apparent rate as an independent consistency check.

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np


def equilibrium_constant(T):
    """Eq. (5), repeated here for module self-containedness."""
    return np.exp(-10.68 + 11300.0 / T)


def rate_kiss2010(T, pS2, pO2, pS3):
    """Plant-fitted apparent rate [mol SO2 / (kg cat . s)]; T in K, p in atm."""
    k1 = 2.1125e5 * np.exp(-10682.0 / T)
    K2, K3 = 14.641, 6.5775
    Kp = equilibrium_constant(T)
    phi = pS3 / (Kp * np.maximum(pS2, 1e-9) * np.sqrt(np.maximum(pO2, 1e-12)))
    r_kmol_kg_s = k1 * pO2 * pS2 * (1.0 - phi) / (22.414 * (1.0 + K2 * pS2 + K3 * pS3) ** 2)
    return r_kmol_kg_s * 1000.0    # -> mol/(kg cat . s)
