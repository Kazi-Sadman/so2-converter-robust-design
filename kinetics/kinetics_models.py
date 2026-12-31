"""
kinetics/kinetics_models.py

Rate-law forms for catalytic SO2 oxidation (SO2 + 1/2 O2 <-> SO3 over V2O5) compared in
Table II and Fig. 2 of the paper. Implements paper Eqs. (5)-(9).

    Eq. (5)  Kp(T)      = exp(a + b/T + c ln T)  (NASA-7 derived; reactor/thermo_nasa.py)   equilibrium constant
    Eq. (6)  phi         = pSO3 / (Kp . pSO2 . sqrt(pO2))              approach to equilibrium
    Eq. (7)  r_HW         = k . pO2 . pSO2 . (1-phi) / (1 + K.pSO3)^2   Hougen-Watson form
    Eq. (8)  k = exp(theta0 - theta1/T), K = exp(theta2)                Arrhenius parameters
    Eq. (9)  r_Calderbank = (k1.pSO2.pO2 - k2.pSO3.sqrt(pO2)) / sqrt(pSO2)   original-report form

All rates are returned in mol SO2 / (kg catalyst . s) unless noted otherwise; all partial
pressures p are in atm; T is in Kelvin.

References (see paper reference list):
    [5] Doering, Unland & Berkel (1988) - source of the fitting data.
    [6] Calderbank (1952)              - original-report rate law (Eq. 9).
    Eklund-type form as tabulated in Zaker (2020) thesis (see data/doering_data.py header).

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np


import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reactor"))
from thermo_nasa import equilibrium_constant, legacy_equilibrium_constant   # Eq. (5), NASA-7 derived


def partial_pressures(ys, yo, X, Pt):
    """
    Partial pressures of SO2, O2, SO3 [atm] for a feed of ys mol% SO2, yo mol% O2
    (balance inert) at fractional SO2 conversion X (0-100 scale, matching the data table)
    and total pressure Pt [atm]. Accounts for the 2:1 mole change of the reaction via the
    denominator (100 - 0.005 . ys . X).
    """
    den = 100.0 - 0.005 * ys * X
    pS2 = (ys - 0.01 * ys * X) / den * Pt
    pO2 = (yo - 0.005 * ys * X) / den * Pt
    pS3 = 0.01 * ys * X / den * Pt
    return pS2, pO2, pS3


def rate_calderbank(T, pS2, pO2, pS3, unit_factor=1000.0):
    """
    Eq. (9): original-report (Calderbank, 1952 [ref 6]) rate law.
    k1 = exp(12.07 - 31000/(R.T)), k2 = exp(22.75 - 53600/(R.T)), R = 1.987 cal/(mol.K).
    `unit_factor` converts the raw (kmol/(kg.h)-scale) expression to mol/(kg.s); the value
    1000.0 reproduces exactly the constants as used in the original design report.
    """
    R = 1.987
    k1 = np.exp(12.07 - 31000.0 / (R * T))
    k2 = np.exp(22.75 - 53600.0 / (R * T))
    r = (k1 * pS2 * pO2 - k2 * pS3 * np.sqrt(np.maximum(pO2, 0.0))) / np.sqrt(np.maximum(pS2, 1e-12))
    return r * unit_factor


def rate_hougen_watson(theta, T, pS2, pO2, pS3):
    """
    Eqs. (6)-(8): refitted Hougen-Watson-type rate law (selected model, Table II).
    theta = [theta0, theta1, theta2] with k = exp(theta0 - theta1/T), K = exp(theta2).
    Returns rate in mol SO2 / (kg cat . s).
    """
    k = np.exp(theta[0] - theta[1] / T)
    Kp = equilibrium_constant(T)
    phi = pS3 / (Kp * np.maximum(pS2, 1e-12) * np.sqrt(np.maximum(pO2, 1e-12)))
    return k * pO2 * pS2 * (1.0 - phi) / (1.0 + np.exp(theta[2]) * pS3) ** 2


def rate_eklund(theta, T, pS2, pO2, pS3):
    """Alternative refit form (Table II, 'Eklund-type'); retained for comparison only."""
    k = np.exp(theta[0] - theta[1] / T)
    Kp_e = equilibrium_constant(T)
    return k * np.sqrt(pS2 / np.maximum(pS3, 1e-12)) * (pO2 - (pS3 / (Kp_e * pS2)) ** 2)
