# Independent thermodynamics check with Cantera NASA-7 (NOT in the paper yet)

Scripts: validation/cantera_energy_balance_check.py, sensitivity/thermo_basis_sensitivity.py

## Findings (current repository basis vs NASA-7 polynomials from Cantera's nasa_gas.yaml)
1. Heat capacities: SO3 polynomial (Felder form used in the original report) is ~8% high at 600 C (79.9 vs 74.1 J/mol/K); N2, O2, SO2 within a few %.
2. Reaction enthalpy SO2 + 1/2 O2 -> SO3: repo -98.28 (25 C) vs NASA-7 -98.93 kJ/mol; at 600 C repo about -95.6 vs NASA-7 about -98.1 kJ/mol (2.5% too small).
3. Equilibrium constant, Eq. (5) exp(-10.68+11300/T): lower than NASA-7 by 20% at 400 C, 15% at 450 C, 11% at 500 C, 7% at 550 C, 4% at 600 C, 1% at 650 C. The enthalpy implied by Eq. (5) (R x 11300 = 94 kJ/mol) is inconsistent with the energy balance's -98.28 kJ/mol (the model is not thermodynamically self-consistent).
   Equilibrium conversion of the feed (1.184 atm) is lower with Eq. (5) by 0.4-0.9 pp at 450-600 C.
4. Adiabatic outlet temperature, baseline bed 1 (Tin 420 C), X=0.65: repo 612.4 C vs NASA-7 616.9 C (about 4.5 K lower).
5. Mounaam 2021 Table 4 (reported by a simulator): repo model within 1.5 K; NASA-7 model about +3 K high in bed 1; Mounaam 2020 values differ by up to ~10 K from both. => the earlier "within 1.5 K" is partly a shared-basis coincidence; honest statement: agreement within a few K depending on the enthalpy basis.

## Effect on design results (simplified eta, four fixed designs)
| case | baseline X / Tmax | Table IV opt X / Tmax | practical Tin<=480 X / Tmax | practical Tin<=450 X / Tmax |
| 0 current basis | 0.9531 / 620.3 | 0.9803 / 649.9 | 0.9885 / 638.1 | 0.9858 / 635.4 |
| 1 NASA Cp + dH | 0.9534 / 622.8 | 0.9802 / 652.4 | 0.9883 / 640.5 | 0.9860 / 637.8 |
| 2 + NASA Kp (theta unchanged) | 0.9554 / 623.7 | 0.9814 / 652.7 | 0.9895 / 641.0 | 0.9865 / 638.3 |
| 3 + NASA Kp, theta refitted | 0.9559 / 623.7 | 0.9832 / 652.7 | 0.9903 / 641.0 | 0.9877 / 638.3 |
- Conversion changes by <=0.3 pp; maximum bed temperature rises by about 2.5-3.5 K. The 630 C and 650 C temperature limits therefore have no real margin below about +-3-4 K of thermodynamic-basis uncertainty (Table IV optimum would exceed its own 650 C limit).
- Refit of the Hougen-Watson kinetics with the NASA-7 Kp: theta = [21.095, 15089, 1.511] (old [20.084, 14387, 1.457]); RMS log error 0.547 versus 0.629 -- a better fit to the same lab data (Ea 125.5 vs 119.6 kJ/mol).

## Options before the final paper
A. Keep the current basis, report this sensitivity (<=0.3 pp in X, +3 K in Tmax) and the Kp inconsistency as a limitation.
B. Switch the whole model to NASA-7 thermodynamics (Cp, dH, Kp), refit kinetics (case 3), rebuild the rigorous-eta surrogate, and rerun all optimisations (roughly 1 h compute) -- cleaner and more defensible; all quoted numbers change slightly.
