# High-temperature / extrapolation kinetics uncertainty -- results summary (not yet in the paper)

Script: sensitivity/high_T_kinetics.py (numbers below printed by it); figure: figures/fig13_highT_kinetics.py -> Fig13_highT_kinetics.png

## Data coverage versus converter operation
| | Lab data (Doering et al.) | Converter |
|---|---|---|
| Temperature | 362-404 C | beds from 420-480 C up to ~620-650 C (every bed above 404 C) |
| Pressure | 2.5-10 atm | 1.184 atm |
| SO2 conversion of the gas | 94.2-99.9 % (only 1% of points <95%, 7% <97%) | 0 -> 98-99 %; >=95% of the converted SO2 is at X<94% |
| Feed SO2 / O2 | 8.1-13.6 / 7.8-14.4 % | 10.4 / 10.6 % (inside) |
=> the kinetics are extrapolated in temperature, pressure AND conversion (composition), not only in temperature.

## A. Parametric (bootstrap) prediction band, rate relative to best fit, X=30% gas
T(C): 380 / 404 / 450 / 500 / 550 / 600 / 620 ; 95%/5% ratio: 1.95 / 2.15 / 3.0 / 4.8 / 6.8 / 9.6 / 10.7
(5% and 95% at 600 C: 0.32x and 3.04x). Band widens ~5x from the data edge to bed-1 temperatures.

## B. Model-form spread (rate relative to HW best fit, X=30% gas)
T(C):                 380   404   450   500   550   600   620
Kiss plant-fitted:   1.09  0.89  0.63  0.45  0.34  0.26  0.24
Calderbank (report): 0.23  0.25  0.28  0.31  0.35  0.38  0.39
M1 refit (poorer fit, RMS log 0.985 vs 0.629): 0.03 ... 0.65 (unreliable at low conversion; excluded from conclusions)
Activation-energy terms: HW refit 14387 K (120 kJ/mol); Kiss 10682 K (89 kJ/mol, -26%); lower-T-half refit 11370 K (-21%); bootstrap 5-95% about -19%..+18%.

## C. Extrapolation skill (fit T<=380 C, predict 380-404 C)
RMS log error in-sample 0.620; extrapolated 0.696 (factor 2.01); all-data fit on same points 0.630. theta1 changes -21%.

## D1. Overall conversion vs change of slope theta1 (rate at 387 C fixed), simplified eta
| design | -30% | -20% | -10% | 0 | +10% | +20% |
| baseline | 0.9053 | 0.9260 | 0.9422 | 0.9531 | 0.9618 | 0.9687 |
| Table IV optimum | 0.9318 | 0.9550 | 0.9706 | 0.9803 | 0.9853 | 0.9872 |
| practical opt Tin<=480 | 0.9607 | 0.9753 | 0.9838 | 0.9885 | 0.9910 | 0.9921 |
| practical opt Tin<=450 | 0.9547 | 0.9698 | 0.9796 | 0.9858 | 0.9901 | 0.9930 |
(practical optima were found with rigorous eta; their value 0.9885/0.9858 here is with simplified eta, so absolute levels are not comparable to the 0.980 of the paper)
Drop for -10% / -20%: baseline -1.1 / -2.7 pp; Table IV optimum -1.0 / -2.5 pp; practical Tin<=480 -0.5 / -1.3 pp; Tin<=450 -0.6 / -1.6 pp.

## D2. Same designs under different kinetic forms (HW+simplified eta | M1+eta | Kiss apparent | Calderbank report)
baseline 0.9531 | 0.7153 | 0.9941 | 0.9800
Table IV opt 0.9803 | 0.9321 | 0.9894 | 0.9907
practical Tin<=480 0.9885 | 0.9534 | 0.9934 | 0.9946
practical Tin<=450 0.9858 | 0.8701 | 0.9969 | 0.9970
HW+eta is the most conservative of the three well-fitting/plausible forms; M1 is a poor-fitting form.
Eklund-type form is singular at SO3=0 (bed-1 inlet) and was not propagated.

## Interpretation for later writing (honest framing)
- Kinetic uncertainty at design conditions is larger than the in-data bootstrap suggests: band 2x -> 10x, and form-to-form spread 0.24-1.1x.
- The data do not cover low-conversion states or 1.18 atm, so the composition/pressure dependence is also unverified.
- Designs with longer beds/more catalyst (practical optima) are about half as sensitive to the slope as the Table IV optimum.
- Cannot be reduced without new high-T/low-conversion/low-pressure kinetic data.
