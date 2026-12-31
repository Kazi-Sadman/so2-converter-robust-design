# Literature comparison notes (NOT in the paper yet) -- written after reading sources; re-verify every row against the PDFs before use

## Reading status
| Source | What was actually read | Confidence |
|---|---|---|
| Zaker, Fauteux-Lefebvre, Thibault, Processes 9(6):1072 (2021) [ref 4] | full text (semantic-scholar PDF) | high for the rows below, but my notes are from reading, re-check numbers |
| Kiss, Bildea, Grievink, Chem. Eng. J. 158:241 (2010) [ref 3] | full text (earlier session, academia mirror) | high for model structure; details re-check |
| Gomez-Garcia et al., Chem. Eng. J. 282:101 (2015) [ref 8] | full text (earlier session, academia mirror) | medium-high |
| Mounaam et al., ASTESJ 6(2):122 (2021) [ref 9] | full text (open access) | high |
| Sorensen, Mollerhoj, Christensen, Chem. Eng. J. 278:421 (2015) | abstract/snippets only | LOW |
| Tejeda-Iglesias, Szuba, Koniuch, Ricardez-Sandoval, Ind. Eng. Chem. Res. 57:8253 (2018) | title + bibliographic page + search snippet only | LOW -- its "under uncertainty" treatment was NOT read |

## Zaker et al. 2021 (closest prior work) versus this work
| Aspect | Zaker et al. [4] (as read) | This work |
|---|---|---|
| Kinetics | Compared 4 published rate models against Doering lab data (RSS); selected Collina; used as published; no refit, no parameter uncertainty | Refit of a Hougen-Watson form to the same lab data (104 pts) with bootstrap uncertainty; cross-check against a plant-fitted rate [3]. NOTE: I could not reproduce Collina's printed constants against the Doering data (see earlier session), so the claim is about my refit, not about Collina being wrong |
| Mass transfer | No explicit effectiveness factor; states the chosen kinetics embed heat/mass-transfer effects (explicit modelling choice) | Explicit eta (simplified Thiele; rigorous Stefan-Maxwell on equivalent slab); double-counting check against an apparent (plant-fitted) rate |
| Objectives | 3: conversion, SO3 productivity, catalyst weight | 2: SO2 slip (1-X) and catalyst mass; dP, T_max, equilibrium margin as constraints |
| Constraints | None stated (bounds only: T 600-900 K, bed length 0.02-2 m) | T_max, dP, outlet approach to equilibrium, minimum bed length, inlet-T bound (assumed values) |
| Decision ranking | Net Flow Method with decision-maker thresholds | None (Pareto fronts and fixed-target tables) |
| Configurations studied | 11 scenarios (number of beds, intermediate absorption, global vs individual optimisation, ideal max-rate curve) | One configuration (3+1) only -- NARROWER than [4] |
| Uncertainty / sensitivity | None found in the text (only decision-maker weights) | Bootstrap, Monte Carlo, Sobol, scenario-robust optimisation, eta and slope sensitivity |
| Reactor-model validation | Kinetic selection against lab data only; no plant comparison of the reactor model found | Energy balance vs real 4-bed plant (Mounaam), kinetics only cross-checked indirectly |
| Convergence / reproducibility | Not reported (as read) | Hypervolume + 5 seeds |
| Pressure drop | Ergun in the model, not an objective/constraint | Ergun, constraint, blower power |
| Scale | 12 m diameter, 800 mol/s, 1.4 atm inlet, bulk density 256 kg/m3, 10% SO2 | 3 m, ~170 mol/s, 1.184 atm, 600 kg/m3, 10.4% SO2 |

Corrections to the draft improvement list:
- "Single-objective or nominal design" vs "multi-objective" is NOT a valid contrast: [4] is already multi-objective.
- The defensible differences are: refit + parameter-uncertainty propagation, explicit effectiveness factor with the double-counting check, constraint/practicality-based re-optimisation, convergence/reproducibility, and (partial) plant energy-balance validation.
- [4] allows bed lengths 0.02-2 m and describes industrial bed heights in that range, so my minimum bed length of 0.3 m is MY assumption, not an industrial standard; thin beds are not excluded by [4].

## Other sources (what they did, at the confidence stated above)
- Kiss 2010 [3]: dynamic model of a five-pass converter in an industrial DCDA plant; kinetic constants fitted to plant data; no separate effectiveness-factor term; optimisation of operating parameters (abstract reports >40% lower SOx emission).
- Gomez-Garcia 2015 [8]: Maxwell-Stefan heterogeneous model with rigorous pellet treatment (ring geometry) of an industrial multi-bed converter, compared with plant data (Olson); reports an effectiveness-factor profile along bed 1.
- Mounaam 2021 [9]: Unisim digital twin of a 4-bed converter validated against live plant data (R^2 0.97-0.98).
- Sorensen 2015: dynamic models for SO2 reactors/WSA plants; snippet states the steady-state rate model is valid only over 390-440 C (supports the extrapolation concern).
- Tejeda-Iglesias/Szuba 2018: plant-level Aspen Plus model with plant-data validation and optimisation under uncertainty -> uncertainty-aware optimisation exists in the literature at plant level; any novelty claim must be limited to the converter-bed, lab-kinetics-bootstrap setting AND only after reading that paper.

## Still to do before any novelty claim
- Read Sorensen 2015 and Szuba 2018 (paywalled -- need institutional access or author copy).
- Do a systematic search for converter-bed optimisation with kinetic-parameter uncertainty.
