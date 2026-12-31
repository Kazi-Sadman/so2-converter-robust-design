# Step 3: search for a second independent industrial dataset -- outcome (NOT in the paper yet)

## Result: no clean, independent, numeric plant dataset was found.

| Candidate | Finding | Usable? |
|---|---|---|
| Mounaam et al. 2021 (ASTESJ), Table 4 | 4-bed OCP (Morocco) converter. Table 4 holds STEADY-STATE SIMULATION results (Unisim) that the authors validated against plant data (R^2 0.97-0.98). Our forward energy balance matches all 4 outlet temperatures within 1.5 K | Yes, but it is a plant-validated SIMULATOR output, not raw plant measurements |
| Mounaam et al. 2020 (SIMULTECH, scitepress 98323) | SAME plant, same group, same feed (10.87% SO2, 9.7% O2, 79.16% N2, 0.27% SO3). Text values: Tin 440/440/440/400 C, Tout 643/527/462/404 C, cumulative X 63.43/89.95/96.54/99.97 %. Plant comparison shown only graphically | Not independent. Its numbers disagree with the 2021 table (bed-1 outlet 643 vs 634.7 C) |
| Leiva et al. 2020 (J. Sensors, 10.1155/2020/8873039) | Chilean plant, 4 beds, inlet 420 C, cumulative X 60.4/87.1/95.2/99.85 %. Bed temperatures only as qualitative levels in the extracted text; tables not extractable; model validated against company DESIGN data; raw data only on request | Only the conversion profile; no numeric temperatures |
| Olson 1950 via Gomez-Garcia 2015 | bed-1 inconsistent with the energy balance (~70 K) and implausible flow | No (documented negative result) |
| Textbook-type tables (Davenport & King; HYSYS V8.8 paper) | design examples (e.g. 422->624 C, 67%...), not plant measurements | Only as typical-design reference |
| Kiss 2010, Sorensen 2015, Szuba 2018 | plant data shown in figures / paywalled | Not extractable |

## Energy-balance forward check of the two sibling Mounaam papers (same model, Eqs. 3-4)
| bed | 2021 table: Tin / Tout rep / model / diff | 2020 text: Tin / Tout rep / model / diff |
| 1 | 440 / 634.7 / 633.2 / -1.5 K | 440 / 643 / 633.2 / -9.8 K |
| 2 | 440 / 522.0 / 521.3 / -0.7 K | 440 / 527 / 521.2 / -5.8 K |
| 3 | 440 / 460.5 / 460.3 / -0.2 K | 440 / 462 / 460.3 / -1.7 K |
| 4 | 390 / 403.8 / 403.8 / 0.0 K | 400 / 404 / 414.0 / +10.0 K |
=> the 2021 set is consistent with our enthalpy basis; the 2020 set from the same plant is not (up to 10 K). Neither is a raw plant measurement series.

## Consequences for the paper (to fix when writing)
- Table VI / Section IV-E must NOT call Mounaam's Table 4 "real plant data". Wording should be: "results of a simulator that the authors validated against plant measurements". Our check is therefore agreement of our energy balance with a plant-validated simulator, partly a consistency check of enthalpy bases (their reaction enthalpy ~98.9 kJ/mol vs our 98.28 kJ/mol), not an independent measurement.
- Mention the 2020/2021 discrepancy as a limitation of the dataset.
- Abstract/Intro/Conclusion currently say "real operating data" / "real-plant validation": soften.
- Possible way forward: ask Mounaam et al. for the raw plant series (they show plant-vs-simulation figures), or use the plant of the supervisor's contacts.
