# study2: code for the revised paper

`run_all.py` regenerates every number (about 13 min on 2 cores), `figures.py` draws Figs. 1-6 from `results/`.

    pip install numpy scipy pandas matplotlib numba
    python run_all.py
    python plant_check.py
    python figures.py

| File | Content |
|---|---|
| core.py | reactor model, rate laws, generalised-modulus effectiveness factor, Ergun (Eqs. 1-5) |
| validate_eta.py | Eq. 5 against the Stefan-Maxwell solver in ../maxwell_stefan |
| opt.py | minimum-catalyst design, nominal and robust (Eq. 7) |
| run_all.py | fit, bootstraps, checks, benchmark weighting (Eq. 6), designs, sensitivity |
| plant_check.py | blind comparison with J Plant and the Gomez-Garcia converter (Section 4.7), about 6 min |
| results/ | results.json (all values), design_table.csv, ensembles.npz, test_conversions.npz |
| SOURCES.md | what was taken from each industrial source, and how far it was read |

The folders outside `study2` hold the earlier analysis (NASA-7 basis after "option B"; the old basis is in `legacy_results`).
`study2` uses from them only the laboratory data, the thermodynamic constants, the diffusivities, the fit helpers and the Stefan-Maxwell solver.
