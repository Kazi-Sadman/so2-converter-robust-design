> **Current paper:** the code and results are in `study2/` (see `study2/README.md`). The rest of this file describes the earlier analysis.

# Four-Bed Adiabatic SO2 Converter — Design Diagnosis, Kinetics, and Multi-Objective Optimisation

Companion code for the paper *"Diagnosis, Kinetic Re-Validation, and Multi-Objective
Optimisation of a Four-Bed Adiabatic SO2 Converter for a 150 TPD Sulfuric Acid Plant"*
(M. R. Ahmed, KUET, 2026 draft).

This repository reproduces every figure and table in the paper. Equation numbers in the
module docstrings and inline comments refer to the equation numbers in the paper.

## Repository structure

```
data/
    doering_data.py          Eq. (20) fitting data: 105 lab rate measurements (Doering et al. 1988),
                              transcribed from Zaker (2020) PhD thesis, Table 2-3A.
kinetics/
    kinetics_models.py       Rate-law forms compared in Table II (Calderbank, Eklund, Hougen-Watson).
    fit_kinetics.py          Non-linear least-squares refit of the Hougen-Watson model, Eq. (20).
    bootstrap_kinetics.py    300-replicate bootstrap of the refit -> slow/best-fit/fast parameter sets.
    kiss2010_kinetics.py     Independent, plant-fitted kinetics of Kiss et al. (2010) [ref 3].
    validate_effectiveness_factor.py
                              Consistency check: eta * r_intrinsic vs. r_Kiss_apparent (Section IV-B).
reactor/
    reactor_model_rig.py     Reactor model with selectable eta (simplified/rigorous/direct), equilibrium margin and
                              blower power (used by optimize_practical.py).
    reactor_model_reference.py
                              Scalar (LSODA-validated) adiabatic PFR model — used to derive the
                              corrected baseline design (Section IV-A) and Fig. 1.
    reactor_model.py         Vectorised (population-evaluated) adiabatic PFR model — used inside
                              the optimisers. Implements Eqs. (2)-(10).
    reactor_model_eta.py     As above, with the internal-diffusion effectiveness factor of
                              Eqs. (11)-(15) applied to the intrinsic kinetics.
    effectiveness_factor.py  Thiele-modulus effectiveness factor and Prater-number /
                              Anderson-criterion non-isothermal check, Eqs. (11)-(17).
optimization/
    optimize_deterministic.py
                              NSGA-II Pareto optimisation (catalyst mass vs. conversion) with the
                              effectiveness factor, Eq. (18). Produces Fig. 4 / Table III.
    optimize_robust.py       Robust (worst-case-over-kinetic-uncertainty) NSGA-II optimisation,
                              Eq. (19). Produces Fig. 5 / Table IV.
    optimize_practical.py    NSGA-II under practical constraints (T_max 630 C, equilibrium margin, minimum bed
                              depth, inlet-temperature bound) with simplified or rigorous eta (Section IV-K,
                              Tables XII-XIII, Fig. 12). run_practical_all.sh runs the cases used in the paper;
                              analyze_practical.py tabulates them.
validation/
    mounaam2021_validation.py
                              PRIMARY real-plant validation (paper Section IV-E, Tables VI-VII,
                              Fig. 6): forward-checks the reactor energy balance (Eqs. 3-4)
                              against real 4-bed industrial converter data (Mounaam et al. 2021,
                              open access) -- matches all four reported bed outlet temperatures
                              to within 1.5 K (bed 4 exact to 0.0 K).
    industrial_validation.py Secondary, less successful validation attempt against a different
                              real industrial plant data set (Gomez-Garcia et al. 2015 / Olson
                              et al. 1950) -- retained as a documented negative result; see the
                              data-quality caveat in Section IV-K(3) of the paper.
surrogate/
    sample_states.py         Samples local reactor states; evaluates simplified and rigorous eta at each.
    build_surrogate.py       Fits/tabulates the ratio surrogate eta_rigorous/eta_simplified, Eq. (24); validates it.
    validate_in_reactor.py   End-to-end check vs. a Stefan-Maxwell solve at every integration step (Section IV-K).
sensitivity/
    nsga2_convergence.py     Hypervolume convergence + 5-seed reproducibility (Section IV-F, Table VIII, Fig. 7).
    monte_carlo_uncertainty.py
                              1000-sample Monte Carlo kinetic-uncertainty propagation (IV-G, Fig. 8).
    sobol_analysis.py        Global Sobol sensitivity, 6 factors, SALib (IV-H, Table IX, Fig. 9).
    effectiveness_sensitivity.py
                              One-at-a-time +/-20% effectiveness-factor sensitivity (IV-I, Fig. 10).
    rigorous_eta_bounding.py Design-impact bounding study for the rigorous eta (IV-J, Table XI).
maxwell_stefan/
    fuller_diffusivities.py  Six binary diffusivities (Fuller correlation, calibrated to one literature value).
    ms_pellet_model.py       Stefan-Maxwell reaction-diffusion BVP on the equivalent slab, Eqs. (21)-(23)
                              (IV-J, Table X, Fig. 11). NOTE: effective diffusivities include eps_p/tau.
figures/
    generate_all_figures.py  Regenerates Figures 1-5; also runs fig6_mounaam_validation.py.
    fig6_mounaam_validation.py
                              Generates Fig. 6 (the real-plant validation figure) specifically.
requirements.txt
```

## Reproducing the paper's results

```bash
pip install -r requirements.txt

# 1. Kinetics refit + bootstrap (Table II, Fig. 2)
python kinetics/fit_kinetics.py
python kinetics/bootstrap_kinetics.py

# 2. Corrected baseline design + diagnosis figure (Table I, Fig. 1)
python reactor/reactor_model_reference.py

# 3. Three-way kinetics cross-check (Fig. 3)
python kinetics/kiss2010_kinetics.py
python kinetics/validate_effectiveness_factor.py

# 4. Non-isothermal check (Section IV-B)
python reactor/effectiveness_factor.py --check-nonisothermal

# 5. Deterministic optimisation with effectiveness factor (Table III, Fig. 4)
python optimization/optimize_deterministic.py

# 6. Robust optimisation under kinetic uncertainty (Table IV, Fig. 5)
python optimization/optimize_robust.py

# 7. Validate against real industrial plant data (Tables VI-VII, Fig. 6)
python validation/mounaam2021_validation.py

# 8. Verification studies (Sections IV-F to IV-J)
python sensitivity/nsga2_convergence.py          # ~10 min (5 seeds x 100 generations)
python sensitivity/monte_carlo_uncertainty.py
python sensitivity/sobol_analysis.py
python sensitivity/effectiveness_sensitivity.py
python maxwell_stefan/ms_pellet_model.py
python sensitivity/rigorous_eta_bounding.py

# 9. Rigorous-eta surrogate and practical-constraint re-optimisation (Section IV-K)
python surrogate/sample_states.py 4000           # ~40 s
python surrogate/build_surrogate.py              # fits + validates the surrogate
python surrogate/validate_in_reactor.py
sh optimization/run_practical_all.sh             # ~15 min; the T_in<=450 C cases: see the paper / optimize_practical.py args
python optimization/analyze_practical.py

# 10. Regenerate the publication figures
python figures/generate_all_figures.py           # Figs. 1-6
for f in figures/fig7_*.py figures/fig8_*.py figures/fig9_*.py figures/fig10_*.py figures/fig11_*.py figures/fig12_*.py; do (cd figures && python $(basename $f)); done
```

## Notes on provenance

* The converter design being analysed originates from an undergraduate group plant-design
  report (KUET, ChE 4100, 2026, unpublished) [ref 1]; the converter section (Chapter 13)
  was designed individually by the author within that group project.
* All reference literature values (kinetic data, catalyst geometry, diffusivities) are cited
  in the module docstrings and in the paper's reference list; see the paper PDF/DOCX for full
  citations.
* Development of this codebase was carried out by the author with substantial assistance from
  Claude (Anthropic), used under the author's direction; see the paper's Acknowledgment section.

## License

Not yet assigned — choose a license (e.g. MIT) before making the repository public.
