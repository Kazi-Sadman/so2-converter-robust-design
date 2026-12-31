"""
sensitivity/high_T_kinetics.py

Quantifies the extrapolation uncertainty of the refitted intrinsic kinetics. The laboratory data
(Doering et al.) cover 361-404 C (634-677 K), while every bed of the converter operates above 404 C
(bed inlets 420-480 C, outlets up to ~630 C). Without new data, this script answers four questions:

 A. Parametric band: how wide is the 5-95% bootstrap prediction band of the rate versus temperature, inside
    and outside the data range?
 B. Model-form spread: how different are the predictions of alternative kinetic forms (two other refitted
    structures, the plant-fitted Kiss et al. rate, the report's Calderbank rate) at 450-620 C?
 C. Extrapolation skill: if the model is fitted on the lower-temperature half of the data only, how well does
    it predict the upper-temperature half?
 D. Design impact: how much does the overall conversion of the baseline and the optimised designs change
    if (i) the activation-energy slope is changed while the rate at the centre of the data range is held fixed
    (a pure extrapolation perturbation), and (ii) the kinetic form is changed?

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np, os, sys
from scipy.optimize import least_squares
HERE = os.path.dirname(__file__)
for sub in ("data", "kinetics", "reactor", "surrogate", "maxwell_stefan", "optimization"):
    sys.path.insert(0, os.path.join(HERE, "..", sub))
from doering_data import T as T_data, P as P_data, ys, yo, X as X_data, r_exp
from kinetics_models import partial_pressures, equilibrium_constant, rate_hougen_watson, rate_calderbank
from kiss2010_kinetics import rate_kiss2010
from fit_kinetics import usable_points, fit as fit_hw
from monte_carlo_uncertainty import fit_mvn_to_bootstrap
import effectiveness_factor as ef

THETA = np.load(os.path.join(HERE, "..", "kinetics", "hw_theta_bestfit.npy"))
P_REACTOR, RHO_B = 1.184, 600.0
T_REF_K = 660.0      # approx. centre of the lab-data temperature range (634-677 K)


# ---- alternative refitted forms (same data, same log-rate objective) ----
def rate_M1(th, T, pS2, pO2, pS3):      # Calderbank-type structure, thermodynamically consistent
    k = np.exp(th[0] - th[1] / T); phi = pS3 / (equilibrium_constant(T) * pS2 * np.sqrt(pO2))
    return k * np.sqrt(pS2) * pO2 * (1 - phi)


def fit_form(fn, idx, pS2, pO2, pS3, th0=(25.0, 20000.0)):
    best = None
    for lnA0 in (0, 10, 20, 27):
        res = lambda th: np.log(np.maximum(fn(th, T_data[idx], pS2[idx], pO2[idx], pS3[idx]), 1e-30)) - np.log(r_exp[idx])
        s = least_squares(res, [lnA0, th0[1]], method="lm", max_nfev=20000)
        sse = np.sum(s.fun ** 2)
        if best is None or sse < best[1]: best = (s.x, sse)
    return best[0]


def state(Xpct):
    return partial_pressures(10.44, 10.56, Xpct, P_REACTOR)


def part_A_B(boots, th_M1):
    Tc = np.array([380, 404, 450, 500, 550, 600, 620.0])
    print("A/B. Rate prediction at fixed gas composition (X = 30% conversion state), relative to best-fit HW rate")
    a, b, c = state(30.0)
    r_best = rate_hougen_watson(THETA, Tc + 273.15, a, b, c)
    R = np.array([rate_hougen_watson(th, Tc + 273.15, a, b, c) for th in boots]) / r_best
    lo, hi = np.percentile(R, [5, 95], axis=0)
    print(f"{'T(C)':>6} {'in data range':>14} {'bootstrap 5%':>13} {'bootstrap 95%':>14} {'95/5 width':>11} "
          f"{'M1 refit':>9} {'Kiss':>7} {'Calderbank(report)':>19}")
    out = []
    for i, t in enumerate(Tc):
        Tk = t + 273.15
        m1 = rate_M1(th_M1, Tk, a, b, c) / r_best[i]
        ks = rate_kiss2010(Tk, a, b, c) / r_best[i]
        cb = rate_calderbank(Tk, a, b, c, unit_factor=1000.0) / r_best[i]
        print(f"{t:6.0f} {'yes' if 361 <= t <= 404 else 'NO':>14} {lo[i]:13.2f} {hi[i]:14.2f} {hi[i]/lo[i]:11.2f} {m1:9.2f} {ks:7.2f} {cb:19.2f}")
        out.append((t, lo[i], hi[i], m1, ks, cb))
    return np.array(out)


def part_C(idx, pS2, pO2, pS3):
    print("\nC. Extrapolation skill: fit on the lower-temperature part of the data, predict the upper part")
    split = 653.0
    lowset = idx[T_data[idx] <= split]; highset = idx[T_data[idx] > split]
    th_low, _ = fit_hw(lowset, pS2, pO2, pS3, list(THETA))
    def rms(th, ii):
        r = rate_hougen_watson(th, T_data[ii], pS2[ii], pO2[ii], pS3[ii]); return np.sqrt(np.mean((np.log(np.maximum(r, 1e-30)) - np.log(r_exp[ii])) ** 2))
    print(f"  fit set: {len(lowset)} points (T <= {split-273.15:.0f} C); prediction set: {len(highset)} points (T > {split-273.15:.0f} C, up to {T_data[highset].max()-273.15:.0f} C)")
    print(f"  RMS log-error: fit set (in-sample) = {rms(th_low, lowset):.3f}; prediction set (extrapolated) = {rms(th_low, highset):.3f} "
          f"(factor {np.exp(rms(th_low, highset)):.2f}); same prediction set with the all-data fit = {rms(THETA, highset):.3f}")
    print(f"  fitted activation-energy term theta1: all data {THETA[1]:.0f} K; lower-T subset {th_low[1]:.0f} K ({100*(th_low[1]/THETA[1]-1):+.0f}%)")
    return th_low


def make_designs():
    d = {"baseline": np.array([420, 438, 438, 420, 0.423, 0.714, 1.202, 0.336]),
         "Table IV analogue optimum (X=0.98)": __import__("design_library").table4_optimum()}
    for name, tag in (("practical optimum, Tin<=480 C (rigorous eta)", "practical_rigorous_L0.3_s1"),
                      ("practical optimum, Tin<=450 C (rigorous eta)", "practical_rigorous_L0.3_Tin450_s1")):
        z = np.load(os.path.join(HERE, "..", "optimization", tag + ".npz")); m = (z["Xc"] >= 0.98) & z["feasible"]
        i = np.where(m)[0][np.argmin(z["W"][m])]; d[name] = z["X"][i]
    return d


def part_D(designs, th_M1):
    import reactor_model_rig as rrig
    print("\nD1. Overall conversion of fixed designs when the activation-energy slope theta1 is changed by delta,")
    print("    with the rate at T_ref = %.0f K (centre of the lab data) held fixed (pure extrapolation perturbation)." % T_REF_K)
    print("    Slope of the plant-fitted Kiss et al. rate is 10682 K, i.e. delta = %+.0f%% relative to theta1 = %.0f K." % (100 * (10682 / THETA[1] - 1), THETA[1]))
    deltas = np.array([-0.30, -0.20, -0.10, 0.0, 0.10, 0.20])
    res = {}
    print(f"{'design':50s} " + " ".join(f"{100*d:+4.0f}%".rjust(7) for d in deltas))
    for name, x in designs.items():
        row = []
        for dl in deltas:
            th1 = THETA[1] * (1 + dl); th0 = THETA[0] + (th1 - THETA[1]) / T_REF_K     # k(T_ref) unchanged
            rrig._THETA = np.array([th0, th1, THETA[2]])
            row.append(rrig.simulate_rig(x, "simplified", n_step=300)["X"][0])
        rrig._THETA = THETA.copy()
        res[name] = row
        print(f"{name:50s} " + " ".join(f"{v:7.4f}" for v in row))
    # model-form comparison (no new fitting of beds): HW (with simplified eta), M1 (with simplified eta), Kiss apparent, report Calderbank
    from reactor_model import simulate
    def with_eta(fn):
        def f(Tk, pS2, pO2, pS3, kin):
            r = fn(Tk, pS2, pO2, pS3); C = pS2 * 101325.0 / (8.314 * Tk)
            e, _ = ef.effectiveness_factor(r, C, Tk, P_REACTOR, RHO_B); return e * r
        return f
    forms = {"HW refit + simplified eta (this paper)": with_eta(lambda T, a, b, c: rate_hougen_watson(THETA, T, a, b, c)),
             "M1 (Calderbank-type) refit + simplified eta": with_eta(lambda T, a, b, c: np.maximum(rate_M1(th_M1, T, a, b, c), 0)),
             "Kiss et al. plant-fitted (apparent, no eta)": lambda T, a, b, c, k: rate_kiss2010(T, a, b, c),
             "Calderbank, original report (no eta)": lambda T, a, b, c, k: rate_calderbank(T, a, b, c, unit_factor=1000.0)}
    print("\nD2. Overall conversion of the same designs under different kinetic forms")
    print(f"{'design':50s} " + " | ".join(n[:22] for n in forms))
    res2 = {}
    for name, x in designs.items():
        row = [simulate(x, fn, n_step=300)["X"][0] for fn in forms.values()]
        res2[name] = row
        print(f"{name:50s} " + " | ".join(f"{v:22.4f}" for v in row))
    print("\nE. Exposure: bed temperature windows (C) of the designs versus the lab-data maximum of 404 C")
    for name, x in designs.items():
        r = rrig.simulate_rig(x, "simplified", n_step=300)
        wins = [f"{b['Tin'][0]:.0f}-{b['Tout'][0]:.0f}" for b in r["beds"]]
        print(f"  {name:50s} beds: {', '.join(wins)}")
    return deltas, res, forms, res2


if __name__ == "__main__":
    idx, pS2, pO2, pS3 = usable_points()
    th_M1 = fit_form(rate_M1, idx, pS2, pO2, pS3)
    print(f"Lab data: {T_data.min()-273.15:.0f}-{T_data.max()-273.15:.0f} C, {len(idx)} usable points. "
          f"Activation-energy terms: HW refit {THETA[1]:.0f} K ({THETA[1]*8.314/1000:.0f} kJ/mol), M1 refit {th_M1[1]:.0f} K ({th_M1[1]*8.314/1000:.0f} kJ/mol), "
          f"Kiss 10682 K ({10682*8.314/1000:.0f} kJ/mol)\n")
    mean, cov, boots = fit_mvn_to_bootstrap()
    A = part_A_B(boots, th_M1)
    th_low = part_C(idx, pS2, pO2, pS3)
    designs = make_designs()
    deltas, res, forms, res2 = part_D(designs, th_M1)
    np.savez(os.path.join(HERE, "high_T_results.npz"), A=A, deltas=deltas, designs=list(designs), res=np.array(list(res.values())),
             forms=list(forms), res2=np.array(list(res2.values())), th_M1=th_M1, th_low=th_low)
