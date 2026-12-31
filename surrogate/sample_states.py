"""
surrogate/sample_states.py

Samples local reactor states (T, p_SO2, p_O2, p_SO3) spanning everything the 3+1-bed converter
can visit (bed 1-3 gas of feed composition, and bed-4 gas after interpass SO3 removal), and
evaluates BOTH the simplified effectiveness factor (Eqs. 11-15) and the rigorous Stefan-Maxwell
effectiveness factor (Eqs. 21-23) at each. Output is the training/validation set for the
rigorous-eta surrogate (surrogate/build_surrogate.py).

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np, os, sys, time
HERE = os.path.dirname(__file__)
for sub in ("reactor", "kinetics", "maxwell_stefan"):
    sys.path.insert(0, os.path.join(HERE, "..", sub))
from reactor_model import FEED, SO2_0, adiabatic_temperature
import effectiveness_factor as ef
from kinetics_models import equilibrium_constant, rate_hougen_watson
from ms_pellet_model import solve_pellet

THETA = np.load(os.path.join(HERE, "..", "kinetics", "hw_theta_bestfit.npy"))
P = 1.184
RHO_B = 600.0


def draw_states(n, rng, bed4_fraction=0.25):
    states = []
    while len(states) < n:
        bed4 = rng.random() < bed4_fraction
        n0 = {k: np.array([v]) for k, v in FEED.items()}
        if bed4:
            X3 = rng.uniform(0.88, 0.995)
            xi3 = X3 * SO2_0
            n0 = {"SO2": n0["SO2"] - xi3, "O2": n0["O2"] - 0.5 * xi3, "SO3": (n0["SO3"] + xi3) * 0.01, "N2": n0["N2"]}
            Tin = rng.uniform(390, 480); xmax = n0["SO2"][0]
            xi = rng.uniform(0.0, 0.97) * xmax
        else:
            Tin = rng.uniform(395, 480); xi = rng.uniform(0.002, 0.96) * SO2_0
        T, nn = adiabatic_temperature(n0, np.array([Tin]), np.array([xi]))
        tot = sum(v[0] for v in nn.values())
        pS2, pO2, pS3 = [P * nn[k][0] / tot for k in ("SO2", "O2", "SO3")]
        Tk = T[0] + 273.15
        if Tk > 915 or pS2 < 1e-5 or pO2 < 1e-4:
            continue
        phi_eq = pS3 / (equilibrium_constant(Tk) * pS2 * np.sqrt(pO2))
        if phi_eq > 0.97:
            continue
        states.append((Tk, pS2, pO2, pS3, phi_eq, float(bed4)))
    return np.array(states)


def evaluate(states):
    out = []
    for Tk, pS2, pO2, pS3, phi_eq, b4 in states:
        r = float(rate_hougen_watson(THETA, Tk, pS2, pO2, pS3))
        if r <= 0:
            continue
        C = pS2 * 101325.0 / (8.314 * Tk)
        e_s, phiT = ef.effectiveness_factor(r, C, Tk, P, RHO_B)
        xb = dict(SO2=pS2 / P, O2=pO2 / P, SO3=pS3 / P); xb["N2"] = 1 - sum(xb.values())
        try:
            res = solve_pellet(Tk, P, xb, RHO_B)
        except Exception:
            continue
        if not res["success"] or not np.isfinite(res["eta_rigorous"]):
            continue
        out.append((Tk, pS2, pO2, pS3, phi_eq, b4, float(phiT), float(e_s), float(res["eta_rigorous"])))
    return np.array(out)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    rng = np.random.default_rng(2026)
    st = draw_states(n, rng)
    t0 = time.time()
    data = evaluate(st)
    print(f"{len(data)}/{n} states solved in {time.time()-t0:.1f}s ({(time.time()-t0)/max(len(data),1):.3f}s each)")
    np.save(os.path.join(HERE, f"states_{n}.npy"), data)
