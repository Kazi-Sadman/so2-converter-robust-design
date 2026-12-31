"""
sensitivity/sobol_analysis.py

Global (variance-based) Sobol sensitivity analysis [ref] of the overall SO2 conversion
of the corrected baseline design (Section IV-A) to six uncertain inputs spanning both
sources of model uncertainty examined elsewhere in this paper -- the intrinsic kinetic
parameters (theta0, theta1, theta2; Section III-B) and the effectiveness-factor pellet/
bed parameters (eps_p, tau, eps_bed; Section III-C) -- answering the question "which
uncertainty actually matters more for the predicted conversion?"

Method: Saltelli quasi-random sampling (SALib) with N=512 base samples (giving
N*(2k+2)=7168 model evaluations for k=6 factors), first-order (S1) and total-order (ST)
Sobol indices computed from the resulting conversion values. A large gap between ST and
S1 for a factor indicates its effect is substantially through interactions with other
factors rather than on its own.

Reference: I. M. Sobol, "Global sensitivity indices for nonlinear mathematical models
and their Monte Carlo estimates," Math. Comput. Simul., vol. 55, no. 1-3, pp. 271-280,
2001; A. Saltelli et al., "Variance based sensitivity analysis of model output. Design
and estimator for the total sensitivity index," Comput. Phys. Commun., vol. 181, no. 2,
pp. 259-270, 2010.

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reactor"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kinetics"))
from SALib.sample.sobol import sample as saltelli_sample
from SALib.analyze.sobol import analyze as sobol_analyze
from reactor_model import FEED, SO2_0, adiabatic_temperature, CP
from kinetics_models import equilibrium_constant

BASELINE_DESIGN = np.array([420.0, 438.0, 438.0, 420.0, 0.423, 0.714, 1.202, 0.336])
RHO_BULK = 600.0
D_REF, T_REF, OD, ID_, H = 3.4183e-5, 720.0, 13e-3, 5e-3, 14e-3
_Vp = np.pi / 4 * (OD ** 2 - ID_ ** 2) * H
_Ap = np.pi * OD * H + np.pi * ID_ * H + 2 * (np.pi / 4 * (OD ** 2 - ID_ ** 2))
LC = _Vp / _Ap

THETA_BEST = np.load(os.path.join(os.path.dirname(__file__), "..", "kinetics", "hw_theta_bestfit.npy"))

PROBLEM = {
    "num_vars": 6,
    "names": ["theta0", "theta1", "theta2", "eps_p", "tau", "eps_bed"],
    "bounds": [
        [THETA_BEST[0] - 3.0, THETA_BEST[0] + 3.0],       # ~ bootstrap spread (Sec. III-B)
        [THETA_BEST[1] - 2200.0, THETA_BEST[1] + 2200.0],
        [THETA_BEST[2] - 0.35, THETA_BEST[2] + 0.35],
        [0.43 * 0.8, 0.43 * 1.2],                           # eps_p +/-20%
        [3.5 * 0.8, 3.5 * 1.2],                              # tau +/-20%
        [0.40 * 0.8, 0.40 * 1.2],                            # eps_bed +/-20%
    ],
}


def run_batch(samples, n_step=120, P=1.184, D=3.0):
    """Vectorised evaluation of overall X for the baseline design, over a (M,6) array of
    [theta0,theta1,theta2,eps_p,tau,eps_bed] samples, in one shot."""
    M = samples.shape[0]
    th0, th1, th2, eps_p, tau, eps_bed = [samples[:, i] for i in range(6)]
    X_des = np.tile(BASELINE_DESIGN, (M, 1))
    A = np.pi * D ** 2 / 4
    n = {k: np.full(M, v) for k, v in FEED.items()}
    for i in range(4):
        Tin, L = X_des[:, i], X_des[:, 4 + i]
        h = L / n_step
        n0 = dict(n)

        def rhs(xi):
            T, nn = adiabatic_temperature(n0, Tin, xi)
            tot = sum(nn.values())
            pS2 = np.maximum(P * nn["SO2"] / tot, 1e-9)
            pO2 = P * nn["O2"] / tot
            pS3 = P * nn["SO3"] / tot
            Tk = T + 273.15
            Kp = equilibrium_constant(Tk)
            phi = pS3 / (Kp * pS2 * np.sqrt(np.maximum(pO2, 1e-12)))
            k = np.exp(th0 - th1 / Tk)
            r_int = k * pO2 * pS2 * (1 - phi) / (1 + np.exp(th2) * pS3) ** 2
            Dm = D_REF * (Tk / T_REF) ** 1.75 / P
            Deff = (eps_p / tau) * Dm
            rho_p = RHO_BULK / (1 - eps_bed)
            C_SO2 = pS2 * 101325.0 / (8.314 * Tk)
            kv = np.abs(r_int) * rho_p / np.maximum(C_SO2, 1e-6)
            phi_T = np.maximum(LC * np.sqrt(kv / Deff), 1e-6)
            eta = np.tanh(phi_T) / phi_T
            return A * RHO_BULK * eta * r_int

        xi = np.zeros(M)
        xi_cap = np.minimum(n0["SO2"], 2 * n0["O2"]) * 0.9999
        for _ in range(n_step):
            k1 = rhs(xi)
            k2 = rhs(np.minimum(xi + 0.5 * h * k1, xi_cap))
            k3 = rhs(np.minimum(xi + 0.5 * h * k2, xi_cap))
            k4 = rhs(np.minimum(xi + h * k3, xi_cap))
            xi = np.minimum(xi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), xi_cap)
        _, n = adiabatic_temperature(n0, Tin, xi)
    return 1 - n["SO2"] / SO2_0


def run(N=512, seed=11):
    samples = saltelli_sample(PROBLEM, N, seed=seed)
    print(f"Saltelli sample size: {samples.shape[0]} evaluations for {PROBLEM['num_vars']} factors")
    t0 = time.time()
    Y = run_batch(samples)
    print(f"Batch model evaluation: {time.time()-t0:.1f}s")
    Si = sobol_analyze(PROBLEM, Y, seed=seed, print_to_console=False)
    print(f"\n{'Factor':10s} {'S1':>8s} {'S1_conf':>8s} {'ST':>8s} {'ST_conf':>8s}")
    for i, name in enumerate(PROBLEM["names"]):
        print(f"{name:10s} {Si['S1'][i]:8.4f} {Si['S1_conf'][i]:8.4f} "
              f"{Si['ST'][i]:8.4f} {Si['ST_conf'][i]:8.4f}")
    print(f"\nOutput Y (overall X): mean={Y.mean():.4f}, std={Y.std():.4f}, "
          f"range=[{Y.min():.4f}, {Y.max():.4f}]")
    np.savez(os.path.join(os.path.dirname(__file__), "sobol_results.npz"),
             S1=Si["S1"], S1_conf=Si["S1_conf"], ST=Si["ST"], ST_conf=Si["ST_conf"],
             names=PROBLEM["names"], Y=Y)
    return Si, Y


if __name__ == "__main__":
    run()
