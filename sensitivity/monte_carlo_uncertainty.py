"""
sensitivity/monte_carlo_uncertainty.py

Monte Carlo propagation of kinetic-parameter uncertainty through the reactor model,
extending the 3-point (slow/best-fit/fast) bootstrap scenarios used elsewhere in this
repository to a full probabilistic treatment with 1000+ samples.

Method: the 300 bootstrap replicates of the refitted Hougen-Watson kinetic parameters
(kinetics/bootstrap_kinetics.py) are themselves too few and too correlated (they are
resamples of the same 104 data points) to serve directly as 1000+ independent Monte
Carlo draws. Instead, a multivariate normal approximation is fitted to the 300 bootstrap
theta vectors (mean vector + covariance matrix), and 1000 fresh samples are drawn from
this fitted distribution -- a standard parametric-bootstrap-to-Monte-Carlo approach. Each
sampled theta is propagated through the full reactor model (reactor/reactor_model.py) for
two fixed designs (the corrected baseline, and the deterministic-optimum design at the
X=0.98 target from Table IV) to obtain a distribution of overall conversion X for each.

This produces a continuous uncertainty distribution (mean, standard deviation, 90% CI)
complementing the discrete 3-scenario robust optimisation of Section III-D / IV-D.

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reactor"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kinetics"))
from reactor_model import simulate
from kinetics_models import rate_hougen_watson

N_SAMPLES = 1000
SEED = 42


def _rate_fn(Tk, pS2, pO2, pS3, theta):
    return rate_hougen_watson(theta, Tk, pS2, pO2, pS3)


def _rate_fn_vec(Tk, pS2, pO2, pS3, theta_cols):
    """As rate_hougen_watson, but `theta_cols` = (theta0_arr, theta1_arr, theta2_arr),
    one value per Monte Carlo sample, broadcasting elementwise against the (N,)-shaped
    T/p arrays -- this is what makes the N=1000-sample propagation a single vectorised
    reactor_model.simulate() call instead of 1000 sequential Python-level calls."""
    return rate_hougen_watson(theta_cols, Tk, pS2, pO2, pS3)


def fit_mvn_to_bootstrap():
    """Refits a multivariate normal to the 300 bootstrap theta replicates saved by
    kinetics/bootstrap_kinetics.py (re-run here to recover the full 300, since only the
    3 percentile sets are persisted by that script)."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kinetics"))
    from fit_kinetics import usable_points, fit as fit_once
    from doering_data import T, r_exp
    idx, pS2, pO2, pS3 = usable_points()
    n = len(idx)
    theta_best = np.load(os.path.join(os.path.dirname(__file__), "..", "kinetics", "hw_theta_bestfit.npy"))
    rng = np.random.default_rng(7)
    boots = []
    for _ in range(300):
        sample = rng.choice(idx, size=n, replace=True)
        try:
            theta, _ = fit_once(sample, pS2, pO2, pS3, list(theta_best))
            if np.all(np.isfinite(theta)) and abs(theta[2]) < 8:
                boots.append(theta)
        except Exception:
            continue
    boots = np.array(boots)
    mean = boots.mean(axis=0)
    cov = np.cov(boots.T)
    print(f"Fitted MVN to {len(boots)} bootstrap replicates: mean={np.round(mean,3)}")
    return mean, cov, boots


def run(n_samples=N_SAMPLES, seed=SEED):
    mean, cov, boots = fit_mvn_to_bootstrap()
    rng = np.random.default_rng(seed)
    samples = rng.multivariate_normal(mean, cov, size=n_samples)

    baseline = np.array([[420, 438, 438, 420, 0.423, 0.714, 1.202, 0.336]])
    # deterministic-optimum design at X=0.98 target (Table IV, with effectiveness factor
    # -- but Monte Carlo here studies KINETIC uncertainty only, so evaluated with the
    # plain intrinsic-kinetics reactor model for a clean, apples-to-apples comparison
    # against the baseline under the same model class)
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "optimization"))
    from design_library import table4_optimum
    optimum = table4_optimum()[None, :]

    t0 = time.time()
    theta_cols = (samples[:, 0], samples[:, 1], samples[:, 2])   # vectorised kin
    X_baseline = simulate(np.repeat(baseline, n_samples, axis=0), _rate_fn_vec,
                           n_step=300, kin=theta_cols)["X"]
    X_optimum = simulate(np.repeat(optimum, n_samples, axis=0), _rate_fn_vec,
                          n_step=300, kin=theta_cols)["X"]
    print(f"{n_samples} Monte Carlo evaluations x2 designs (vectorised): {time.time()-t0:.1f}s")

    W_opt = float(optimum[0, 4:].sum() * np.pi * 3.0**2 / 4 * 600 / 1000)
    for name, X in (("baseline (11.35 t)", X_baseline), (f"Table IV analogue optimum ({W_opt:.2f} t)", X_optimum)):
        p5, p50, p95 = np.percentile(X, [5, 50, 95])
        print(f"{name}: mean={X.mean():.4f}  std={X.std():.4f}  "
              f"median={p50:.4f}  90% CI=[{p5:.4f}, {p95:.4f}]  "
              f"P(X<0.95)={np.mean(X<0.95):.3f}")

    np.savez(os.path.join(os.path.dirname(__file__), "monte_carlo_results.npz"),
             theta_samples=samples, X_baseline=X_baseline, X_optimum=X_optimum,
             boots=boots)
    return X_baseline, X_optimum


if __name__ == "__main__":
    run()
