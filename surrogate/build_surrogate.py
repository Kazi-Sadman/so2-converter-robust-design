"""
surrogate/build_surrogate.py

Builds a fast surrogate for the RATIO  f = eta_rigorous / eta_simplified  (Stefan-Maxwell
pellet solution, Eqs. 21-23, over the simplified Thiele-modulus eta, Eqs. 11-15) as a function
of three local features:  log10(phi_T) [simplified Thiele modulus], phi_eq [approach to
equilibrium, Eq. 6] and T.  A thin-plate-spline RBF is fitted to the sampled states of
surrogate/sample_states.py, tabulated on a regular 3-D grid, and evaluated inside the reactor
loops by multilinear interpolation (clipped to the training range).

Validation on 400 freshly sampled states (different seed) is printed and saved; the paper
reports these figures.  Direct end-to-end validation (surrogate vs. a BVP solve at every
integration step) is in surrogate/validate_in_reactor.py.

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np, os, sys
from scipy.interpolate import RBFInterpolator, RegularGridInterpolator
HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
from sample_states import draw_states, evaluate

GRID_PATH = os.path.join(HERE, "ratio_surrogate_grid.npz")


def features(phiT, phi_eq, Tk):
    return np.column_stack([np.log10(phiT), phi_eq, Tk])


def build(train_file=os.path.join(HERE, "states_4000.npy"), n_val=400):
    d = np.load(train_file)
    Tk, pS2, pO2, pS3, phi_eq, b4, phiT, e_s, e_r = d.T
    F = features(phiT, phi_eq, Tk)
    ratio = e_r / e_s
    mu, sd = F.mean(0), F.std(0)
    rbf = RBFInterpolator((F - mu) / sd, ratio, kernel="thin_plate_spline", smoothing=1e-3)
    lo, hi = F.min(0), F.max(0)
    axes = [np.linspace(lo[i], hi[i], n) for i, n in enumerate((60, 45, 45))]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    vals = np.concatenate([rbf((G[i:i + 20000] - mu) / sd) for i in range(0, len(G), 20000)])
    vals = np.clip(vals, 0.05, 1.05).reshape(60, 45, 45)
    np.savez(GRID_PATH, ax0=axes[0], ax1=axes[1], ax2=axes[2], vals=vals)

    # independent validation on freshly sampled states
    rng = np.random.default_rng(777)
    dv = evaluate(draw_states(n_val, rng))
    Tv, _, _, _, peq, _, phv, esv, erv = dv.T
    pred = make_ratio_fn()(phv, peq, Tv) * esv
    rel = (pred - erv) / erv
    stats = dict(n=len(dv), rms_pct=float(np.sqrt(np.mean(rel ** 2)) * 100),
                 mean_abs_pct=float(np.mean(np.abs(rel)) * 100), max_abs_pct=float(np.abs(rel).max() * 100),
                 ratio_min=float((erv / esv).min()), ratio_max=float((erv / esv).max()))
    print("Surrogate validation on fresh states:", stats)
    np.save(os.path.join(HERE, "surrogate_validation.npy"), stats, allow_pickle=True)
    return stats


_cache = {}
def make_ratio_fn():
    if "f" not in _cache:
        g = np.load(GRID_PATH)
        interp = RegularGridInterpolator((g["ax0"], g["ax1"], g["ax2"]), g["vals"], bounds_error=False, fill_value=None)
        lo = np.array([g["ax0"][0], g["ax1"][0], g["ax2"][0]]); hi = np.array([g["ax0"][-1], g["ax1"][-1], g["ax2"][-1]])
        def f(phiT, phi_eq, Tk):
            shape = np.shape(phiT)
            F = features(np.maximum(np.ravel(phiT), 1e-12), np.ravel(phi_eq), np.ravel(Tk))
            F = np.clip(F, lo, hi)
            return interp(F).reshape(shape)
        _cache["f"] = f
    return _cache["f"]


if __name__ == "__main__":
    build()
