"""study2/ml_kinetics.py -- machine-learned rate models against the Hougen-Watson law on the 105 laboratory rates.
Error = r.m.s. of ln(predicted/measured rate) in three kinds of test:
  random   : 10-fold on single points, 20 repeats
  series   : every measurement series (23 series, SI S7) left out once
  hottest  : points above the 75th percentile of temperature left out
Trees and network choose their settings by grouped cross-validation inside each training set.
Then the Gaussian processes are placed in the benchmark converters. Run after run_all.py (about 5 min).
Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic)."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(v, '1')
import sys, json, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE)
import numpy as np, core as c, fit_kinetics as fk
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import least_squares
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, GroupKFold

T, P, X, rx = fk.T, fk.P, fk.X, fk.r_exp; idx, pS, pO, p3 = fk.usable_points(); th = np.load('results/ensembles.npz')['th']
s = 0; S = [0]
for i in range(1, len(T)):
    s += not ((P[i] == P[i-1] and abs(T[i]-T[i-1]) < 4 and X[i] < X[i-1]) or i > 100); S.append(s)   # 23 series, as in series_grouping.py
g = np.array(S)[idx]; y = np.log(rx[idx]); TK = np.asarray(T, float)[idx]; TK = TK+273.15 if TK.max() < 600 else TK
lnKp = lambda t: c.LK[0]+c.LK[1]/t+c.LK[2]*np.log(t)
def feat(t, a, b, d):
    """1000/T, ln p(SO2), ln p(O2), ln p(SO3), ln(1 - approach to equilibrium)"""
    phi = d/(np.exp(lnKp(t))*a*np.sqrt(b)); return np.c_[1000/t, np.log(a), np.log(b), np.log(d), np.log(np.maximum(1-phi, 1e-3))]
F = feat(TK, pS[idx], pO[idx], p3[idx])
def hw(t, tk, a, b, d):
    phi = d/(np.exp(lnKp(tk))*a*np.sqrt(b)); return t[0]-t[1]/tk+np.log(a*b*np.maximum(1-phi, 1e-3))-2*np.log(1+np.exp(t[2])*d)
A = (TK, pS[idx], pO[idx], p3[idx]); hwi = lambda t, m: hw(t, *(v[m] for v in A))
fit = lambda m: least_squares(lambda t: hwi(t, m)-y[m], th, x_scale=[1, 1000, 1]).x
gp = lambda norm: make_pipeline(StandardScaler(), GPR(C(1., (1e-2, 1e3))*RBF(np.ones(5), (.2, 100))+WhiteKernel(.2, (1e-3, 5)), normalize_y=norm, n_restarts_optimizer=6, random_state=0))
def grid(est, par, m): return GridSearchCV(est, par, cv=GroupKFold(4), scoring='neg_mean_squared_error').fit(F[m], y[m], groups=g[m])
def gb(m): return grid(GradientBoostingRegressor(n_estimators=150, learning_rate=.05, subsample=.8, random_state=0), dict(max_depth=[1, 2, 3], min_samples_leaf=[3, 8]), m)
class NNs:
    """mean of five networks (lbfgs), weight penalty chosen by grouped cross-validation"""
    def __init__(self, m):
        mk = lambda r: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(12,), activation='tanh', solver='lbfgs', max_iter=800, random_state=r))
        a = grid(mk(0), dict(mlpregressor__alpha=[.1, 1., 10., 50.]), m).best_params_['mlpregressor__alpha']; self.n = []
        self.mu, self.sd = y[m].mean(), y[m].std()
        for r in range(5): e = mk(r).set_params(mlpregressor__alpha=a); e.fit(F[m], (y[m]-self.mu)/self.sd); self.n.append(e)
    def predict(self, Q): return self.mu+self.sd*np.mean([e.predict(Q) for e in self.n], 0)
NAMES = ['Hougen-Watson', 'Gradient boosting', 'Neural network', 'Gaussian process', 'Hougen-Watson + GP']
def split(te):
    """errors ln(pred/meas) of the five models on te, trained on the rest"""
    tr = ~te; t = fit(tr); h = hwi(t, np.ones(len(y), bool))
    return np.array([(h-y)[te], gb(tr).predict(F[te])-y[te], NNs(tr).predict(F[te])-y[te], gp(True).fit(F[tr], y[tr]).predict(F[te])-y[te],
                     h[te]+gp(False).fit(F[tr], (y-h)[tr]).predict(F[te])-y[te]])
rms = lambda e: np.sqrt((e**2).mean(-1))
# --- learned rate inside the converter: multiplies the Hougen-Watson rate by exp(difference of the two log rates)
FE = np.array([8., 13., 0., 79.])
def bench(dlog, beds, V, w, floor=1e-4, ns=60):
    n0 = FE.copy(); K = np.exp(th[2])
    for Ti, wi in zip(beds, w):
        h_ = V*wi/ns; xi = 0.
        def f(x):
            x = min(max(x, 0.), n0[0]*.99999); t = c.T_ad(n0, Ti, x)+273.15; n = c.comp(n0, x); q = 1.184*n/n.sum(); a, b, d = max(q[0], 1e-9), max(q[1], 1e-9), max(q[2], 0.)
            k = np.exp(th[0]-th[1]/t+dlog(t, a, b, max(d, floor))); Kp = np.exp(lnKp(t)); r = c.rate(k, K, Kp, a, b, d)
            return 600.*r*(c.eta_gen(k, K, Kp, a, b, d, t, 1.184, 1000.) if r > 0 else 1.)
        for _ in range(ns):
            k1 = f(xi); k2 = f(xi+h_/2*k1); k3 = f(xi+h_/2*k2); k4 = f(xi+h_*k3); xi = min(max(xi+h_/6*(k1+2*k2+2*k3+k4), 0.), n0[0]*.99999)
        n0 = c.comp(n0, xi)
    return 100*(1-n0[0]/FE[0])
def work(te): return split(te)
if __name__ == '__main__':
    n = len(y); R = dict(n=n, series=int(g.max()+1), names=NAMES)
    J = []; reps = 20
    for r in range(reps):
        q = np.random.default_rng(r).permutation(n) % 10; J += [q == k for k in range(10)]
    J += [g == k for k in np.unique(g)]; cut = np.quantile(TK, .75); J.append(TK > cut)
    with ProcessPoolExecutor(4) as ex: E = list(ex.map(work, J, chunksize=2))
    Er = np.zeros((reps, 5, n))
    for r in range(reps):
        for k in range(10): Er[r][:, J[10*r+k]] = E[10*r+k]
    Es = np.zeros((5, n))
    for j, e in zip(J[10*reps:-1], E[10*reps:-1]): Es[:, j] = e
    v = rms(Er); R['random'] = dict(mean=v.mean(0).tolist(), lo=np.quantile(v, .05, 0).tolist(), hi=np.quantile(v, .95, 0).tolist())
    R['series_test'] = dict(rms=rms(Es).tolist()); R['hottest'] = dict(rms=rms(E[-1]).tolist(), n=int(J[-1].sum()), cut_C=float(cut-273.15), series=int(len(np.unique(g[J[-1]]))))
    # uncertainty of the series test: resample series; paired difference to Hougen-Watson
    rng = np.random.default_rng(5); u = np.unique(g); B = []
    for _ in range(4000):
        ii = np.concatenate([np.where(g == k)[0] for k in rng.choice(u, len(u))]); B.append(rms(Es[:, ii]))
    B = np.array(B); D = B-B[:, :1]; R['series_test'].update(lo=np.quantile(B, .05, 0).tolist(), hi=np.quantile(B, .95, 0).tolist(), dlo=np.quantile(D, .05, 0).tolist(), dhi=np.quantile(D, .95, 0).tolist())
    print(json.dumps(R, indent=0), flush=True)
    al = np.ones(n, bool); M = {'Gradient boosting': gb(al), 'Neural network': NNs(al), 'Gaussian process': gp(True).fit(F, y)}; res = gp(False).fit(F, y-hwi(th, al))
    t = np.arange(360, 621, 5.)+273.15; o = np.ones_like(t); a, b, d = .02*o, .06*o, None
    # fixed gas: partial pressures of 0.02 atm SO2, 0.06 atm O2 and 0.01 atm SO3
    d = .01*o; Q = feat(t, a, b, d); H = hw(th, t, a, b, d)
    R['curve'] = dict(T=(t-273.15).tolist(), hw=H.tolist(), **{k: m.predict(Q).tolist() for k, m in M.items()}, **{'Hougen-Watson + GP': (H+res.predict(Q)).tolist()})
    from run_split import SPLITS
    G = {'Hougen-Watson': lambda *q: 0.}
    for k, m in M.items(): G[k] = (lambda m: lambda t, a, b, d: float(m.predict(feat(np.array([t]), a, b, d))[0]-hw(th, np.array([t]), a, b, d)[0]))(m)
    G['Hougen-Watson + GP'] = lambda t, a, b, d: float(res.predict(feat(np.array([t]), a, b, d))[0])
    R['bench'] = {k: [bench(f, TI, V, w) for TI, V, w in SPLITS] for k, f in G.items()}; print(R['bench'])
    R['bench_floor'] = {str(q): {k: [bench(f, TI, V, w, floor=q) for TI, V, w in SPLITS] for k, f in G.items()} for q in (1e-3, 1e-2)}; print(R['bench_floor'])
    R['hybrid_kernel'] = str(res[-1].kernel_); R['gp_kernel'] = str(M['Gaussian process'][-1].kernel_); print(R['hybrid_kernel'], R['gp_kernel'])
    json.dump(R, open('results/ml_kinetics.json', 'w'), indent=1, default=float)
