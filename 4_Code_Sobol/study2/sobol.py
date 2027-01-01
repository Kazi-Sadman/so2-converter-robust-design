"""study2/sobol.py -- variance-based (Sobol) sensitivity of the unconverted SO2 of the benchmark-robust designs (main Section 4.6, SI Section S13).
Factors: four inlet temperatures, gas flow, SO2 content, catalyst activity and the kinetic parameter set (one group factor, because the parameters are correlated).
First-order indices: Saltelli et al. (2010); total-order: Jansen (1999); 90 % intervals by bootstrap over the sample. Run after run_all.py.
Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic)."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import core as c
from scipy.stats import qmc
NM = ['Tin1', 'Tin2', 'Tin3', 'Tin4', 'flow', 'SO2', 'activity', 'kinetics']; D = 8
E = np.load('results/ensembles.npz'); T = {q['design']: np.array(q['x']) for q in json.load(open('results/results.json'))['table']}
BASE = dict(dT=5., flow=.10, so2=.5, act=.20); WIDE = dict(dT=10., flow=.20, so2=1., act=.40)   # +/- K, +/- fraction, +/- mol %, maximum loss of activity
def ev(U, x0, TE, R):
    y = np.empty(len(U)); tot = c.FEED.sum()
    for j, u in enumerate(U):
        x = x0.copy(); x[:4] += (2*u[:4]-1)*R['dT']; F = c.FEED.copy(); d = (2*u[5]-1)*R['so2']/100*tot
        F[0] += d; F[1] -= d; F *= 1+(2*u[4]-1)*R['flow']                                        # SO2 is made from O2, mole for mole
        y[j] = 1-c.sim(x, TE[min(int(u[7]*len(TE)), len(TE)-1)], act=1-R['act']*u[6], feed=F, ns=40)['X'][3]
    return np.log(100*y)
def run(des, ens, R, N=4096, seed=1):
    TE = E[ens]; TE = TE[np.argsort(TE[:, 0]-TE[:, 1]/773.15)]; s = qmc.Sobol(2*D, seed=seed).random(N); A, B = s[:, :D], s[:, D:]
    a, b = ev(A, T[des], TE, R), ev(B, T[des], TE, R); M = []
    for i in range(D): U = A.copy(); U[:, i] = B[:, i]; M.append(ev(U, T[des], TE, R))
    M = np.array(M); mu = np.r_[a, b].mean()
    def ind(k): v = np.var(np.r_[a[k], b[k]]); return np.mean((b[k]-mu)*(M[:, k]-a[k]), 1)/v, np.mean((M[:, k]-a[k])**2, 1)/2/v
    S, ST = ind(np.arange(N)); rng = np.random.default_rng(0); bt = np.array([ind(rng.integers(0, N, N)) for _ in range(300)])
    return dict(S1=S.tolist(), ST=ST.tolist(), S1_ci=np.percentile(bt[:, 0], [5, 95], 0).tolist(), ST_ci=np.percentile(bt[:, 1], [5, 95], 0).tolist(),
                var=float(np.var(np.r_[a, b])), unconv=np.exp(np.percentile(np.r_[a, b], [5, 50, 95])).tolist(), N=N)
def ptarget(des, ens, R, target, N=4096):
    """probability that the conversion target (%) is met when all factors vary together"""
    return float(np.mean(ev(qmc.Sobol(D, seed=3).random(N), T[des], E[ens], R) <= np.log(100-target)))
if __name__ == '__main__':
    O = dict(factors=NM, base=BASE, wide=WIDE)
    for des in ('informed 0.98', 'informed 0.997'):
        for ens in ('te_informed', 'te_uninformed'):
            for lab, R in (('base', BASE), ('wide', WIDE)):
                r = run(des, ens, R); O[f'{des}|{ens}|{lab}'] = r
                print(des, ens, lab, 'unconv %', np.round(r['unconv'], 2), 'S1', np.round(r['S1'], 3), 'ST', np.round(r['ST'], 3), 'ci kin', np.round([q[7] for q in r['ST_ci']], 2), flush=True)
    ZERO = dict(dT=0., flow=0., so2=0., act=0.)
    O['p_target'] = {f'{d}|{e}|{l}': ptarget(d, e, R, t) for d, t in (('informed 0.98', 98.), ('informed 0.997', 99.7), ('nominal 0.98', 98.)) for e in ('te_informed', 'te_uninformed') for l, R in (('none', ZERO), ('base', BASE), ('wide', WIDE))}
    print(O['p_target']); json.dump(O, open('results/sobol.json', 'w'), indent=1)
