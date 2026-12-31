"""
study2/opt.py -- minimum catalyst inventory for a target conversion (epsilon-constraint form of the design problem)

    min_x  W(x)                       x = [Tin_1..4 (C), L_1..4 (m)]
    s.t.   Q_q[ ln(1 - X(x, theta)) ] <= ln(1 - X_target)     Q_q: q-quantile over the kinetic ensemble
           max_bed Tout <= Tmax  (same quantile)      dP <= 15 kPa
           Tmin <= Tin <= Tin_max,  L >= Lmin
q = None with a single theta gives the nominal (deterministic) design.  Multi-start SLSQP.
Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import numpy as np, core as c
from scipy.optimize import minimize
def design(target, TH, ACT=None, q=0.95, Tin=(410., 450.), Lmin=0.3, Tmax=630., starts=6, ns=30, seed=0, eta=True, model=0, feed=c.FEED, x0=None):
    TH = np.atleast_2d(TH); ACT = np.ones(len(TH)) if ACT is None else np.asarray(ACT, float); M = len(TH)
    lt = np.log(1-target); cache = {}
    def ev(z):
        key = z.tobytes()
        if key not in cache:
            x = np.r_[z[:4]*100, z[4:]]
            X, T = c.ens(x, TH, ACT, feed=feed, ns=ns, eta=eta, model=model); s = np.log(1-X)
            cache[key] = ((s[0], T[0]) if M == 1 else (np.quantile(s, q), np.quantile(T, q)))
        return cache[key]
    def dP(z): return c.sim(np.r_[z[:4]*100, z[4:]], TH[0], ACT[0], ns=20, eta=eta, model=model, feed=feed)['dP'].sum()/1e3
    cons = [dict(type='ineq', fun=lambda z: lt-ev(z)[0]), dict(type='ineq', fun=lambda z: (Tmax-ev(z)[1])/50), dict(type='ineq', fun=lambda z: (15-dP(z))/10)]
    bnds = [(Tin[0]/100, Tin[1]/100)]*4+[(Lmin, 5.)]*4
    rng = np.random.default_rng(seed); best = None
    S = [np.array([4.2, 4.4, 4.4, 4.3, .4, .7, 1., 1.])]+([] if x0 is None else [np.r_[np.asarray(x0)[:4]/100, np.asarray(x0)[4:]]])
    while len(S) < starts: S.append(np.r_[rng.uniform(Tin[0], Tin[1], 4)/100, rng.uniform([.3, .4, .5, .5], [1., 1.6, 2., 3.])])
    for z0 in S:
        z0 = np.clip(z0, [b[0] for b in bnds], [b[1] for b in bnds])
        r = minimize(lambda z: z[4:].sum(), z0, bounds=bnds, constraints=cons, method='SLSQP', options=dict(maxiter=80, ftol=1e-5, eps=1e-4))
        s, T = ev(r.x); viol = max(s-lt, 0)/.02+max(T-Tmax, 0)/2
        if viol < .1 and (best is None or r.fun < best[1]): best = (r.x.copy(), r.fun)
        cache.clear()
    if best is None: return None
    x = np.r_[best[0][:4]*100, best[0][4:]]
    return dict(x=x, W=c.AREA*c.RHOB*x[4:].sum()/1000, load=c.AREA*x[4:].sum()*1000/c.TPD)
