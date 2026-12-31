"""
study2/run_all.py -- every number of the revised paper, in one run (about 15 min on 2 cores).
Writes results/results.json, results/*.csv and results/*.npz; figures.py draws from those files.
Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import os, sys, json, time
import numpy as np, pandas as pd
from scipy.optimize import minimize, brentq, least_squares
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE); os.makedirs('results', exist_ok=True)
import core as c, opt, validate_eta as ve
import fit_kinetics as fk
R = {}; t0 = time.time()
def log(*a): print(f'[{time.time()-t0:6.0f}s]', *a, flush=True)
Q3 = lambda v: [float(x) for x in np.percentile(v, [5, 50, 95])]

# ---------------------------------------------------------------- 1. kinetics: fit, series structure, two bootstraps
T, P, X, rx = fk.T, fk.P, fk.X, fk.r_exp; idx, pS, pO, p3 = fk.usable_points(); n = len(idx)
resid = lambda th, ii: np.log(np.maximum(fk.rate_hougen_watson(th, T[ii], pS[ii], pO[ii], p3[ii]), 1e-30))-np.log(rx[ii])
sol = min((least_squares(resid, [a0, 15000, 0], args=(idx,), x_scale=[1, 1000, 1], bounds=([-50, 0, -6], [80, 60000, 6])) for a0 in (0, 10, 20)), key=lambda s: s.cost)
th = sol.x; e = sol.fun
ser = np.zeros(len(T), int); s = 0          # a series: consecutive rows, same P, |dT| < 4 K, falling conversion
for i in range(1, len(T)):
    s += not (P[i] == P[i-1] and abs(T[i]-T[i-1]) < 4 and X[i] < X[i-1]); ser[i] = s
g = pd.DataFrame(dict(e=e, s=ser[idx])).groupby('s').e; k = g.size()
msb = (k*(g.mean()-e.mean())**2).sum()/(len(k)-1); msw = ((e-g.transform('mean'))**2).sum()/(n-len(k)); k0 = (n-(k**2).sum()/n)/(len(k)-1)
R['fit'] = dict(theta=th.tolist(), n=n, series=int(ser.max()+1), rms=float(np.sqrt((e**2).mean())), factor=float(np.exp(np.sqrt((e**2).mean()))), ICC=float((msb-msw)/(msb+(k0-1)*msw)),
                T_C=[float(T[idx].min()-273.15), float(T[idx].max()-273.15)], X=[float(X[idx].min()), float(X[idx].max())], P=[float(P.min()), float(P.max())], Ea=float(th[1]*8.314/1000), K=float(np.exp(th[2])))
kiss_e = np.log(np.maximum(c.rate_kiss.py_func(T[idx], pS[idx], pO[idx], p3[idx]), 1e-30))-np.log(rx[idx]); R['fit']['kiss_over_lab_median'] = float(np.exp(np.median(kiss_e)))
from kinetics_models import rate_calderbank
R['fit']['calderbank_over_lab_median'] = float(np.median(rate_calderbank(T[idx], pS[idx], pO[idx], p3[idx])/rx[idx]))
def boot(cluster, B=600, seed=1):
    rng = np.random.default_rng(seed); out = []; us = np.unique(ser[idx]); mem = {u: idx[ser[idx] == u] for u in us}
    while len(out) < B:
        ii = np.concatenate([mem[u] for u in rng.choice(us, len(us))]) if cluster else rng.choice(idx, n)
        out.append(least_squares(resid, th, args=(ii,), x_scale=[1, 1000, 1], bounds=([-50, 0, -6], [80, 60000, 6])).x)
    return np.array(out)
Bp, Bc = boot(False), boot(True)
width = lambda S, TC: float(np.exp(np.subtract(*np.percentile(S[:, 0]-S[:, 1]/(TC+273.15), [95, 5]))))
R['boot'] = {nm: dict(sd=B.std(0).tolist(), theta1=Q3(B[:, 1]), k_ratio={str(t): width(B, t) for t in (380, 420, 500, 600)}) for nm, B in (('point', Bp), ('cluster', Bc))}
log('kinetics', R['fit'], R['boot'])

# ---------------------------------------------------------------- 2. diffusion closure against the Stefan-Maxwell BVP
v = ve.run([(th, 1.), (th+[1.5, 1000, .3], 1.), (th, .3)], n=150); q = v[:, 4]/v[:, 5]-1
R['eta'] = dict(n=len(v), bias=float(q.mean()), rms=float(np.sqrt((q**2).mean())), max=float(abs(q).max()), range=[float(v[:, 5].min()), float(v[:, 5].max())]); np.save('results/eta_check.npy', v); log('eta', R['eta'])

# ---------------------------------------------------------------- 3. energy balance and equilibrium against published plant data
def walk(f, Tin, Xc, strip=None):
    n0 = np.asarray(f, float).copy(); f0 = n0[0]; xp = 0; o = []
    for b, (t, x) in enumerate(zip(Tin, Xc)):
        xi = (x-xp)*f0; o.append(c.T_ad(n0, t, xi)-t); n0 = c.comp(n0, xi); xp = x
        if strip == b: n0[2] *= .001
    return np.array(o)
def xeq(f, Tin, P):
    f = np.asarray(f, float)
    def g(x):
        nn = c.comp(f, x*f[0]); p = P*nn/nn.sum(); return p[2]/(c.kp(c.T_ad(f, Tin, x*f[0])+273.15)*p[0]*np.sqrt(p[1]))-1
    return float(brentq(g, 1e-4, .99999))
EP = dict(Tin=[410., 438., 432., 427.], dT=[191.8, 47.3, 11.0, 3.3], X=[.74, .924, .967, .98]); F8 = np.array([8., 13., 0., 79.])
ys = brentq(lambda y: (walk([y, 21-y, 0, 79], EP['Tin'], EP['X'])-EP['dT']).sum(), 6, 12)
R['EPA'] = dict(rise_8=walk(F8, EP['Tin'], EP['X']).tolist(), y_match=float(ys), rise_match=walk([ys, 21-ys, 0, 79], EP['Tin'], EP['X']).tolist(), xeq_epa=xeq(F8, 410, 1.0), xeq_epa_match=xeq([ys, 21-ys, 0, 79], 410, 1.0),
                xeq_report=xeq(c.FEED, 410, 1.184), xeq_report_420=xeq(c.FEED, 420, 1.184))
MO = ([10.87, 9.70, .27, 79.16], [440, 440, 440, 390], [.6343, .8999, .9659, .9997], [634.7, 522.0, 460.5, 403.8]); m = walk(MO[0], MO[1], MO[2], strip=2)+np.array(MO[1])
R['Mounaam'] = dict(T=m.tolist(), diff=(m-np.array(MO[3])).tolist()); log(R['EPA'], R['Mounaam'])

# ---------------------------------------------------------------- 4. industrial loading benchmark -> weights on the kinetic ensemble
BM = [(120, .94, EP['Tin'][:2]), (145, .96, EP['Tin'][:3]), (165, .98, EP['Tin'])]
START = {2: [[.3, .7], [.2, .8]], 3: [[.25, .45, .3], [.12, .3, .58]], 4: [[.2, .4, .3, .1], [.1, .2, .3, .4]]}
def slip(load, X0, Tins, TH, act=1., feed=F8, P=1.184, model=0, ns=30, starts=2, split=None, eta=1):
    """ln(1-X) of an nb-bed single-absorption converter at `load` L/(t/d); catalyst split chosen for highest conversion unless given"""
    nb = len(Tins); V = load*1e-3*feed[0]*X0*98.079e-6*86400; Ti = np.asarray(Tins, float)
    f = lambda w: np.log(1-c.simulate1(Ti, V*np.asarray(w), np.asarray(TH, float), act, feed, 9, P, 1., 600., model, eta, np.array([ns]), .99)[0][-1])
    if split is not None: return f(split)
    def w_(z): w = np.exp(np.r_[z, 0]-max(z.max(), 0)); return w/w.sum()
    return min(minimize(lambda z: f(w_(z)), np.log(np.array(s0[:-1])/s0[-1]), method='Nelder-Mead', options=dict(xatol=5e-3, fatol=1e-4, maxiter=150)).fun for s0 in START[nb][:starts])
conv = lambda TH, **kw: [float(1-np.exp(slip(l, x, Ti, TH, **kw))) for l, x, Ti in BM]
R['bench'] = dict(target=[.94, .96, .98], loading=[120, 145, 165], best=conv(th), kiss=conv(th, model=1), no_diffusion=conv(th, eta=0),
    equal_split=[float(1-np.exp(slip(l, x, Ti, th, split=np.ones(len(Ti))/len(Ti)))) for l, x, Ti in BM], short_ton=[float(1-np.exp(slip(l/.9072, x, Ti, th))) for l, x, Ti in BM],
    feed10=conv(th, feed=np.array([10., 11., 0., 79.])), P1=conv(th, P=1.0), Tin440=[float(1-np.exp(slip(l, x, [440.]*len(Ti), th))) for l, x, Ti in BM]); log(R['bench'])
rng = np.random.default_rng(11); PR = rng.multivariate_normal(th, np.cov(Bc.T), 800)
S = np.array([[slip(l, x, Ti, q_) for l, x, Ti in BM] for q_ in PR]); tgt = np.log(1-np.array(R['bench']['target']))
def wts(sd, sel=slice(None)):
    q_ = -.5*(((S[sel]-tgt)/sd)**2).sum(1); w = np.exp(q_-q_.max()); return w/w.sum()
rng = np.random.default_rng(21); A, B = np.arange(400), np.arange(400, 800)            # disjoint halves: design / out-of-sample test
draw = lambda sel, m, sd: PR[sel][rng.choice(len(sel), m, p=wts(sd, sel))]
TR = dict(informed=draw(A, 160, .3), uninformed=PR[A][:160]); TE = dict(informed=draw(B, 2000, .3), uninformed=PR[B])
full = PR[rng.choice(800, 4000, p=wts(.3))]
R['posterior'] = dict(ESS=float(1/(wts(.3)**2).sum()), prior_conv=[Q3(1-np.exp(S[:, j])) for j in range(3)], k_ratio={str(t): width(full, t) for t in (380, 420, 500, 600)}, prior_k_ratio={str(t): width(PR, t) for t in (380, 420, 500, 600)},
    post_conv=[], Ea=Q3(full[:, 1]*8.314/1000), ess_sd={str(sd): float(1/(wts(sd)**2).sum()) for sd in (.2, .3, .5)})
ii = rng.choice(800, 4000, p=wts(.3)); R['posterior']['post_conv'] = [Q3(1-np.exp(S[ii, j])) for j in range(3)]
np.savez('results/ensembles.npz', PR=PR, S=S, full=full, Bp=Bp, Bc=Bc, th=th, e=e, idx=idx, **{'tr_'+k_: v_ for k_, v_ in TR.items()}, **{'te_'+k_: v_ for k_, v_ in TE.items()}); log(R['posterior'])

# ---------------------------------------------------------------- 5. designs
pack = lambda d: None if d is None else dict(x=[float(a) for a in d['x']], W=float(d['W']), load=float(d['load']))
FR = {}
for tg in (.96, .97, .98, .99, .995, .997, .998):
    FR[f'nominal|{tg}'] = d = pack(opt.design(tg, th)); x0 = d['x'] if d else None
    for en in ('informed', 'uninformed'): FR[f'{en}|{tg}'] = pack(opt.design(tg, TR[en], starts=2, x0=x0))
    log(tg, {k_: (round(v_['W'], 2), round(v_['load'])) for k_, v_ in FR.items() if v_ and k_.endswith(f'|{tg}')})
R['designs'] = FR
REP = np.array([410, 438, 432, 370, 1.4377, 4.9072, .6524, .5270])
rows = {'As reported': REP, 'Earlier corrected baseline': np.array([420, 438, 438, 420, .423, .714, 1.202, .336])}
for tg in (.98, .997):
    for en in ('nominal', 'informed', 'uninformed'): rows[f'{en} {tg}'] = np.array(FR[f'{en}|{tg}']['x'])
tab = []; keep = {}
for nm, x in rows.items():
    r = c.sim(x, th, ns=300); xi_, ti_ = c.ens(x, TE['informed'], np.ones(2000), ns=200); xu, _ = c.ens(x, TE['uninformed'], np.ones(400), ns=400); keep[nm] = xi_; keep['u '+nm] = xu
    ag = {a: Q3(c.ens(x, TE['informed'], np.full(2000, a), ns=100)[0]) for a in (.8, .6)}
    tab.append(dict(design=nm, W=r['W'], V=r['V'], load=r['V']*1000/c.TPD, X=r['X'][-1], Tmax=r['Tout'].max(), Tmax95=np.percentile(ti_, 95), dP_kPa=r['dP'].sum()/1e3, phi_max=r['phi'].max(), eta1=r['eta'][0], eta4=r['eta'][3], bedX=np.round(r['X'], 4).tolist(), bedT=np.round(r['Tout'], 1).tolist(),
        inf5=Q3(xi_)[0], inf50=Q3(xi_)[1], P98_inf=(xi_ >= .98).mean(), P997_inf=(xi_ >= .997).mean(), un5=Q3(xu)[0], P98_un=(xu >= .98).mean(), P997_un=(xu >= .997).mean(), kiss=c.sim(x, th, model=1, ns=300)['X'][-1], a8_50=ag[.8][1], a8_5=ag[.8][0], a6_50=ag[.6][1], a6_5=ag[.6][0], x=np.round(x, 3).tolist()))
D = pd.DataFrame(tab); D.to_csv('results/design_table.csv', index=False); R['table'] = json.loads(D.to_json(orient='records')); np.savez('results/test_conversions.npz', **{k_.replace(' ', '_'): v_ for k_, v_ in keep.items()})
R['report_temps'] = {f'bed4 {t}': float(c.sim(np.r_[410, 438, 432, t, REP[4:]], th, ns=300)['X'][-1]) for t in (370, 400, 430, 450)}
f = lambda t: np.log(1-c.sim(np.r_[t*100, REP[4:]], th, ns=150)['X'][-1])
b = min((minimize(f, z, bounds=[(4.1, 4.5)]*4, method='Nelder-Mead') for z in ([4.2, 4.3, 4.2, 4.2], [4.1, 4.1, 4.4, 4.5])), key=lambda r: r.fun); R['report_temps']['all inlets re-optimised'] = dict(T=(b.x*100).tolist(), X=float(1-np.exp(b.fun)))
def best_at(ld, TH=th):
    lo, hi = .98, .999
    for _ in range(12):
        m_ = .5*(lo+hi); d = opt.design(m_, TH, starts=2); lo, hi = (m_, hi) if d and d['load'] <= ld else (lo, m_)
    return lo
R['dcda'] = {str(ld): best_at(ld) for ld in (170, 200)}; log(R['report_temps'], R['dcda'])
# median informed kinetics as second DCDA check
R['dcda_scaled'] = {str(ld): Q3(c.ens(np.r_[FR['informed|0.997']['x'][:4], np.array(FR['informed|0.997']['x'][4:])*ld/FR['informed|0.997']['load']], TE['informed'], np.ones(2000))[0]) for ld in (170, 200)}

# ---------------------------------------------------------------- 6. sensitivity of the designs
SN = {}
for tg in (.98, .997):
    for nm, kw in {'Base case': {}, 'Inlet limit 440 °C': dict(Tin=(410, 440)), 'Inlet limit 480 °C': dict(Tin=(410, 480)), 'Minimum bed depth 0.1 m': dict(Lmin=.1), 'Minimum bed depth 0.5 m': dict(Lmin=.5), 'Outlet limit 610 °C': dict(Tmax=610), 'Outlet limit 650 °C': dict(Tmax=650), 'No diffusion resistance': dict(eta=False), 'Kiss et al. plant-fitted rate': dict(model=1)}.items(): SN[f'nominal|{nm}|{tg}'] = pack(opt.design(tg, th, **kw))
    for sd in (.2, .5): SN[f'informed|Benchmark s.d. {sd}|{tg}'] = pack(opt.design(tg, draw(A, 80, sd), starts=2))
    for s_ in (1, 2, 3): SN[f'informed|Independent ensemble {s_}|{tg}'] = pack(opt.design(tg, draw(A, 80, .3), starts=2))
    SN[f'uninformed|Point-wise bootstrap|{tg}'] = pack(opt.design(tg, np.random.default_rng(6).multivariate_normal(th, np.cov(Bp.T), 160), starts=2)); log(tg, 'sensitivity done')
R['sens'] = SN
json.dump(R, open('results/results.json', 'w'), indent=1, default=float); log('finished')
