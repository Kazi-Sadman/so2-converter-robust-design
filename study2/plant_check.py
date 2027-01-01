"""
study2/plant_check.py -- blind comparison of the model with converters whose bed volumes are published.
Run after run_all.py (needs results/ensembles.npz); about 5 min. Writes results/plant_check.json.

Nothing is tuned to the plant data. The activity factor `a` is only computed AFTER the comparison, to measure the misfit.

 J  : J Plant, Umbogintwini (Malevu, SAIMM Sulphur & Sulphuric Acid Conf. 2009). 500 t/d, 10.5 % SO2, LP110 catalyst,
      pass 3 = 20 350 L, pass 4 = 22 000 L; stack 350-500 ppm SO2; overall conversion given as 99.5 %.
      Volumes of passes 1-2 and the inlets of passes 3-4 are not given: X2 is scanned, the inlets are set to the values
      that are BEST for the model, so the prediction is an upper bound.
 GG : converter of Gomez-Garcia et al., Chem. Eng. J. 282 (2015) 101. Volumes 15/24/16/27 m3, D = 10.7 m, 8.36 % SO2, 8.9 % O2, 2.0265 bar,
      T_in1 = 683 K; plant outlets 887/839/749/738 K; cumulative conversion 54.3/83.8/91.7/99.7 %.
Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import core as c, opt
from scipy.optimize import minimize, brentq
E = np.load('results/ensembles.npz'); th = E['th']; TI = E['te_informed']; O = {}
gas = lambda so2, o2, n=1000.: np.array([so2, o2, 0, 100-so2-o2])/100*n
NM = dict(method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-7))

# ------------------------------------------------------------------ J plant, passes 3 and 4
F = gas(10.5, 20.95-10.5); F *= 500/(F[0]*.996*98.079e-6*86400); VJ = np.array([20.35, 22.0]); AJ = 40.
ppm2X = lambda p: brentq(lambda X: F[0]*(1-X)/(F.sum()-1.5*F[0]*X)*1e6-p, .9, .99999)
def two(X2, T3, T4, t, model=0, a=1.):
    r = c.simulate1(np.array([T3, T4]), VJ/AJ, np.asarray(t, float), float(a), c.comp(F, X2*F[0]), 0, 1.184, AJ, 600., model, int(model == 0), np.array([60]), .99)
    return 1-(1-X2)*(1-r[0][-1])
def ub(X2, t, model=0, a=1.):                                   # best inlets for the model
    return max(-minimize(lambda p: -two(X2, np.clip(p[0]*100, 400, 470), np.clip(p[1]*100, 400, 460), t, model, a), s, **NM).fun for s in ([4.3, 4.2], [4.5, 4.4]))
sub = TI[np.random.default_rng(0).choice(len(TI), 300, False)]
O['J'] = dict(reported=.995, stack=[ppm2X(500), ppm2X(350)], X2=[.80, .84, .88, .91], fit=[], kiss=[], q=[])
for X2 in O['J']['X2']:
    O['J']['fit'].append(ub(X2, th)); O['J']['kiss'].append(ub(X2, th, 1)); O['J']['q'].append(np.percentile([ub(X2, t) for t in sub], [5, 50, 95]).tolist())
need = lambda X2, tgt, t: float(np.exp(brentq(lambda la: ub(X2, t, 0, np.exp(la))-tgt, np.log(.3), np.log(30), xtol=.01)))
O['J']['a_fit'] = {str(x): [need(x, t, th) for t in (.995, *O['J']['stack'])] for x in (.80, .84, .88)}
O['J']['a_inf'] = {n: np.percentile([need(.84, v, t) for t in sub[:120]], [5, 50, 95]).tolist() for n, v in (('reported', .995), ('500ppm', O['J']['stack'][0]))}

# ------------------------------------------------------------------ Gomez-Garcia converter
V = np.array([15., 24, 16, 27]); X = np.array([.543, .838, .917, .997]); To = np.array([887., 839, 749, 738])-273.15; A = np.pi*10.7**2/4
def rise1(s, o=None): f = gas(s, 8.9 if o is None else o); return c.T_ad(f, 409.85, X[0]*f[0])
f = gas(8.36, 8.9); n = f.copy(); xo = 0; Ti = []; st = []
for b in range(4):
    dx = (X[b]-xo)*f[0]; Ti.append(brentq(lambda T: c.T_ad(n, T, dx)-To[b], 200, 650)); st.append(n.copy()); n = c.comp(n, dx); xo = X[b]
    if b == 2: n[2] *= .01
Ti[0] = 409.85
O['GG'] = dict(Tout1_model=rise1(8.36), Tout1_plant=To[0], Tout1_O2=[rise1(8.36, o) for o in (6., 15.)], SO2_to_close=brentq(lambda s: rise1(s)-To[0], 6, 16), Tin=Ti,
    tpd_5000kgh=5000/3.6/np.dot(gas(8.36, 8.9, 1.), c.MW)*.0836*.98*98.079e-6*86400)
O['GG']['load_5000kgh'] = V.sum()*1000/O['GG']['tpd_5000kgh']
for nm, md in (('fit', 0), ('kiss', 1)):                        # gas flow (mol/s) with which each bed alone gives its recorded conversion
    q = []; xo = 0
    for b in range(4):
        tg = 1-(1-X[b])/(1-xo); xo = X[b]; vs = np.geomspace(.05, 400, 160)
        xs = np.array([c.simulate1(np.array([Ti[b]]), np.array([v/A]), th, 1., st[b], 9, 2.0, A, 600., md, int(md == 0), np.array([200]), .99)[0][0] for v in vs])
        i = np.where(xs >= tg)[0]; q.append(float(V[b]/np.interp(tg, xs[:i[0]+1], vs[:i[0]+1])*1000) if len(i) else None)
    O['GG']['flow_'+nm] = q

# ------------------------------------------------------------------ what the misfit means for the designs
O['design'] = {}
for a in (1., 2.3):
    for tg in (.98, .997):
        s = np.array([np.log(a), 0, 0]); nm = opt.design(tg, th+s); g = {'nominal': nm, 'informed': opt.design(tg, E['tr_informed']+s, starts=2, x0=nm['x']), 'uninformed': opt.design(tg, E['tr_uninformed']+s, starts=2, x0=nm['x'])}
        O['design'][f'{a}|{tg}'] = {k: dict(W=float(v['W']), load=float(v['load'])) for k, v in g.items()}
json.dump(O, open('results/plant_check.json', 'w'), indent=1, default=float); print(json.dumps(O, indent=0, default=float))
