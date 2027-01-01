"""study2/fit_metrics.py -- error measures of three rate laws on the 105 laboratory rates (main Section 4.2). Residual e = ln(predicted/measured rate).
Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic)."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
from ml_kinetics import idx, pS, pO, p3, T, rx, y, g, hwi, fit, TK, c
from kinetics_models import rate_calderbank
al = np.ones(len(y), bool); th = np.load('results/ensembles.npz')['th']
lso = np.empty(len(y))
for s in np.unique(g): lso[g == s] = hwi(fit(g != s), g == s)
P = {'refit': hwi(th, al), 'refit, series left out': lso, 'Calderbank': np.log(rate_calderbank(T[idx], pS[idx], pO[idx], p3[idx])),
     'Kiss': np.array([np.log(r) if r > 0 else np.nan for r in (c.rate_kiss(t, a, b, d) for t, a, b, d in zip(TK, pS[idx], pO[idx], p3[idx]))])}   # its own Kp puts some points beyond equilibrium

O = {}
for k, p in P.items():
    ok = np.isfinite(p); p, yy = p[ok], y[ok]; e = p-yy; O[k] = dict(n=int(ok.sum()), rmse=float(np.sqrt(np.mean(e**2))), mae=float(np.mean(abs(e))), median_factor=float(np.exp(np.median(e))), within2=float(np.mean(abs(e) < np.log(2))), R2=float(1-np.sum(e**2)/np.sum((yy-yy.mean())**2)), rmse_unbiased=float(np.std(e)))
    print(k, {a: round(b, 3) for a, b in O[k].items()})
json.dump(O, open('results/fit_metrics.json', 'w'), indent=1)
