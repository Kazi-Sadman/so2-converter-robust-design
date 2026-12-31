"""study2/figures.py -- the five figures of the revised paper, drawn from results/ (run run_all.py first).
Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic)."""
import os, sys, json
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.chdir(HERE); os.makedirs('figs', exist_ok=True)
import core as c, fit_kinetics as fk
from scipy.optimize import brentq
_noop = lambda *a, **k: None
HELP = globals().get('HELPERS', {}); check = HELP.get('check_figure', _noop)
if 'apply_figure_style' in HELP: HELP['apply_figure_style']()
else: plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 8})
R = json.load(open('results/results.json')); E = np.load('results/ensembles.npz'); th = E['th']
CN, CI, CU, GR = '#222222', '#0072B2', '#D55E00', '#777777'          # nominal / informed / uninformed / neutral
def letter(ax, l): ax.text(-.17, 1.04, l, transform=ax.transAxes, fontweight='bold', fontsize=10)
def xeq_T(f, TC, P):
    f = np.asarray(f, float); K = c.kp(TC+273.15)
    def g(x): n = c.comp(f, x*f[0]); p = P*n/n.sum(); return p[2]/(K*p[0]*np.sqrt(p[1]))-1
    return brentq(g, 1e-6, 1-1e-9)
def slipaxis(ax, axis, ticks):
    A = ax.xaxis if axis == 'x' else ax.yaxis; (ax.set_xscale if axis == 'x' else ax.set_yscale)('log')
    A.set_major_locator(FixedLocator(ticks)); A.set_major_formatter(FixedFormatter([f'{t:g}' for t in ticks])); A.set_minor_locator(NullLocator())
def save(fig, name): fig.savefig(f'figs/{name}.png'); check(fig, f'figs/{name}.png', final_width_in=7.2, min_pt=7); plt.close(fig)

# Shows: Figure 3: X-T diagrams.
fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.1), layout='constrained'); Tg = np.linspace(400, 700, 200); a = ax[0]
F8 = np.array([8., 13., 0., 79.]); a.plot(Tg, [100*xeq_T(F8, t, 1.) for t in Tg], color=CI, ls='--'); a.plot(Tg, [100*xeq_T(c.FEED, t, 1.184) for t in Tg], color=CU)
x_ = np.linspace(0, .82, 60); a.plot([c.T_ad(F8, 410., q*8) for q in x_], 100*x_, color=CI, lw=.8, ls=':'); a.plot([c.T_ad(c.FEED, 410., q*c.FEED[0]) for q in x_], 100*x_, color=CU, lw=.8, ls=':')
a.plot([601.8, 485.3, 443, 430.3], [74, 92.4, 96.7, 98], 'o', color=CI, ms=5); a.plot(656.03, 74, 'X', color=CU, ms=8)
a.text(618, 22, 'single-absorption\nplant, 8 % SO$_2$\n(EPA 1976)', color=CI, fontsize=8); a.annotate('design report bed 1\n(10.4 % SO$_2$)', (656, 74.5), (640, 89), fontsize=8, color='#A34700', ha='left', arrowprops=dict(arrowstyle='-', color='#A34700', lw=.6))
a.set(xlabel='Temperature (°C)', ylabel='SO$_2$ conversion (%)', xlim=(400, 720), ylim=(0, 103)); letter(a, 'a')
b = ax[1]; r = next(t for t in R['table'] if t['design'] == 'informed 0.997'); x = np.array(r['x']); n0 = c.FEED.copy(); xp = 0
b.plot(Tg, [100*xeq_T(c.FEED, t, 1.184) for t in Tg], color=CU)
n3 = c.comp(c.FEED, r['bedX'][2]*c.FEED[0]); n3[2] *= .01; b.plot(Tg, [100*(1-(1-xeq_T(n3, t, 1.184))*(1-r['bedX'][2])) for t in Tg], color=GR, ls='--')
for i in range(4):
    X2 = r['bedX'][i]; q = np.linspace(xp, X2, 30); b.plot([c.T_ad(n0, x[i], (s-xp)*c.FEED[0]) for s in q], 100*q, color=CI, lw=2); T2 = c.T_ad(n0, x[i], (X2-xp)*c.FEED[0]); n0 = c.comp(n0, (X2-xp)*c.FEED[0])
    if i < 3: b.plot([T2, x[i+1]], [100*X2]*2, color=GR, lw=.8)
    if i == 2: n0[2] *= .01
    xp = X2
b.text(545, 27, 'bed 1', color=CI, fontsize=8); b.text(452, 76, 'bed 2', color=CI, fontsize=8, ha='right'); b.text(612, 80, 'equilibrium after\nSO$_3$ removal', color='#6B6B6B', fontsize=8); b.text(640, 30, 'equilibrium,\nfresh feed', color='#A34700', fontsize=8)
b.set(xlabel='Temperature (°C)', ylabel='SO$_2$ conversion (%)', xlim=(400, 720), ylim=(0, 103)); letter(b, 'b'); save(fig, 'Fig3')

# Shows: Figure 1: kinetics.
fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.1), layout='constrained'); a = ax[0]; idx = E['idx']; rx = fk.r_exp[idx]; pr = rx*np.exp(E['e'])
for P0, mk, col in ((2.5, 'o', '#56B4E9'), (5, 's', '#0072B2'), (10, '^', '#003B5C')):
    m = abs(fk.P[idx]-P0) < 1.3
    if m.any(): a.plot(rx[m], pr[m], mk, ms=4, color=col, alpha=.8, label=f'{P0:g} atm')
l = [2e-7, 5e-4]; a.plot(l, l, color=CN, lw=.8); a.plot(l, [2*q for q in l], color=GR, lw=.7, ls='--'); a.plot(l, [.5*q for q in l], color=GR, lw=.7, ls='--')
a.set(xscale='log', yscale='log', xlabel='Measured rate (mol kg$^{-1}$ s$^{-1}$)', ylabel='Fitted rate (mol kg$^{-1}$ s$^{-1}$)'); lo = min(rx.min(), pr.min())*.6; hi = max(rx.max(), pr.max())*1.7; a.set(xlim=(lo, hi), ylim=(lo, hi)); a.legend(loc='upper left', handletextpad=.2); letter(a, 'a')
b = ax[1]; Tc = np.linspace(360, 630, 60); lk = lambda S: S[:, [0]]-S[:, [1]]/(Tc+273.15); ref = th[0]-th[1]/(Tc+273.15)
for S, col, nm, ha in ((E['PR'], CU, 'laboratory data only', None), (E['full'], CI, 'with loading benchmark', '////')):
    lo, md, hi = np.exp(np.percentile(lk(S), [5, 50, 95], axis=0)-ref); b.fill_between(Tc, lo, hi, color=col, alpha=.22, lw=0); b.plot(Tc, lo, color=col, lw=1, ls='-' if ha else '--'); b.plot(Tc, hi, color=col, lw=1, ls='-' if ha else '--', label=nm)
b.axhline(1, color=CN, lw=.8); b.axvspan(R['fit']['T_C'][0], R['fit']['T_C'][1], color='#999999', alpha=.25, lw=0); b.text(406, .115, 'laboratory\nrange', fontsize=8, ha='left', va='bottom'); b.set_yscale('log'); b.yaxis.set_major_locator(FixedLocator([.1, .2, .5, 1, 2, 5, 10])); b.yaxis.set_major_formatter(FixedFormatter(['0.1', '0.2', '0.5', '1', '2', '5', '10'])); b.yaxis.set_minor_locator(NullLocator())
b.set(xlabel='Temperature (°C)', ylabel='Rate constant / best fit', ylim=(.1, 14), xlim=(358, 632)); b.legend(loc='upper left'); letter(b, 'b'); save(fig, 'Fig1')

# Shows: Figure 2: benchmark and required loading.
fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.2), layout='constrained', width_ratios=[1, 1.15]); a = ax[0]; B = R['bench']
for j in range(3):
    for d, key, col, mk in ((-.18, 'prior_conv', CU, 's'), (.02, 'post_conv', CI, 'o')):
        lo, md, hi = [100*(1-q) for q in R['posterior'][key][j]]; a.plot([j+d]*2, [lo, hi], color=col, lw=1.6); a.plot(j+d, md, mk, color=col, ms=5, label={'prior_conv': 'laboratory data only', 'post_conv': 'with loading benchmark'}[key] if j == 0 else None)
    a.plot(j+.2, 100*(1-B['kiss'][j]), 'D', color='white', mec=GR, ms=5, label='plant-fitted rate (Kiss et al.)' if j == 0 else None); a.plot([j-.32, j+.32], [100*(1-B['target'][j])]*2, color=CN, lw=1.5, label='quoted for industry (EPA 1977)' if j == 0 else None)
slipaxis(a, 'y', [1, 2, 3, 4, 6, 8, 12, 20]); a.set_xticks(range(3), ['2 beds\n120 L/(t/d)', '3 beds\n145 L/(t/d)', '4 beds\n165 L/(t/d)']); a.set(ylabel='Unconverted SO$_2$ (%)', xlim=(-.5, 2.5), ylim=(.9, 40)); a.legend(loc='upper right', fontsize=7.5); letter(a, 'a')
b = ax[1]
for en, col, mk, ls in (('uninformed', CU, 's', '--'), ('informed', CI, 'o', '-'), ('nominal', CN, '^', ':')):
    p = [(R['designs'][f'{en}|{t}']['load'], 100*(1-t)) for t in (.96, .97, .98, .99, .995, .997, .998) if R['designs'].get(f'{en}|{t}')]; p = np.array(p); b.plot(p[:, 1], p[:, 0], mk+ls, color=col, ms=4.5, label={'nominal': 'nominal (best fit)', 'informed': 'robust, with benchmark', 'uninformed': 'robust, laboratory data only'}[en])
b.fill_between([.09, .3], 170, 200, color='#999999', alpha=.45, lw=0, label='industrial double absorption (CPCB)'); r0 = R['table'][0]; b.plot(100*(1-r0['X']), r0['load'], 'X', color='#CC79A7', ms=8, mec=CN, mew=.5, label='original design report')
slipaxis(b, 'x', [.2, .3, .5, 1, 2, 3, 5]); b.invert_xaxis(); b.set(xlabel='Unconverted SO$_2$ (%)', ylabel='Catalyst loading, L/(t/d)', xlim=(6, .17), ylim=(0, 700)); b.legend(loc='upper left', fontsize=7.5); letter(b, 'b'); save(fig, 'Fig2')

# Shows: Figure 4: out-of-sample performance of fixed designs.
Z = np.load('results/test_conversions.npz'); order = [('As_reported', 'Design report'), ('Earlier_corrected_baseline', 'Earlier corrected baseline'), ('nominal_0.98', 'Nominal, 98 %'), ('informed_0.98', 'Robust with benchmark, 98 %'), ('uninformed_0.98', 'Robust, laboratory only, 98 %'), ('nominal_0.997', 'Nominal, 99.7 %'), ('informed_0.997', 'Robust with benchmark, 99.7 %'), ('uninformed_0.997', 'Robust, laboratory only, 99.7 %')]
mass = {t['design'].replace(' ', '_'): t['W'] for t in R['table']}; fig, a = plt.subplots(figsize=(6.8, 3.4), layout='constrained')
for i, (k, nm) in enumerate(order):
    for d, pre, col, mk in ((-.14, 'u_', CU, 's'), (.14, '', CI, 'o')):
        q = 100*(1-np.percentile(Z[pre+k], [5, 50, 95])); a.plot([q[0], q[2]], [i-d]*2, color=col, lw=1.8); a.plot(q[1], i-d, mk, color=col, ms=5, label=None if i else {'u_': 'laboratory data only', '': 'with loading benchmark'}[pre])
slipaxis(a, 'x', [.2, .3, .5, 1, 2, 3, 5, 10]); a.set_yticks(range(8), [f'{nm}  ({mass[k]:.1f} t)' for k, nm in order]); a.invert_yaxis(); a.axvline(2, color=GR, lw=.8, ls='--'); a.axvline(.3, color=GR, lw=.8, ls='--'); a.set(xlabel='Unconverted SO$_2$ (%), median and 5–95 % range over kinetic sets not used in design', xlim=(.12, 16), ylim=(7.6, -.95)); a.text(2.06, -.55, 'target 98 %', fontsize=8); a.text(.31, -.55, 'target 99.7 %', fontsize=8)
a.legend(loc='lower right', title='kinetic uncertainty'); save(fig, 'Fig4')

# Shows: Figure 5: sensitivity of required loading.
S = R['sens']; fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.6), layout='constrained', sharey=True); keys = [k.rsplit('|', 1)[0] for k in S if k.endswith('|0.98')]; keys = [k for k in keys if k != 'nominal|Base case']
lab = lambda k: k.split('|')[1]
for a, tg, l in ((ax[0], .98, 'a'), (ax[1], .997, 'b')):
    for i, k in enumerate(keys):
        en = k.split('|')[0]; v = S.get(f'{k}|{tg}'); ref = R['designs'][f'{en}|{tg}']['load']; col, mk = {'nominal': (CN, '^'), 'informed': (CI, 'o'), 'uninformed': (CU, 's')}[en]
        if v: a.plot([ref, v['load']], [i]*2, color=col, lw=.9); a.plot(v['load'], i, mk, color=col, ms=5)
    for en, col, ls in (('nominal', CN, ':'), ('informed', CI, '-'), ('uninformed', CU, '--')): a.axvline(R['designs'][f'{en}|{tg}']['load'], color=col, lw=.9, ls=ls, label={'nominal': 'nominal', 'informed': 'robust, with benchmark', 'uninformed': 'robust, laboratory only'}[en], zorder=0)
    a.set(xlabel='Catalyst loading, L/(t/d)', title=f'{100*tg:g} % conversion', xlim=(0, None)); a.grid(axis='y', lw=.3, color='#DDDDDD'); letter(a, l)
ax[0].set_yticks(range(len(keys)), [lab(k) for k in keys]); ax[0].invert_yaxis(); h, l_ = ax[0].get_legend_handles_labels(); fig.legend(h, l_, loc='outside lower center', ncols=3); save(fig, 'Fig5')

# Shows: Figure 6: J Plant comparison and its effect on the required loading (run plant_check.py first).
if os.path.exists('results/plant_check.json'):
    Q = json.load(open('results/plant_check.json')); J = Q['J']; fig, ax = plt.subplots(1, 2, figsize=(6.9, 3.3), layout='constrained'); a = ax[0]; x = 100*np.array(J['X2']); u = lambda v: 100*(1-np.array(v)); q = np.array(J['q'])
    a.fill_between(x, u(q[:, 0]), u(q[:, 2]), color=CI, alpha=.22, lw=0); a.plot(x, u(q[:, 1]), color=CI, lw=1.6, marker='o', ms=4, label='benchmark-weighted, median and 5–95 %'); a.plot(x, u(J['fit']), color=CN, lw=1.2, ls='--', marker='^', ms=4, label='best fit to laboratory data'); a.plot(x, u(J['kiss']), color='#7A4EAB', lw=1.2, ls='-.', marker='D', ms=4, label='plant-fitted rate [1]')
    a.axhspan(*sorted(u([J['stack'][0], J['stack'][1]])), color='#999999', alpha=.35, lw=0); a.axhline(u(J['reported']), color='#555555', lw=1); a.text(80, .515, 'conversion stated, 99.5 %', fontsize=8, va='bottom'); a.text(80, .33, 'from stack SO$_2$, 350–500 ppm', fontsize=8, va='center')
    slipaxis(a, 'y', [.1, .2, .5, 1, 2]); a.set(xlabel='Conversion entering pass 3 (%)', ylabel='Unconverted SO$_2$ (%)', ylim=(.08, 3.6), xlim=(79.5, 91.5)); a.legend(loc='upper right', fontsize=7.5); letter(a, 'a')
    b = ax[1]; b.axhspan(170, 200, color='#999999', alpha=.3, lw=0); b.text(2.45, 204, 'typical, CPCB [16]', fontsize=8, ha='right', va='bottom')
    for j, (en, col, mk, hh, nm) in enumerate((('nominal', CN, '^', '', 'nominal'), ('informed', CI, 'o', '//', 'robust, with benchmark'), ('uninformed', CU, 's', '..', 'robust, laboratory only'))):
        v = [Q['design'][f'{A_}|0.997'][en]['load'] for A_ in ('1.0', '2.3')]; bb = b.bar(np.arange(2)*1.9+.52*(j-1)+.35, v, .46, color='white', edgecolor=col, hatch=hh, lw=1.2, label=nm); b.bar_label(bb, fmt='%.0f', fontsize=8, padding=2)
    b.set(xticks=[.35, 2.25], ylabel='Loading for 99.7 %, L/(t/d)', ylim=(0, 540)); b.set_xticklabels(['kinetics as fitted', 'rates × 2.3\n(J Plant)']); b.legend(loc='upper right', fontsize=7.5); letter(b, 'b'); save(fig, 'Fig6')
