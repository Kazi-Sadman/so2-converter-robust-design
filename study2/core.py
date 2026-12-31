"""
study2/core.py -- fast (numba) steady-state model of a multi-bed adiabatic SO2 converter.

One self-contained kernel used for every result of the revised paper:
  * thermodynamics: NASA-7 derived Cp, dH and Kp (reactor/thermo_nasa.py)              [energy balance, Kp]
  * kinetics: Hougen-Watson form  r = a k pO2 pSO2 (1-phi)/(1+K pSO3)^2                [intrinsic]
  * internal diffusion: generalised (Aris/Bischoff) Thiele modulus evaluated on the full reversible rate law,
    with species-specific diffusivities linked by stoichiometry; validated against the Stefan-Maxwell BVP of
    maxwell_stefan/ms_pellet_model.py (validate_eta.py)
  * Ergun pressure drop with dp = 6 Vp/Ap of the ring
`a` is a dimensionless activity factor multiplying the intrinsic rate (1 = laboratory catalyst).

Author: M. R. Ahmed (KUET). Code assistance: Claude (Anthropic).
"""
import os, sys
import numpy as np
from numba import njit, prange
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for s in ("reactor", "kinetics", "maxwell_stefan", "data"):
    sys.path.insert(0, os.path.join(ROOT, s))
import thermo_nasa as tn
from fuller_diffusivities import D_fuller_calibrated

SP = ("SO2", "O2", "SO3", "N2")
CPC = np.array([tn.CP[s] for s in SP]); DH = tn.DH_R; LK = np.array(tn.LNKP_COEF)
MW = np.array([64.06, 32.0, 80.06, 28.01])
OD, ID, HT = 13e-3, 5e-3, 14e-3
VP = np.pi/4*(OD**2-ID**2)*HT; AP = np.pi*OD*HT+np.pi*ID*HT+2*np.pi/4*(OD**2-ID**2)
LC = VP/AP; DP = 6*LC; EPS_P, TAU, EPS_B = 0.43, 3.5, 0.40
# molecular diffusivities in N2 at 720 K, 1 atm (calibrated Fuller): SO2, O2, SO3
DM = np.array([D_fuller_calibrated(s, "N2", 720.0, 1.0) for s in ("SO2", "O2", "SO3")])
KMOLH = 1000/3600
FEED = np.array([63.74, 64.49, 0.0, 482.38])*KMOLH            # design report material balance, mol/s
TPD = FEED[0]*0.98*98.079e-6*86400                            # t/d H2SO4-equivalent at 98 % conversion
XG, WG = np.polynomial.legendre.leggauss(8); XG = 0.5*(XG+1); WG = 0.5*WG

@njit(cache=True, fastmath={'contract','arcp','reassoc'}, error_model='numpy')
def H(i, T):
    a, b, c, d = CPC[i]
    return a*(T-25)+b/2*(T**2-625)+c/3*(T**3-15625)+d/4*(T**4-390625)
@njit(cache=True, fastmath={'contract','arcp','reassoc'}, error_model='numpy')
def Cp(i, T):
    a, b, c, d = CPC[i]
    return a+T*(b+T*(c+T*d))
@njit(cache=True, fastmath={'contract','arcp','reassoc'}, error_model='numpy')
def kp(Tk):
    return np.exp(LK[0]+LK[1]/Tk+LK[2]*np.log(Tk))
@njit(cache=True, fastmath={'contract','arcp','reassoc'}, error_model='numpy')
def comp(n0, xi):
    return np.array([n0[0]-xi, n0[1]-0.5*xi, n0[2]+xi, n0[3]])
@njit(cache=True, fastmath={'contract','arcp','reassoc'}, error_model='numpy')
def T_ad(n0, Tin, xi):
    n = comp(n0, xi); hin = 0.0; c = 0.0
    for i in range(4): hin += n0[i]*H(i, Tin); c += n[i]*Cp(i, Tin)
    T = Tin-DH*xi/c
    for _ in range(4):
        g = xi*DH-hin; c = 0.0
        for i in range(4): g += n[i]*H(i, T); c += n[i]*Cp(i, T)
        T -= g/c
    return T
@njit(cache=True, fastmath={'contract','arcp','reassoc'}, error_model='numpy')
def rate(k, K, Kp, s, o, t):
    """model 0: refitted Hougen-Watson; partial pressures in atm; mol/(kg s)"""
    return k*o*s*(1-t/(Kp*s*np.sqrt(o)))/(1+K*t)**2
@njit(cache=True, fastmath={'contract','arcp','reassoc'}, error_model='numpy')
def rate_kiss(Tk, s, o, t):
    Kp = np.exp(-10.68+11300/Tk)
    return 1000*2.1125e5*np.exp(-10682/Tk)*o*s*(1-t/(Kp*s*np.sqrt(o)))/(22.414*(1+14.641*s+6.5775*t)**2)
@njit(cache=True, fastmath={'contract','arcp','reassoc'}, error_model='numpy')
def eta_gen(k, K, Kp, s, o, t, Tk, P, rho_p):
    """generalised modulus: phi = L r_s / sqrt(2 int_{eq}^{s} D r dC), eta = tanh(phi)/phi"""
    ro, rt = 0.5*DM[0]/DM[1], DM[0]/DM[2]
    # equilibrium extent d (atm of SO2 consumed) by bisection
    lo, hi = 0.0, min(s, o/ro)*(1-1e-9)
    for _ in range(40):
        m = 0.5*(lo+hi)
        if (t+rt*m) < Kp*(s-m)*np.sqrt(o-ro*m): lo = m
        else: hi = m
    d = lo
    rs = rate(k, K, Kp, s, o, t)
    I = 0.0
    for j in range(8):
        # quadratic map clusters nodes toward the surface where the rate is largest
        u = XG[j]; x = d*u*u
        I += WG[j]*2*u*d*rate(k, K, Kp, s-x, o-ro*x, t+rt*x)
    if not (I > 1e-25 and rs > 0): return 1.0
    De = EPS_P/TAU*DM[0]*(Tk/720.0)**1.75/P
    f = 101325/(8.314*Tk)                       # atm -> mol/m3
    ph = LC*rho_p*rs/np.sqrt(2*De*rho_p*max(I, 1e-300)*f)
    return np.tanh(ph)/ph if ph > 1e-6 else 1.0
@njit(cache=True, fastmath={'contract','arcp','reassoc'}, error_model='numpy')
def simulate1(Tin, L, th, act, feed, absorb_after, P, A, rhoB, model, eta_on, ns, absorb):
    """returns X_cum[nb], Tout[nb], phi_out[nb], dP[nb], etabar[nb]. model 0 HW, 1 Kiss (apparent), eta_on 0/1"""
    nb = len(Tin); n0 = feed.copy(); K = np.exp(th[2]); rho_p = rhoB/(1-EPS_B)
    X = np.zeros(nb); To = np.zeros(nb); ph = np.zeros(nb); dp = np.zeros(nb); eb = np.zeros(nb)
    def_ = 0
    for b in range(nb):
        h = L[b]/ns[0]; xi = 0.0; cap = min(n0[0], 2*n0[1])*0.99999; es = 0.0
        for q in range(ns[0]):
            ks = np.zeros(4)
            for m in range(4):
                x = xi if m == 0 else (xi+0.5*h*ks[m-1] if m < 3 else xi+h*ks[2])
                if x > cap: x = cap
                if x < 0: x = 0.0
                T = T_ad(n0, Tin[b], x); Tk = T+273.15; n = comp(n0, x); tot = n.sum()
                s = max(P*n[0]/tot, 1e-9); o = max(P*n[1]/tot, 1e-9); t = P*n[2]/tot
                if model == 1:
                    r = act*rate_kiss(Tk, s, o, t); e = 1.0
                else:
                    kk = act*np.exp(th[0]-th[1]/Tk); Kp = kp(Tk)
                    r = rate(kk, K, Kp, s, o, t); e = 1.0
                    if eta_on and r > 0: e = eta_gen(kk, K, Kp, s, o, t, Tk, P, rho_p)
                ks[m] = A*rhoB*e*r
                if m == 0: es += e/ns[0]
            xi = max(min(xi+h/6*(ks[0]+2*ks[1]+2*ks[2]+ks[3]), cap), 0.0)
        T = T_ad(n0, Tin[b], xi); n = comp(n0, xi); tot = n.sum()
        X[b] = 1-n[0]/feed[0]; To[b] = T; eb[b] = es
        ph[b] = (n[2]/tot)/(kp(T+273.15)*(n[0]/tot)*np.sqrt(P*n[1]/tot))
        # Ergun at bed-mean temperature
        md = 0.0; nt = 0.0
        for i in range(4): md += n0[i]*MW[i]/1000; nt += n0[i]
        Tm = 0.5*(Tin[b]+T)+273.15; rho = P*101325*(md/nt)/(8.314*Tm); mu = 3.35e-5*(Tm/683.15)**0.7; u = md/rho/A
        dp[b] = L[b]*(150*mu*(1-EPS_B)**2*u/(EPS_B**3*DP**2)+1.75*(1-EPS_B)*rho*u*u/(EPS_B**3*DP))
        n0 = n
        if b == absorb_after: n0[2] = n0[2]*(1-absorb)
    return X, To, ph, dp, eb
@njit(cache=True, parallel=True, fastmath={'contract','arcp','reassoc'}, error_model='numpy')
def ensemble(Tin, L, TH, ACT, feed, absorb_after, P, A, rhoB, model, eta_on, ns, absorb):
    M = len(TH); X = np.zeros(M); Tm = np.zeros(M)
    for j in prange(M):
        r = simulate1(Tin, L, TH[j], ACT[j], feed, absorb_after, P, A, rhoB, model, eta_on, ns, absorb)
        X[j] = r[0][-1]; Tm[j] = r[1].max()
    return X, Tm

AREA = np.pi*3.0**2/4; RHOB = 600.0; PIN = 1.184
def sim(x, th, act=1.0, feed=FEED, absorb_after=2, P=PIN, A=AREA, rhoB=RHOB, model=0, eta=True, ns=60, absorb=0.99):
    x = np.asarray(x, float); nb = len(x)//2
    X, To, ph, dp, eb = simulate1(x[:nb], x[nb:], np.asarray(th, float), float(act), np.asarray(feed, float), absorb_after, P, A, rhoB, model, int(eta), np.array([ns]), absorb)
    return dict(X=X, Tout=To, phi=ph, dP=dp, eta=eb, W=A*rhoB*x[nb:].sum()/1000, V=A*x[nb:].sum())
def ens(x, TH, ACT, feed=FEED, absorb_after=2, P=PIN, A=AREA, rhoB=RHOB, model=0, eta=True, ns=40, absorb=0.99):
    x = np.asarray(x, float); nb = len(x)//2
    return ensemble(x[:nb], x[nb:], np.asarray(TH, float), np.asarray(ACT, float), np.asarray(feed, float), absorb_after, P, A, rhoB, model, int(eta), np.array([ns]), absorb)
