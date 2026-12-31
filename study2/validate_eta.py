"""Generalised-modulus eta (core.eta_gen) versus the Stefan-Maxwell BVP, over states visited by the converter, for best-fit and perturbed kinetics."""
import numpy as np, core as c, ms_pellet_model as ms
def run(theta_list, n=150, seed=5):
    rng = np.random.default_rng(seed); out = []
    for it, (th, act) in enumerate(theta_list):
        th_eff = np.array([th[0]+np.log(act), th[1], th[2]]); ms.THETA = th_eff
        k = 0
        while k < n:
            f = c.FEED.copy(); b4 = rng.random() < .25; lean = rng.random() < .3
            if lean: f = np.array([8., 13., 0., 79.])
            if b4:
                X3 = rng.uniform(.88, .985); xi3 = X3*f[0]; f = c.comp(f, xi3); f[2] *= .01
            xi = rng.uniform(.0, .97)*f[0]; T = c.T_ad(f, rng.uniform(400, 480), xi); nn = c.comp(f, xi); Tk = T+273.15
            p = c.PIN*nn/nn.sum(); Kp = c.kp(Tk); ph = p[2]/(Kp*p[0]*np.sqrt(p[1]))
            if ph > .95 or Tk > 920: continue
            kk = np.exp(th_eff[0]-th_eff[1]/Tk)
            e = c.eta_gen(kk, np.exp(th[2]), Kp, p[0], p[1], p[2], Tk, c.PIN, 1000.)
            x = p/c.PIN
            try: s = ms.solve_pellet(Tk, c.PIN, dict(SO2=x[0], O2=x[1], SO3=x[2], N2=x[3]), 600.)
            except Exception: continue
            if not s['success']: continue
            out.append((it, Tk, ph, float(b4), e, s['eta_rigorous'])); k += 1
    return np.array(out)
