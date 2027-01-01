"""best catalyst split of the three benchmark converters with the best-fit kinetics (used by ml_kinetics.py)"""
import numpy as np, core as c
from scipy.optimize import minimize
F8 = np.array([8., 13., 0., 79.]); TIN = [410., 438., 432., 427.]; th = np.load('results/ensembles.npz')['th']; SPLITS = []
for load, X, nb in ((120, .94, 2), (145, .96, 3), (165, .98, 4)):
    V = load*1e-3*F8[0]*X*98.079e-6*86400; Ti = np.array(TIN[:nb])
    def w(z): q = np.exp(np.r_[z, 0]-max(z.max(), 0)); return q/q.sum()
    f = lambda z: np.log(1-c.simulate1(Ti, V*w(z), th, 1., F8, 9, 1.184, 1., 600., 0, 1, np.array([30]), .99)[0][-1])
    r = min((minimize(f, z0, method='Nelder-Mead', options=dict(xatol=5e-3, fatol=1e-4, maxiter=300)) for z0 in (np.zeros(nb-1), -np.linspace(1, .2, nb-1))), key=lambda r: r.fun)
    SPLITS.append((TIN[:nb], V, w(r.x).tolist()))
if __name__ == '__main__': print(SPLITS)
