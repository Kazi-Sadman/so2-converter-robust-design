import numpy as np, glob, os
HERE = os.path.dirname(__file__)
def pick(name, target):
    d = np.load(os.path.join(HERE, name + ".npz"))
    m = (d["Xc"] >= target) & d["feasible"]
    if not m.any(): return None
    i = np.where(m)[0][np.argmin(d["W"][m])]
    return dict(W=d["W"][i]/1000, X=d["Xc"][i], x=d["X"][i], dP=d["dP"][i]/1e3, Tmax=d["Tmax"][i],
                phi=d["phi_out"][i].max(), P=d["power_W"][i]/1e3, eta=d["eta_avg"][i])
cases = [("practical_simplified_L0.3_Tin450_s1","simpl L0.3 Tin<=450"),("practical_rigorous_L0.3_Tin450_s1","RIGOR L0.3 Tin<=450"),("practical_simplified_L0.05_s1","simpl, L>=0.05"),("practical_simplified_L0.3_s1","simpl, L>=0.30"),
         ("practical_rigorous_L0.3_s1","RIGOR, L>=0.30 s1"),("practical_rigorous_L0.3_s2","RIGOR, L>=0.30 s2"),
         ("practical_rigorous_L0.5_s1","RIGOR, L>=0.50"),("practical_rigorous_L0.2_s1","RIGOR, L>=0.20")]
for t in (0.96,0.98,0.99,0.995):
    print(f"--- target X>={t}")
    for n,lab in cases:
        if not os.path.exists(os.path.join(HERE,n+".npz")): continue
        p = pick(n,t)
        if p is None: print(f"{lab:20s} not reached"); continue
        print(f"{lab:20s} W={p['W']:6.2f}t X={p['X']:.4f} Tmax={p['Tmax']:.0f} phi_max={p['phi']:.3f} dP={p['dP']:.2f}kPa blower={p['P']:.0f}kW eta={p['eta']:.2f} L={np.round(p['x'][4:],2)} Tin={np.round(p['x'][:4],0)}")
