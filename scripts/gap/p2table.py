import sys; sys.path.insert(0,".")
import numpy as np, mpmath as mp
from scipy.optimize import brentq
from p2saddle import Ue
exec(open("./p2scale.py").read().split("for s in")[0])
mp.mp.dps=40
def ell_exact(s,L):
    n=int(round(2*s*L)); x=mp.mpf(s*s*L/2)
    tail=mp.nsum(lambda M: mp.besseli(M,x),[n+1,mp.inf])
    return float((-x-mp.log(tail))/L)
for s in [0.5,0.733,1.0]:
    print("s=%.3f ell_debye=%.4f exact(L=100)=%.4f exact(L=400)=%.4f"%(s,ell(s),ell_exact(s,100),ell_exact(s,400)),flush=True)
sc=brentq(lambda s:Ue(s)[0]-4,1.0,2.0,xtol=1e-3); print("Ue(s)=4 at s=%.3f"%sc)
lstar=max(ell(x) for x in np.linspace(0.01,0.733,2000))
for s in [0.1,0.2,0.3,0.5,0.733,1.0,1.2,sc]:
    lb=max(ell(x) for x in np.linspace(0.005,s,2000)); print("s=%.3f LB=%.4f UB=%.4f ratio=%.3f"%(s,lb,min(Ue(s)[0],4),min(Ue(s)[0],4)/lb),flush=True)
