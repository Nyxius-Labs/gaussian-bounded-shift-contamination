import numpy as np
from scipy.optimize import minimize_scalar
def E(s,c,tau,Z):
    a=np.arccosh((Z/s).astype(complex)); a=np.where(a.real<0,-a,a)
    return 4*s*a.real-2*c*(Z*Z).real-np.abs(Z-tau)**2
def maxE(s,c,ng=801):
    R=2*s+6; x=np.linspace(-R,R,ng); X,Y=np.meshgrid(x,x); Z=X+1j*Y
    best=-1e9
    for tau in np.linspace(0,s,9):
        v=E(s,c,tau,Z); i=np.unravel_index(np.argmax(v),v.shape)
        # refine
        z0=Z[i]; d=2*R/(ng-1)
        xx=np.linspace(-d,d,81); XX,YY=np.meshgrid(xx,xx); v2=E(s,c,tau,z0+XX+1j*YY)
        best=max(best,v2.max())
    return best
def Ue(s):
    r=minimize_scalar(lambda c:maxE(s,c),bounds=(0,0.49),method='bounded',options={'xatol':1e-4}); return r.fun,r.x
if __name__=="__main__":
    for s in [0.25,0.5,0.733,1.0,1.25,1.5]:
        u,c=Ue(s); print(f"s={s}: untapered max={maxE(s,0.0):.4f}  tapered Ue={u:.4f} at c={c:.4f}",flush=True)
