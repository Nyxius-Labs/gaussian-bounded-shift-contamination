import numpy as np
from numpy.polynomial import chebyshev as C, hermite_e as He
al=0.25; u=al/(1-al); phi0=np.arcsin(u)
def Rfun(o,hp):
    c=np.zeros(o+1); c[o]=(-1)**((o-1)//2)
    return lambda y: C.chebval(y/hp,c)
def heat(R,o,d,t):
    if d==0: return R(t)
    z,w=He.hermegauss(o//2+3); w=w/w.sum()
    return (R(t[:,None]+np.sqrt(d)*z[None,:])*w).sum(1)
for eps in [0.1,0.05,0.02,0.01]:
    r=1.0; h=r+eps/2
    for a in [0.0, np.sqrt(eps)]:
        hp=h+a; th=np.arcsin(eps/(2*hp)); kap=phi0/th
        o=int(np.floor(kap+4)); o = o if o%2 else o-1
        R=Rfun(o,hp); t=np.linspace(-h,h,40001)
        out=[]
        for m in [0,1e-3,1e-2,0.1,0.3,1,3]:
            d=m*eps**2
            Rd=heat(R,o,d,t); at=heat(R,o,d,np.array([eps/2]))[0]
            M=(1-al)*at+al*Rd.min(); damp=np.exp(-d*o**2/(2*hp**2))
            out.append(f"{m:g}:{M/damp:+.4f}")
        print(f"eps={eps} a={a:.3f} o={o} M0/(1-al)={(1-al)*np.sin(o*th)-al:.4f} |", " ".join(out))
