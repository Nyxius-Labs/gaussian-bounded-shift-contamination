import numpy as np, sys
sys.path.insert(0,'.')
from h3_cert import *
r=1.0
def certS(al,eps,D,d,w):
    u=al/(1-al); phi0=np.arcsin(u)
    be=eps if D<2*eps else min(phi0/2,(np.pi/2-phi0)/2)
    om=2*(phi0+be)/D; hD=r+D/2; numax=d+w
    marg=(1-al)*(np.sin(phi0+be)-u); damp=np.exp(-numax*om**2/2)
    c,H,K,a,et=build('sin',om,hD,numax,damp*marg/16,np.sqrt(eps)/np.log(1/eps),np.sqrt(4*np.log(48/(damp*marg))))
    R=min((1-al)*at(c,H,nu,D/2,K)+al*ext(c,H,nu,-hD,hD,K,1) for nu in [d,d+w])
    Lm=max((1-al)*at(c,H,nu,-D/2,K)+al*ext(c,H,nu,-hD,hD,K,-1) for nu in [0,w])
    Dl=min(R,-Lm); return (np.log(2*(1+et)**2)+lnVK(K,max(H,r))-2*np.log(Dl)) if Dl>0 else np.inf, K
def certC(al,eps,D,d,w):
    L=np.log(4/(1-2*al)); om=np.sqrt(2*L/d); hC=r+D; numax=d+w
    c,H,K,a,et=build('cos',om,hC,numax,(1-2*al)/32,0.0,np.sqrt(4*np.log(96/(1-2*al))))
    S=max((1-al)*at(c,H,nu,0.0,K)+al*ext(c,H,nu,-r,r,K,-1) for nu in [0,w])
    B=min((1-al)*at(c,H,nu,D,K)+al*ext(c,H,nu,D-r,D+r,K,1) for nu in [d,d+w])
    Dl=(B-S)/2; return (np.log(2*(1+et)**2)+lnVK(K,max(H,r))-2*np.log(Dl)) if Dl>0 else np.inf, K
print("alpha eps D/eps worst_over_delta(min(S,C)) at_delta/eps^2 cost_delta0 witness target")
for al in [0.25,0.4]:
    u=al/(1-al)
    for eps in [0.05,0.02,0.01]:
        k=kmax(al,eps,r); h=r+eps/2; th=np.arcsin(eps/(2*h)); o=k+3
        wit=lnVK(o,h)-2*np.log((1-al)*(np.sin(o*th)-u)); tgt=k*np.log(4*k/(np.e*r*r))
        for Dm in [1,2,5,20]:
            D=Dm*eps; worst=-1; wd=None
            for dm in np.logspace(-2,3,16):
                d=dm*eps**2
                cs=certS(al,eps,D,d,eps**5)[0] if dm<=60 else np.inf
                cc=certC(al,eps,D,d,eps**5)[0] if dm>=0.3 else np.inf
                m=min(cs,cc)
                if m>worst: worst,wd=m,dm
            c0=certS(al,eps,D,0.0,eps**5)[0]
            print(f"{al} {eps} {Dm} {worst:.1f} {wd:.3g} {c0:.1f} {wit:.1f} {tgt:.1f}",flush=True)
