import numpy as np, sys
sys.path.insert(0,'.')
from h3_cert import *
from numpy.polynomial import chebyshev as C
r=1.0
print("alpha eps type delta/eps^2 K k o_paper a  Delta  Delta_pred  lnV/D2  witness_lnV/D2  k*ln(4k/er^2)")
for al in [0.1,0.25,0.4]:
    u=al/(1-al); phi0=np.arcsin(u); L=np.log(4/(1-2*al)); Cc=L/phi0**2
    for eps in [0.1,0.05,0.02,0.01]:
        w=eps**5; h=r+eps/2; k=kmax(al,eps,r); lg=np.log(1/eps)
        # paper witness at delta=0
        th=np.arcsin(eps/(2*h)); o=k+3
        Do=2*(1-al)*(np.sin(o*th)-u); wit=lnVK(o,h)-2*np.log(Do/2) if o*th<np.pi/2 else np.nan
        tgt=k*np.log(4*k/(np.e*r*r))
        # type S near pair, D=eps
        om=2*(phi0+eps)/eps; marg=(1-al)*(np.sin(phi0+eps)-u)
        for dm in [0,1e-4,1e-2,1.0,Cc]:
            d=dm*eps**2; numax=d+w
            eta=np.exp(-numax*om**2/2)*marg/16
            A=np.sqrt(4*np.log(48/(np.exp(-numax*om**2/2)*marg)))
            c,H,K,a,et=build('sin',om,h,numax,eta,np.sqrt(eps)/lg,A)
            t=np.linspace(-h,h,200001)
            Rm=[]; Lm=[]
            for nuR in [d,d+w]:
                Rm.append((1-al)*at(c,H,nuR,eps/2,K)+al*ext(c,H,nuR,-h,h,K,1))
            for nuL in [0,w]:
                Lm.append((1-al)*at(c,H,nuL,-eps/2,K)+al*ext(c,H,nuL,-h,h,K,-1))
            Dl=min(min(Rm),-max(Lm)); pred=np.exp(-numax*om**2/2)*marg-(et+3*np.exp(-a*a/(4*max(numax,1e-300))))
            lnV=np.log(2*(1+et)**2)+lnVK(K,max(H,r))
            print(f"{al} {eps} S {dm:.3g} {K} {k} {o} {a:.3f} {Dl:.3e} {pred:.3e} {lnV-2*np.log(Dl):.1f} {wit:.1f} {tgt:.1f}")
        # type C, centred at S atom, D=eps
        D=eps; hC=r+D
        for d in [Cc*eps**2,10*Cc*eps**2,0.01,0.1,0.5]:
            om=np.sqrt(2*L/d); numax=d+w
            eta=(1-2*al)/32; A=np.sqrt(4*np.log(96/(1-2*al)))
            c,H,K,a,et=build('cos',om,hC,numax,eta,0.0,A)
            tS=np.linspace(-r,r,100001); tB=np.linspace(D-r,D+r,100001)
            Sm=[];Bm=[]
            for nu in [0,w]:
                Sm.append((1-al)*at(c,H,nu,0.0,K)+al*ext(c,H,nu,-r,r,K,-1))
            for nu in [d,d+w]:
                Bm.append((1-al)*at(c,H,nu,D,K)+al*ext(c,H,nu,D-r,D+r,K,1))
            Dl=(min(Bm)-max(Sm))/2
            lnV=np.log(2*(1+et)**2)+lnVK(K,max(H,r))
            print(f"{al} {eps} C {d/eps**2:.3g} {K} {k} {o} {a:.3f} {Dl:.3e} {(1-2*al)/4:.3e} {lnV-2*np.log(Dl):.1f} {wit:.1f} {tgt:.1f}")
