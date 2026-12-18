import sys; sys.path.insert(0,".")
import numpy as np
from fock import lnS, lnV_exact
from scipy.special import gammaln
worst=1e9; rows=[]
for o in [1,3,5,11,21,51,101,201,401,801]:
    for h in [0.1,0.3,1.0,2.0,4.0,8.0]:
        c=h/(2*np.sqrt(2*(o+1)))
        if c>=0.25: continue
        lterm=(o-1)*np.log(4)+gammaln(o+1)-2*o*np.log(h)
        bound=o*np.log(4)+gammaln(o+1)-2*o*np.log(h)+(1-2*c)*h*h/2-(o+1)*np.log(1-2*c)+h*h/(4*c)-h*h
        simple=lterm+np.sqrt(2*(o+1))*h+h*h+np.log(4)
        m=max(lnS(o,h,t,c,nr=1200,nb=2400) for t in np.linspace(0,h,9))
        worst=min(worst,bound-m,simple-bound)
        rows.append((o,h,m,bound,simple,lnV_exact(o,h)))
for r in rows: print("o=%d h=%.1f maxS=%.3f bound=%.3f simple=%.3f lnV_o=%.3f  gain_vs_V=%.3f"%(r+(r[5]-r[2],)))
print("min slack (bound-maxS, simple-bound):",worst)
