import sys; sys.path.insert(0,".")
import numpy as np
from fock import lnS
from scipy.optimize import minimize_scalar
for o,h in [(101,1.0),(401,1.0),(1601,1.0),(401,2.0),(1601,2.0)]:
    base_e=lnS(o,h,h); base_c=lnS(o,h,0.0)
    def cost(lc):
        c=np.exp(lc); return max(lnS(o,h,t,c,nr=800,nb=1600) for t in np.linspace(0,h,6))
    r=minimize_scalar(cost,bounds=(np.log(0.02*h/np.sqrt(o)),np.log(5*h/np.sqrt(o))),method='bounded',options={'xatol':1e-3})
    c=np.exp(r.x); ts=np.linspace(0,h,11); vals=[lnS(o,h,t,c) for t in ts]
    print(f"o={o} h={h} edge={base_e:.2f} centre={base_c:.2f} gap={base_e-base_c:.2f} 2h*sqrt(o)={2*h*np.sqrt(o):.2f} | taper c*sqrt(o)/h={c*np.sqrt(o)/h:.3f} maxS={max(vals):.2f} argmax t={ts[int(np.argmax(vals))]:.2f} gain={base_e-max(vals):.2f} (maxS-centre)/(h sqrt o)={(max(vals)-base_c)/(h*np.sqrt(o)):.3f}",flush=True)
