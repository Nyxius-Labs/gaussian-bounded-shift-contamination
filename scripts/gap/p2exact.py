import sys; sys.path.insert(0,".")
import numpy as np
from fock import lnS, lnV_exact
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
exec(open("./p2scale.py").read().split("for s in")[0])
for s in [0.5,0.733,1.0]:
  for L in [50,100,200]:
    o=int(2*s*L); o=o if o%2 else o+1; h=s*np.sqrt(L)
    def cost(c): return max(lnS(o,h,t,c,nr=900,nb=1800) for t in np.linspace(0,h,7))
    r=minimize_scalar(cost,bounds=(0.01,0.45),method='bounded',options={'xatol':2e-3})
    c=r.x
    bnd=o*np.log(4)+gammaln(o+1)-2*o*np.log(h)-(o+1)*np.log(1-2*c)+(1-2*c)*h*h/2+h*h*max(0,1/(4*c)-1)
    print(f"s={s} L={L} o={o} h={h:.2f}: exact tapered max_t lnS/L={r.fun/L:.4f} (c={c:.3f}); bound(ii)/L={bnd/L:.4f}; U(s)={U(s)[0]:.4f}; untapered lnV_o/L={lnV_exact(o,h)/L:.4f}; UV(s)={UV(s):.4f}",flush=True)
