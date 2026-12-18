import numpy as np
from scipy.optimize import minimize_scalar
def ell(s):
    z=s/4; q=np.sqrt(1+z*z)
    return -s*s/2-2*s*(q+np.log(z/(1+q)))
def ell_old(s): return 2*s*np.log(8/(np.e*s))-17*s*s/32
def U(s):
    f=lambda c: 2*s*np.log(8/(np.e*s))-2*s*np.log(1-2*c)+s*s*((1-2*c)/2+max(0.0,1/(4*c)-1))
    r=minimize_scalar(f,bounds=(1e-9,0.5-1e-9),method='bounded',options={'xatol':1e-12}); return r.fun,r.x
def UV(s):
    # exact asymptotic of ln V_o (untapered) at o=2s L, h^2=s^2 L: sum_j term_{o-j}, Laplace over j=x*o
    # term_{o-i}/term_{o-i+1}=(o-i+1)h^2(2o-2i+1)^2/(i^2(2o-i)^2); with i=y o: per-o log ratio ln[(1-y) s^2/(2s) ... ]
    o=1.0; hh=s*s/(2*s)  # h^2/o in units: h^2=s^2 L, o=2 s L -> h^2/o = s/2 ; ratio ~ o*(1-y)*(h^2/o)*(2-2y)^2/(y^2 (2-y)^2)/o ... per unit L
    ys=np.linspace(1e-6,1-1e-6,200001)
    # log ratio at i=y o: ln[(1-y) (h^2/o) (2-2y)^2/(y^2 (2-y)^2)] + ln(o)-2ln(o)+... careful: (o-i+1)h^2/(i^2) * ((2o-2i+1)/(2o-i))^2 = (1-y) o * h^2 /(y^2 o^2) * (2(1-y)/(2-y))^2
    # = (h^2/o) (1-y)/y^2 * (2(1-y)/(2-y))^2 -> h^2/o = s/2 (scale free!)
    lr=np.log((s/2)*(1-ys)/ys**2*(2*(1-ys)/(2-ys))**2)
    cum=np.cumsum(lr)*(ys[1]-ys[0])
    return 2*s*np.log(8/(np.e*s))+2*s*max(0,cum.max())
for s in [0.25,0.5,0.733,1.0,1.5,2.0,3.0,4.0,6.0,8.0]:
    u,c=U(s); print(f"s={s:5.3f} ell_new={ell(s):7.4f} ell_old={ell_old(s):7.4f} U_taper={u:7.4f} (c={c:.4f}) U_hermite_exact={UV(s):7.4f}")
r=minimize_scalar(lambda s:-ell(s),bounds=(0.05,5),method='bounded',options={'xatol':1e-10}); print("max ell_new",-r.fun,"at s",r.x)
r=minimize_scalar(lambda s:-ell_old(s),bounds=(0.05,0.9),method='bounded'); print("max ell_old",-r.fun,"at s",r.x)
