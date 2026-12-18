import sys; sys.path.insert(0,".")
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from numpy.polynomial import chebyshev as C
from fock import lnS
gx,gw=hermegauss(120); gw=gw/gw.sum()
def q(o,h,z): return (-1)**((o-1)//2)*C.chebval(z/h,[0]*o+[1])
def fc(o,h,c,x):
    sw=1/np.sqrt(1-2*c)
    vals=np.array([np.real(np.sum(gw*q(o,h,xx/(1-2*c)+1j*sw*gx))) for xx in np.atleast_1d(x)])
    return (1-2*c)**-0.5*np.exp(-c*np.atleast_1d(x)**2/(1-2*c))*vals
X,Wx=hermegauss(200); Wx=Wx/Wx.sum()
worst=0
for o,h,c in [(5,1.3,0.2),(9,2.0,0.1),(15,1.0,0.24),(21,3.0,0.05)]:
    for t in [0.0,0.4*h,h]:
        v=fc(o,h,c,t+X)
        m1=np.sum(Wx*v); F=q(o,h,t)*np.exp(-c*t*t)
        m2=np.sum(Wx*v*v); S=np.exp(lnS(o,h,t,c,nr=1500,nb=3000))
        worst=max(worst,abs(m1-F),abs(m2/S-1))
        print(o,h,c,round(t,2),"mean",m1,"F",F,"2nd",m2,"Fock",S)
print("worst abs/rel error",worst)
