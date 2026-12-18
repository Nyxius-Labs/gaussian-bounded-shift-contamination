import numpy as np
from scipy.special import logsumexp, gammaln
def lnabsT(o,zeta):
    a=np.arccosh(zeta.astype(complex)); a=np.where(a.real<0,-a,a)
    w=o*a
    return w.real+np.log(np.abs(1+np.exp(-2*w)))-np.log(2)
def lnS(o,h,t,c=0.0,g=None,nr=1500,nb=3000):
    R=np.sqrt(o)+3*np.sqrt(o)**0.5+25
    rho=(np.arange(nr)+0.5)*R/nr; b=(np.arange(nb)+0.5)*2*np.pi/nb
    P,B=np.meshgrid(rho,b,indexing='ij'); w=P*np.exp(1j*B); z=t+w
    lf=2*lnabsT(o,z/h)
    if c: lf=lf-2*c*(z*z).real
    if g is not None: lf=lf+2*g(z).real
    li=lf-P**2+np.log(P)+np.log(R/nr)+np.log(2*np.pi/nb)-np.log(np.pi)
    return logsumexp(li)
def lnV_exact(o,h):
    m=np.arange(o+1); lt=np.zeros(o+1)
    for i in range(1,o+1): lt[i]=lt[i-1]+np.log((o*o-(i-1)**2)/(2*i-1))
    return logsumexp(2*lt-gammaln(m+1)-2*m*np.log(h))
if __name__=="__main__":
    for o,h in [(21,1.0),(101,1.0),(401,2.0)]:
        print(o,h,lnS(o,h,h),lnV_exact(o,h),lnS(o,h,0.0))
