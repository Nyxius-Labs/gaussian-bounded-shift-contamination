import numpy as np, sys
from numpy.polynomial import chebyshev as C, hermite_e as He
from scipy.special import jv, gammaln
def trunc(kind,z,K):
    c=np.zeros(K+1)
    for j in range(K+1):
        if kind=='sin' and j%2==1: c[j]=2*(-1)**((j-1)//2)*jv(j,z)
        if kind=='cos' and j%2==0: c[j]=(jv(0,z) if j==0 else 2*(-1)**(j//2)*jv(j,z))
    return c if kind=='sin' else -c   # F=sin or F=-cos
def lnVK(K,H):
    # log sum_m T_K^(m)(1)^2/(m! H^2m), in logs
    l=0.0; terms=[0.0]
    for m in range(K):
        l+=np.log((K*K-m*m)/(2*m+1)); terms.append(2*l-gammaln(m+2)-2*(m+1)*np.log(H))
    t=np.array(terms); return t.max()+np.log(np.exp(t-t.max()).sum())
def heat(c,H,nu,t,nn):
    if nu==0: return C.chebval(t/H,c)
    z,w=He.hermegauss(nn); w=w/w.sum()
    return (C.chebval((t[:,None]+np.sqrt(nu)*z[None,:])/H,c)*w).sum(1)
def kmax(al,eps,r):
    u=al/(1-al); h=r+eps/2; kap=np.arcsin(u)/np.arcsin(eps/(2*h)); o=int(np.floor(kap)); o=o if o%2 else o-1
    return o+1
def choose_a(om,hD,nu,K,a1,A):
    a=max(a1,A*np.sqrt(nu))
    while a**3 < 8*K(a)**2*nu**2/(hD+a): a*=1.05
    return a

def heated_coeffs(c,H,nu,K):
    x=np.cos(np.pi*(np.arange(K+1)+0.5)/(K+1))
    return C.chebfit(x, heat(c,H,nu,H*x,K+3), K)
def bessel_tail(z,K):
    n=np.arange(K+1,K+400); return 2*np.abs(jv(n,z)).sum()
def build(kind,om,hD,numax,eta,a1,A):
    m=1
    def Kof(a):
        z=om*(hD+a); K=int(np.ceil(z))+1
        while bessel_tail(z,K)>eta: K+=1
        return K
    a=choose_a(om,hD,numax,Kof,a1,A); H=hD+a; K=Kof(a); z=om*H
    return trunc(kind,z,K),H,K,a,bessel_tail(z,K)

def ext(c,H,nu,lo,hi,K,sign):
    # sign=+1: min over [lo,hi] of P_nu; sign=-1: max. Direct quadrature, grid then local refinement.
    t=np.linspace(lo,hi,20001); v=sign*heat(c,H,nu,t,K+3); i=np.argmin(v); best=v[i]
    for _ in range(2):
        st=t[1]-t[0]; t=np.linspace(max(lo,t[i]-2*st),min(hi,t[i]+2*st),2001)
        v=sign*heat(c,H,nu,t,K+3); i=np.argmin(v); best=min(best,v[i])
    return sign*best
def at(c,H,nu,x,K): return heat(c,H,nu,np.array([x]),K+3)[0]
